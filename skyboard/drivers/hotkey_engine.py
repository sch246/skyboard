# -*- coding: utf-8 -*-
"""
Configurable Global Hotkey Engine for Skyboard.

Provides:
- `parse_hotkey_spec()` / `hotkey_display_name()` supporting:
    - exact-side & generic chords: `ctrl+space`, `lctrl+space`, `rctrl+space`,
      `alt+space`, `lalt+space`, `ralt+space`, `ctrl+alt+space`, `ctrl+shift+space`, ...
    - double-tap modifiers & Esc: `double_rctrl`, `double_lctrl`, `double_rshift`, `double_ralt`, `double_esc`
    - single keys: `f1`..`f12`, `pause`
- `HotkeyStateMachine`: pure-Python deterministic state machine (100% unit-testable on Linux)
  with side-specific chord precedence (`rctrl+space` takes priority over generic `ctrl+space`),
  trigger-key swallowing (prevents Windows IME / VSCode collisions on `Ctrl+Space`), and
  hybrid Hold-to-Talk vs Tap-to-Toggle detection for the voice hotkey.
- `WinKeyboardHook`: lightweight Win64-safe `WH_KEYBOARD_LL` hook running on a dedicated
  message-pump thread (ignores `LLKHF_INJECTED` synthetic keystrokes).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

# Virtual-Key constants
VK_BACK = 0x08
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_PAUSE = 0x13
VK_ESCAPE = 0x1B
VK_SPACE = 0x20
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_F1 = 0x70
VK_F12 = 0x7B
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_LMENU = 0xA4
VK_RMENU = 0xA5

_MOD_TOKENS: dict[str, tuple[str, str]] = {
    "ctrl": ("ctrl", "Ctrl"),
    "control": ("ctrl", "Ctrl"),
    "lctrl": ("lctrl", "左 Ctrl"),
    "rctrl": ("rctrl", "右 Ctrl"),
    "alt": ("alt", "Alt"),
    "lalt": ("lalt", "左 Alt"),
    "ralt": ("ralt", "右 Alt"),
    "shift": ("shift", "Shift"),
    "lshift": ("lshift", "左 Shift"),
    "rshift": ("rshift", "右 Shift"),
    "win": ("win", "Win"),
    "meta": ("win", "Win"),
    "lwin": ("lwin", "左 Win"),
    "rwin": ("rwin", "右 Win"),
}

_DOUBLE_SPECS: dict[str, tuple[str, int, str]] = {
    "double_rctrl": ("double_mod", VK_RCONTROL, "双击右 Ctrl"),
    "double_lctrl": ("double_mod", VK_LCONTROL, "双击左 Ctrl"),
    "double_rshift": ("double_mod", VK_RSHIFT, "双击右 Shift"),
    "double_lshift": ("double_mod", VK_LSHIFT, "双击左 Shift"),
    "double_ralt": ("double_mod", VK_RMENU, "双击右 Alt"),
    "double_lalt": ("double_mod", VK_LMENU, "双击左 Alt"),
    "double_esc": ("double_key", VK_ESCAPE, "双击 Esc"),
}

_KEY_VKS: dict[str, tuple[int, str]] = {
    "space": (VK_SPACE, "Space"),
    "esc": (VK_ESCAPE, "Esc"),
    "escape": (VK_ESCAPE, "Esc"),
    "enter": (VK_RETURN, "Enter"),
    "return": (VK_RETURN, "Enter"),
    "tab": (VK_TAB, "Tab"),
    "pause": (VK_PAUSE, "Pause"),
    "backspace": (VK_BACK, "Backspace"),
    **{f"f{i}": (VK_F1 + i - 1, f"F{i}") for i in range(1, 13)},
    **{chr(c): (c - 32, chr(c).upper()) for c in range(ord("a"), ord("z") + 1)},
    **{str(d): (0x30 + d, str(d)) for d in range(10)},
}

_ALL_MOD_VKS = {VK_LCONTROL, VK_RCONTROL, VK_LSHIFT, VK_RSHIFT, VK_LMENU, VK_RMENU, VK_LWIN, VK_RWIN}


@dataclass
class HotkeySpec:
    raw: str
    mode: str  # "none" | "chord" | "single" | "double_mod" | "double_key"
    vk: int = 0
    modifiers: tuple[str, ...] = ()  # canonical modifier names ("lctrl", "ctrl", "alt", ...)
    label: str = "未设置"
    specificity: int = 0  # higher wins when two chords overlap (e.g. rctrl+space > ctrl+space)

    @property
    def is_valid(self) -> bool:
        return self.mode != "none" and self.vk != 0


def parse_hotkey_spec(spec: str) -> HotkeySpec:
    s = (spec or "").strip().lower().replace(" ", "")
    if not s or s in ("none", "off", "disabled"):
        return HotkeySpec(raw="", mode="none", label="未设置")

    if s in _DOUBLE_SPECS:
        mode, vk, label = _DOUBLE_SPECS[s]
        return HotkeySpec(raw=s, mode=mode, vk=vk, label=label, specificity=1)

    if "+" not in s:
        if s in _KEY_VKS:
            vk, lbl = _KEY_VKS[s]
            return HotkeySpec(raw=s, mode="single", vk=vk, label=lbl, specificity=1)
        return HotkeySpec(raw=s, mode="none", label=spec or "未设置")

    parts = [p for p in s.split("+") if p]
    if len(parts) < 2:
        return HotkeySpec(raw=s, mode="none", label=spec or "未设置")

    mods: list[str] = []
    mod_labels: list[str] = []
    trigger_vk = 0
    trigger_label = ""
    for p in parts:
        if p in _MOD_TOKENS:
            canon, lbl = _MOD_TOKENS[p]
            if canon not in mods:
                mods.append(canon)
                mod_labels.append(lbl)
        elif p in _KEY_VKS and trigger_vk == 0:
            trigger_vk, trigger_label = _KEY_VKS[p]
        else:
            return HotkeySpec(raw=s, mode="none", label=spec or "未设置")

    if not mods or trigger_vk == 0:
        return HotkeySpec(raw=s, mode="none", label=spec or "未设置")

    # Side-specific modifiers (lctrl, rctrl, lalt, ralt, ...) score higher than generic (ctrl, alt)
    spec_score = len(mods) * 2 + sum(1 for m in mods if m[0] in ("l", "r"))
    label = " + ".join(mod_labels + [trigger_label])
    return HotkeySpec(
        raw="+".join(mods + [parts[-1] if parts[-1] in _KEY_VKS else trigger_label.lower()]),
        mode="chord",
        vk=trigger_vk,
        modifiers=tuple(mods),
        label=label,
        specificity=spec_score,
    )


def hotkey_display_name(spec: str) -> str:
    return parse_hotkey_spec(spec).label


def _mods_match(required: tuple[str, ...], pressed: set[int]) -> bool:
    """Exact modifier set check (left/right aware) so Ctrl+Shift+Space does not misfire Ctrl+Space."""
    req_set = set(required)
    lctrl = VK_LCONTROL in pressed
    rctrl = VK_RCONTROL in pressed
    lalt = VK_LMENU in pressed
    ralt = VK_RMENU in pressed
    lshift = VK_LSHIFT in pressed
    rshift = VK_RSHIFT in pressed
    lwin = VK_LWIN in pressed
    rwin = VK_RWIN in pressed

    # Check required modifiers are down
    for m in req_set:
        if m == "ctrl" and not (lctrl or rctrl):
            return False
        if m == "lctrl" and not lctrl:
            return False
        if m == "rctrl" and not rctrl:
            return False
        if m == "alt" and not (lalt or ralt):
            return False
        if m == "lalt" and not lalt:
            return False
        if m == "ralt" and not ralt:
            return False
        if m == "shift" and not (lshift or rshift):
            return False
        if m == "lshift" and not lshift:
            return False
        if m == "rshift" and not rshift:
            return False
        if m == "win" and not (lwin or rwin):
            return False
        if m == "lwin" and not lwin:
            return False
        if m == "rwin" and not rwin:
            return False

    # Reject unexpected extra modifier families
    ctrl_allowed = bool(req_set & {"ctrl", "lctrl", "rctrl"})
    alt_allowed = bool(req_set & {"alt", "lalt", "ralt"})
    shift_allowed = bool(req_set & {"shift", "lshift", "rshift"})
    win_allowed = bool(req_set & {"win", "lwin", "rwin"})

    if (lctrl or rctrl) and not ctrl_allowed:
        return False
    if (lalt or ralt) and not alt_allowed:
        return False
    if (lshift or rshift) and not shift_allowed:
        return False
    if (lwin or rwin) and not win_allowed:
        return False

    # If a specific side was required (e.g. rctrl without lctrl), ensure opposite side isn't held
    if "rctrl" in req_set and "lctrl" not in req_set and lctrl:
        return False
    if "lctrl" in req_set and "rctrl" not in req_set and rctrl:
        return False
    if "ralt" in req_set and "lalt" not in req_set and lalt:
        return False
    if "lalt" in req_set and "ralt" not in req_set and ralt:
        return False
    return True


@dataclass
class _DoubleState:
    down_ts: float = 0.0
    tap_ts: float = 0.0
    dirty: bool = False
    is_down: bool = False


class HotkeyStateMachine:
    """
    Pure-Python key-event router for Skyboard's three configurable global bindings:
      - `summon` (default `ctrl+space`)
      - `voice`  (default `rctrl+space`, supports hybrid hold vs toggle)
      - `panic`  (default `double_rshift`)

    Returns `(events, swallow)` for each key event `(vk, is_down, now)`.
    """

    def __init__(
        self,
        *,
        summon: str = "ctrl+space",
        voice: str = "rctrl+space",
        panic: str = "double_rshift",
        double_tap_ms: int = 420,
        voice_hold_threshold_ms: int = 320,
        voice_mode: str = "hybrid",
    ):
        self._lock = threading.Lock()
        self.pressed: set[int] = set()
        self.summon_spec = parse_hotkey_spec(summon)
        self.voice_spec = parse_hotkey_spec(voice)
        self.panic_spec = parse_hotkey_spec(panic)
        self.double_tap_sec = max(0.20, double_tap_ms / 1000.0)
        self.voice_hold_sec = max(0.15, voice_hold_threshold_ms / 1000.0)
        self.voice_mode = (voice_mode or "hybrid").strip().lower()

        self._double_states: dict[str, _DoubleState] = {
            "summon": _DoubleState(),
            "voice": _DoubleState(),
            "panic": _DoubleState(),
        }
        self._swallowed_vks: set[int] = set()
        self._voice_active_vk: int = 0
        self._voice_down_ts: float = 0.0
        self._voice_hold_emitted: bool = False

    def configure(
        self,
        *,
        summon: str,
        voice: str,
        panic: str,
        double_tap_ms: int = 420,
        voice_hold_threshold_ms: int = 320,
        voice_mode: str = "hybrid",
    ) -> None:
        with self._lock:
            self.summon_spec = parse_hotkey_spec(summon)
            self.voice_spec = parse_hotkey_spec(voice)
            self.panic_spec = parse_hotkey_spec(panic)
            self.double_tap_sec = max(0.20, double_tap_ms / 1000.0)
            self.voice_hold_sec = max(0.15, voice_hold_threshold_ms / 1000.0)
            self.voice_mode = (voice_mode or "hybrid").strip().lower()
            self._double_states = {k: _DoubleState() for k in ("summon", "voice", "panic")}
            self._swallowed_vks.clear()
            self._voice_active_vk = 0
            self._voice_down_ts = 0.0
            self._voice_hold_emitted = False

    def needs_chord_hook(self) -> bool:
        with self._lock:
            return any(
                s.mode in ("chord", "single")
                for s in (self.summon_spec, self.voice_spec, self.panic_spec)
            )

    def _named_specs(self) -> list[tuple[str, HotkeySpec]]:
        return [
            ("voice", self.voice_spec),
            ("summon", self.summon_spec),
            ("panic", self.panic_spec),
        ]

    def process_key(self, vk: int, is_down: bool, now: float | None = None) -> tuple[list[tuple[str, dict[str, Any]]], bool]:
        ts = time.monotonic() if now is None else float(now)
        events: list[tuple[str, dict[str, Any]]] = []
        swallow = False

        with self._lock:
            was_down = vk in self.pressed
            if is_down:
                self.pressed.add(vk)
            else:
                self.pressed.discard(vk)

            # Swallow matching key-up of any previously swallowed trigger key (prevents stray Space)
            if not is_down and vk in self._swallowed_vks:
                self._swallowed_vks.discard(vk)
                swallow = True

            # Handle voice hold/tap release cleanly
            if not is_down and self._voice_active_vk and vk == self._voice_active_vk:
                held_ms = int(round((ts - self._voice_down_ts) * 1000.0))
                self._voice_active_vk = 0
                self._voice_down_ts = 0.0
                was_hold = self._voice_hold_emitted or (self.voice_mode == "hold") or (
                    self.voice_mode == "hybrid" and (held_ms / 1000.0) >= self.voice_hold_sec
                )
                self._voice_hold_emitted = False
                if was_hold:
                    events.append(("voice_hold_up", {"held_ms": held_ms}))
                else:
                    events.append(("voice_tap_up", {"held_ms": held_ms}))
                return events, swallow

            # Suppress auto-repeat while voice trigger key is held down
            if is_down and self._voice_active_vk and vk == self._voice_active_vk:
                if not self._voice_hold_emitted and self.voice_mode in ("hybrid", "hold"):
                    if (ts - self._voice_down_ts) >= self.voice_hold_sec:
                        self._voice_hold_emitted = True
                        events.append(("voice_hold_engaged", {"held_ms": int((ts - self._voice_down_ts) * 1000)}))
                return events, True

            # Mark active double-tap modifiers dirty if another key was pressed while held
            if is_down and not was_down:
                for name, spec in self._named_specs():
                    st = self._double_states[name]
                    if spec.mode == "double_mod" and st.is_down and vk != spec.vk:
                        st.dirty = True

            # 1. Check chord / single-key triggers on keydown (highest specificity wins!)
            if is_down and not was_down:
                matched_candidates: list[tuple[int, str, HotkeySpec]] = []
                for name, spec in self._named_specs():
                    if not spec.is_valid:
                        continue
                    if spec.mode == "chord" and vk == spec.vk and _mods_match(spec.modifiers, self.pressed):
                        matched_candidates.append((spec.specificity, name, spec))
                    elif spec.mode == "single" and vk == spec.vk and not (self.pressed & _ALL_MOD_VKS):
                        matched_candidates.append((spec.specificity, name, spec))
                if matched_candidates:
                    matched_candidates.sort(key=lambda item: item[0], reverse=True)
                    _, win_name, win_spec = matched_candidates[0]
                    swallow = True
                    self._swallowed_vks.add(vk)
                    if win_name == "voice":
                        self._voice_active_vk = vk
                        self._voice_down_ts = ts
                        self._voice_hold_emitted = self.voice_mode == "hold"
                        events.append(("voice_down", {"spec": win_spec.raw, "mode": self.voice_mode}))
                    elif win_name == "summon":
                        events.append(("summon", {"spec": win_spec.raw}))
                    elif win_name == "panic":
                        events.append(("panic", {"spec": win_spec.raw}))
                    return events, swallow

            # 2. Check double-tap modifiers / double-tap keys
            for name, spec in self._named_specs():
                if not spec.is_valid:
                    continue
                st = self._double_states[name]
                if spec.mode == "double_key" and vk == spec.vk:
                    if is_down and not was_down:
                        if (ts - st.tap_ts) < self.double_tap_sec:
                            st.tap_ts = 0.0
                            events.append((name if name != "voice" else "voice_down", {"spec": spec.raw}))
                            if name == "voice":
                                events.append(("voice_tap_up", {"held_ms": 0}))
                        else:
                            st.tap_ts = ts
                elif spec.mode == "double_mod" and vk == spec.vk:
                    if is_down and not was_down:
                        st.is_down = True
                        st.down_ts = ts
                        st.dirty = False
                    elif not is_down and st.is_down:
                        st.is_down = False
                        if not st.dirty and (ts - st.down_ts) < 0.30:
                            if (ts - st.tap_ts) < self.double_tap_sec:
                                st.tap_ts = 0.0
                                if name == "voice":
                                    events.append(("voice_down", {"spec": spec.raw, "mode": "toggle"}))
                                    events.append(("voice_tap_up", {"held_ms": 0}))
                                else:
                                    events.append((name, {"spec": spec.raw}))
                            else:
                                st.tap_ts = ts

        return events, swallow

    def sync_modifiers(self, live_pressed_mods: set[int]) -> None:
        """Reconcile modifier key state against OS async key state (prevents stuck keys after UAC/lock)."""
        with self._lock:
            self.pressed -= _ALL_MOD_VKS
            self.pressed |= (live_pressed_mods & _ALL_MOD_VKS)

    def poll_hold_timer(self, now: float | None = None) -> list[tuple[str, dict[str, Any]]]:
        """Optional periodic check so hold UI feedback engages even before Windows auto-repeat fires."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if (
                self._voice_active_vk
                and not self._voice_hold_emitted
                and self.voice_mode in ("hybrid", "hold")
                and (ts - self._voice_down_ts) >= self.voice_hold_sec
            ):
                self._voice_hold_emitted = True
                return [("voice_hold_engaged", {"held_ms": int((ts - self._voice_down_ts) * 1000)})]
        return []


# ---------------------------------------------------------------------------
# Win64-Safe WH_KEYBOARD_LL Global Hook
# ---------------------------------------------------------------------------

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_QUIT = 0x0012
LLKHF_INJECTED = 0x00000010


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wt.DWORD),
        ("scanCode", wt.DWORD),
        ("flags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class WinKeyboardHook:
    """Dedicated low-level Windows keyboard hook thread feeding `HotkeyStateMachine`."""

    def __init__(
        self,
        machine: HotkeyStateMachine,
        on_event: Callable[[str, dict[str, Any]], None],
    ):
        self.machine = machine
        self.on_event = on_event
        self._thread: threading.Thread | None = None
        self._tid: int = 0
        self._started = threading.Event()
        self._active = False
        self._hook_proc_ref: Any = None  # prevent GC of C callback while installed

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> bool:
        if os.name != "nt" or not hasattr(ctypes, "windll"):
            return False
        if self._thread is not None and self._thread.is_alive():
            return self._active
        self._started.clear()
        self._thread = threading.Thread(target=self._run, name="skyboard-kbd-hook", daemon=True)
        self._thread.start()
        self._started.wait(timeout=1.5)
        return self._active

    def stop(self) -> None:
        if os.name != "nt" or not hasattr(ctypes, "windll"):
            return
        tid = self._tid
        if tid:
            try:
                ctypes.windll.user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        self._active = False

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wt.WPARAM, wt.LPARAM)
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, ctypes.c_void_p, wt.DWORD]
        user32.SetWindowsHookExW.restype = ctypes.c_void_p
        user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wt.WPARAM, wt.LPARAM]
        user32.CallNextHookEx.restype = ctypes.c_ssize_t
        user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
        user32.UnhookWindowsHookEx.restype = wt.BOOL

        self._tid = int(kernel32.GetCurrentThreadId())
        hook_handle = ctypes.c_void_p(0)

        def _cb(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and l_param:
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                    # Never react to synthetic keystrokes injected by Skyboard itself
                    if not (info.flags & LLKHF_INJECTED):
                        is_down = w_param in (WM_KEYDOWN, WM_SYSKEYDOWN)
                        is_up = w_param in (WM_KEYUP, WM_SYSKEYUP)
                        if is_down or is_up:
                            vk_i = int(info.vkCode)
                            if is_down and vk_i not in _ALL_MOD_VKS:
                                live_mods = {
                                    m for m in _ALL_MOD_VKS if (user32.GetAsyncKeyState(m) & 0x8000)
                                }
                                self.machine.sync_modifiers(live_mods)
                            events, swallow = self.machine.process_key(vk_i, is_down)
                            for ev_name, payload in events:
                                try:
                                    self.on_event(ev_name, payload)
                                except Exception:
                                    pass
                            if swallow:
                                return 1
                except Exception:
                    pass
            return int(user32.CallNextHookEx(hook_handle, n_code, w_param, l_param))

        self._hook_proc_ref = HOOKPROC(_cb)
        hhk = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc_ref, None, 0)
        if not hhk:
            self._active = False
            self._started.set()
            print("[HotkeyHook] SetWindowsHookExW failed; falling back to polling", flush=True)
            return

        hook_handle = ctypes.c_void_p(hhk)
        self._active = True
        self._started.set()
        print("[HotkeyHook] WH_KEYBOARD_LL active", flush=True)
        try:
            msg = wt.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            user32.UnhookWindowsHookEx(hook_handle)
            self._active = False
            self._tid = 0
            self._hook_proc_ref = None
