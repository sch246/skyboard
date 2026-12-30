# -*- coding: utf-8 -*-
"""Persistent Named Pipe bridge to official signed dsh-cua-windows.exe + Win32 input helpers."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from skyboard.drivers.screen import get_screen_size

if hasattr(ctypes, "windll"):
    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wt.HWND
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
    _user32.GetCursorPos.restype = wt.BOOL
    _user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wt.DWORD
    _kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    _kernel32.OpenProcess.restype = wt.HANDLE
    _kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
    _kernel32.QueryFullProcessImageNameW.restype = wt.BOOL
    _kernel32.CloseHandle.argtypes = [wt.HANDLE]
    _kernel32.CloseHandle.restype = wt.BOOL
else:
    _user32 = None
    _kernel32 = None

_VK_MAP = {
    "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B, "tab": 0x09,
    "space": 0x20, "backspace": 0x08, "bs": 0x08, "delete": 0x2E, "del": 0x2E,
    "insert": 0x2D, "ins": 0x2D,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pgup": 0x21,
    "pagedown": 0x22, "pgdn": 0x22,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
    "pause": 0x13, "printscreen": 0x2C, "capslock": 0x14, "numlock": 0x90,
    "minus": 0xBD, "-": 0xBD, "equal": 0xBB, "=": 0xBB, "plus": 0xBB,
    "bracketleft": 0xDB, "[": 0xDB, "bracketright": 0xDD, "]": 0xDD,
    "backslash": 0xDC, "\\": 0xDC, "semicolon": 0xBA, ";": 0xBA,
    "quote": 0xDE, "'": 0xDE, "comma": 0xBC, ",": 0xBC,
    "period": 0xBE, ".": 0xBE, "slash": 0xBF, "/": 0xBF, "grave": 0xC0, "`": 0xC0,
}
_MOD_VK = {"ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B, "meta": 0x5B}

SHORTCUT_MAP: dict[str, tuple[str, list[str]]] = {
    "select_all": ("a", ["ctrl"]),
    "copy": ("c", ["ctrl"]),
    "paste": ("v", ["ctrl"]),
    "cut": ("x", ["ctrl"]),
    "undo": ("z", ["ctrl"]),
    "redo": ("y", ["ctrl"]),
    "redo_shift": ("z", ["ctrl", "shift"]),
    "save": ("s", ["ctrl"]),
    "find": ("f", ["ctrl"]),
    "replace": ("h", ["ctrl"]),
    "new_tab": ("t", ["ctrl"]),
    "close_tab": ("w", ["ctrl"]),
    "reopen_tab": ("t", ["ctrl", "shift"]),
    "next_tab": ("tab", ["ctrl"]),
    "prev_tab": ("tab", ["ctrl", "shift"]),
    "refresh": ("f5", []),
    "hard_refresh": ("r", ["ctrl", "shift"]),
    "back": ("left", ["alt"]),
    "forward": ("right", ["alt"]),
    "address_bar": ("l", ["ctrl"]),
    "line_start": ("home", []),
    "line_end": ("end", []),
    "doc_top": ("home", ["ctrl"]),
    "doc_bottom": ("end", ["ctrl"]),
    "select_line_start": ("home", ["shift"]),
    "select_line_end": ("end", ["shift"]),
    "delete_word": ("backspace", ["ctrl"]),
    "delete_line": ("k", ["ctrl", "shift"]),
    "switch_window": ("tab", ["alt"]),
    "minimize_all": ("d", ["win"]),
}


def _norm_to_screen_px(nx: int, ny: int) -> tuple[int, int]:
    sw, sh = get_screen_size()
    px = max(0, min(sw - 1, int(nx * sw / 1000)))
    py = max(0, min(sh - 1, int(ny * sh / 1000)))
    return px, py


def send_smooth_move(nx: int, ny: int, *, duration_ms: int | None = None) -> None:
    """
    Minimum-jerk quintic pointer glide with subtle wrist bow (SkydivePointerMotion),
    giving human-readable cursor movement capped around ~220ms.
    """
    if _user32 is None:
        return
    tx, ty = _norm_to_screen_px(nx, ny)
    pt = wt.POINT()
    if not _user32.GetCursorPos(ctypes.byref(pt)):
        _user32.SetCursorPos(tx, ty)
        return
    sx, sy = int(pt.x), int(pt.y)
    dx, dy = float(tx - sx), float(ty - sy)
    dist = math.hypot(dx, dy)
    if dist < 8.0:
        _user32.SetCursorPos(tx, ty)
        return
    dur_ms = int(duration_ms) if duration_ms is not None else int(min(220.0, max(75.0, 85.0 + 4.8 * math.sqrt(dist))))
    steps = max(6, min(28, dur_ms // 8))
    bow = min(dist * 0.06, 20.0)
    nx_p, ny_p = -dy / dist, dx / dist
    side = 1.0 if dx >= 0 else -1.0
    t0 = time.perf_counter()
    dur_s = dur_ms / 1000.0
    for i in range(1, steps + 1):
        u = i / steps
        # Quintic minimum-jerk: 10u^3 - 15u^4 + 6u^5
        s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        arc = math.sin(math.pi * s) * bow * side
        cx = int(round(sx + dx * s + nx_p * arc))
        cy = int(round(sy + dy * s + ny_p * arc))
        _user32.SetCursorPos(cx, cy)
        target_t = t0 + dur_s * u
        rem = target_t - time.perf_counter()
        if rem > 0.001:
            time.sleep(rem)
    _user32.SetCursorPos(tx, ty)


def send_system_click(
    nx: int,
    ny: int,
    *,
    double: bool = False,
    right: bool = False,
    smooth: bool = True,
    check_fg: bool = True,
) -> dict[str, Any]:
    if _user32 is None:
        return {"ok": False, "error": "Win32 unavailable"}
    fg_before = int(_user32.GetForegroundWindow() or 0) if check_fg else 0
    px, py = _norm_to_screen_px(nx, ny)
    if smooth:
        send_smooth_move(nx, ny)
    else:
        _user32.SetCursorPos(px, py)
        time.sleep(0.025)
    if check_fg and fg_before:
        fg_after = int(_user32.GetForegroundWindow() or 0)
        if fg_after and fg_after != fg_before:
            return {
                "ok": False,
                "aborted": "foreground_changed",
                "clicked": [nx, ny],
                "error": "Foreground window changed mid-glide; click aborted so you can inspect the new window.",
            }
    down, up = (0x0008, 0x0010) if right else (0x0002, 0x0004)
    for _ in range(2 if double else 1):
        _user32.mouse_event(down, 0, 0, 0, 0)
        time.sleep(0.02)
        _user32.mouse_event(up, 0, 0, 0, 0)
        if double:
            time.sleep(0.05)
    return {"ok": True, "clicked": [nx, ny]}


def send_drag(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    duration_ms: int = 220,
    button: str = "left",
) -> dict[str, Any]:
    if _user32 is None:
        return {"ok": False, "error": "Win32 unavailable"}
    down, up = (0x0008, 0x0010) if button == "right" else (0x0002, 0x0004)
    sx, sy = _norm_to_screen_px(x1, y1)
    _user32.SetCursorPos(sx, sy)
    time.sleep(0.025)
    _user32.mouse_event(down, 0, 0, 0, 0)
    time.sleep(0.025)
    try:
        send_smooth_move(x2, y2, duration_ms=max(80, int(duration_ms)))
        time.sleep(0.02)
    finally:
        _user32.mouse_event(up, 0, 0, 0, 0)
    return {"ok": True, "dragged": [[x1, y1], [x2, y2]]}


def send_mouse_scroll(notches: int, nx: int | None = None, ny: int | None = None) -> None:
    """Scroll mouse wheel (+notches = up, -notches = down), optionally moving cursor to 0..1000 [nx, ny] first."""
    if _user32 is None:
        return
    if nx is not None and ny is not None:
        sw, sh = get_screen_size()
        px = max(0, min(sw - 1, int(nx * sw / 1000)))
        py = max(0, min(sh - 1, int(ny * sh / 1000)))
        _user32.SetCursorPos(px, py)
        time.sleep(0.02)
    step = 120 if notches >= 0 else -120
    for _ in range(min(30, abs(int(notches)))):
        _user32.mouse_event(0x0800, 0, 0, step, 0)
        time.sleep(0.02)


def send_key_combo(key: str, modifiers: list[str] | None = None) -> bool:
    if _user32 is None:
        return False
    k = key.strip().lower()
    vk = _VK_MAP.get(k)
    if vk is None and len(k) == 1 and k.isalnum():
        vk = ord(k.upper())
    if vk is None:
        return False
    mods = [_MOD_VK[m.lower()] for m in (modifiers or []) if m.lower() in _MOD_VK]
    for mv in mods:
        _user32.keybd_event(mv, 0, 0, 0)
    _user32.keybd_event(vk, 0, 0, 0)
    time.sleep(0.025)
    _user32.keybd_event(vk, 0, 0x0002, 0)
    for mv in reversed(mods):
        _user32.keybd_event(mv, 0, 0x0002, 0)
    return True


def send_shortcut(action: str, repeat: int = 1) -> tuple[bool, str]:
    act = (action or "").strip().lower()
    if act not in SHORTCUT_MAP:
        return False, f"Unknown shortcut '{action}'. Supported: {', '.join(sorted(SHORTCUT_MAP.keys()))}"
    key, mods = SHORTCUT_MAP[act]
    n = max(1, min(20, int(repeat)))
    for i in range(n):
        send_key_combo(key, mods)
        if i + 1 < n:
            time.sleep(0.04)
    return True, f"{act} x{n}"


def send_key_sequence(
    steps: list[str],
    *,
    paste_text_cb=None,
) -> dict[str, Any]:
    """
    Execute a compact sequence of desktop keyboard/mouse steps in ONE tool call:
    - Shortcut names: "select_all", "copy", "paste", "undo", "redo", "save", "find"
    - Combos: "ctrl+a", "ctrl+shift+k", "alt+f4", "enter", "down*5"
    - Actions: "type:hello world", "sleep:150", "click:500,300", "scroll:-3"
    """
    executed: list[str] = []
    for raw in steps[:40]:
        s = str(raw or "").strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("sleep:"):
            ms = max(10, min(3000, int(float(s.split(":", 1)[1]))))
            time.sleep(ms / 1000.0)
            executed.append(f"sleep:{ms}ms")
            continue
        if low.startswith("type:"):
            txt = s.split(":", 1)[1]
            if paste_text_cb is not None:
                paste_text_cb(txt)
            executed.append(f"type({len(txt)})")
            time.sleep(0.05)
            continue
        if low.startswith("click:"):
            coords = s.split(":", 1)[1].split(",")
            if len(coords) >= 2:
                send_system_click(int(coords[0].strip()), int(coords[1].strip()))
                executed.append(s)
                time.sleep(0.05)
            continue
        if low.startswith("scroll:"):
            notches = int(float(s.split(":", 1)[1]))
            send_mouse_scroll(notches)
            executed.append(f"scroll:{notches}")
            time.sleep(0.04)
            continue

        # Optional repeat suffix e.g. "down*5" or "undo*3"
        rep = 1
        token = low
        if "*" in low:
            head, tail = low.rsplit("*", 1)
            if tail.strip().isdigit():
                token = head.strip()
                rep = max(1, min(30, int(tail.strip())))

        if token in SHORTCUT_MAP:
            send_shortcut(token, rep)
            executed.append(f"{token}*{rep}" if rep > 1 else token)
        elif "+" in token:
            parts = [p.strip() for p in token.split("+") if p.strip()]
            mods = [p for p in parts[:-1] if p in _MOD_VK]
            key = parts[-1]
            for i in range(rep):
                send_key_combo(key, mods)
                if i + 1 < rep:
                    time.sleep(0.035)
            executed.append(f"{token}*{rep}" if rep > 1 else token)
        else:
            for i in range(rep):
                send_key_combo(token, [])
                if i + 1 < rep:
                    time.sleep(0.035)
            executed.append(f"{token}*{rep}" if rep > 1 else token)
        time.sleep(0.045)
    return {"ok": True, "executed": executed, "count": len(executed)}


class CuaBridge:
    """Connects to signed `dsh-cua-windows.exe` over Named Pipe for fast, exact Windows UIA bounds."""

    def __init__(self, helper_path: str | Path | None):
        p = str(helper_path or "").strip()
        self.helper_path: Path | None = Path(os.path.expandvars(p)).expanduser() if p else None
        self.proc: subprocess.Popen | None = None
        self.pipe = None
        self.lock = threading.Lock()
        self.seq = 0
        self.ready = False
        self.app_cache: dict[str, str] = {}

    def start(self) -> bool:
        if _user32 is None or not self.helper_path or not self.helper_path.exists():
            return False
        try:
            t0 = time.perf_counter()
            h = hashlib.sha256(self.helper_path.read_bytes()).hexdigest()
            inst = uuid.uuid4().hex
            self.proc = subprocess.Popen(
                [
                    str(self.helper_path),
                    "--serve",
                    "--instance-id", inst,
                    "--runtime-key", h,
                    "--connect-timeout-ms", "15000",
                    "--grace-ms", "3000",
                    "--host-pid", str(os.getpid()),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            line = self.proc.stdout.readline().decode("utf-8", errors="replace").strip()
            started = json.loads(line)
            self.pipe = open(started["endpoint"], "r+b", buffering=0)
            hello = {
                "type": "hello",
                "protocol": 1,
                "runtimeKey": h,
                "config": {
                    "maxRequestBytes": 4 * 1024 * 1024,
                    "maxResponseBytes": 32 * 1024 * 1024,
                    "axTimeoutMs": 6000,
                    "textEventIntervalMs": 10,
                    "screenshotTimeoutMs": 6000,
                    "timeoutMs": 10000,
                    "graceMs": 3000,
                    "pollIntervalMs": 25,
                    "maxClickHoldMs": 5000,
                    "maxDiffNotifications": 50,
                    "recentActivityWindowMs": 30000,
                    "inputGap": {
                        "show": "off",
                        "activate": {"quietForMs": 200, "maxWaitMs": 800, "events": "keyboard"},
                        "useSystemInput": {"quietForMs": 150, "maxWaitMs": 500, "events": "all"},
                    },
                },
            }
            self.pipe.write((json.dumps(hello) + "\n").encode("utf-8"))
            rep = json.loads(self._readline())
            self.ready = rep.get("type") == "ready"
            dt = int((time.perf_counter() - t0) * 1000)
            print(f"[CUA] connected in {dt}ms (ready={self.ready})", flush=True)
            return self.ready
        except Exception as e:
            print(f"[CUA] start skipped/failed: {e}", flush=True)
            self.ready = False
            return False

    def _readline(self) -> str:
        buf = bytearray()
        while True:
            ch = self.pipe.read(1)
            if not ch:
                raise EOFError("CUA pipe closed")
            if ch == b"\n":
                return buf.decode("utf-8", errors="replace").rstrip("\r")
            buf.extend(ch)

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with self.lock:
            if not self.ready or not self.pipe:
                raise RuntimeError("CUA bridge not ready")
            self.seq += 1
            rid = str(self.seq)
            self.pipe.write((json.dumps({"id": rid, "method": method, "params": params or {}}) + "\n").encode("utf-8"))
            while True:
                msg = json.loads(self._readline())
                if msg.get("type") in ("diagnostic", "prepare"):
                    continue
                if msg.get("id") == rid:
                    if "error" in msg:
                        raise RuntimeError(f"{msg['error'].get('code')}: {msg['error'].get('message')}")
                    return msg.get("result")

    def _hwnd_exe_stem(self, hwnd: int) -> str:
        if _user32 is None or not hwnd:
            return ""
        try:
            pid = wt.DWORD(0)
            _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if not pid.value:
                return ""
            hproc = _kernel32.OpenProcess(0x1000, False, pid.value)
            if not hproc:
                return ""
            try:
                buf = ctypes.create_unicode_buffer(512)
                sz = wt.DWORD(512)
                if _kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(sz)):
                    return Path(buf.value).stem.lower()
            finally:
                _kernel32.CloseHandle(hproc)
        except Exception:
            pass
        return ""

    def get_foreground_uia_structured(self, target_hwnd: int, app_query: str = "") -> list[dict[str, Any]]:
        """Return structured UIA controls (`name`, `box`, `center`, `raw`) for `sky_script` and `cua_uia`."""
        if not self.ready:
            return []
        try:
            sw, sh = get_screen_size()
            apps = self.rpc("listApps", {})
            candidates = list(apps)
            if app_query:
                q = app_query.lower()
                candidates = [a for a in apps if q in (a.get("name") or "").lower() or q in (a.get("id") or "").lower()]
            else:
                stem = self._hwnd_exe_stem(target_hwnd)
                if stem:
                    candidates.sort(
                        key=lambda a: 0
                        if (stem in (a.get("name") or "").lower() or stem in (a.get("id") or "").lower())
                        else 1
                    )
            chosen = None
            target_str = str(target_hwnd)
            for a in candidates[: 4 if not app_query else 8]:
                aid = a.get("id")
                if not aid:
                    continue
                ah = self.app_cache.get(aid)
                if not ah:
                    ah = self.rpc("getApp", {"selector": aid})["appHandle"]
                    self.app_cache[aid] = ah
                wins = self.rpc("listWindows", {"appHandle": ah})
                for w in wins:
                    if not w.get("isOnScreen"):
                        continue
                    if app_query or str(w.get("windowId")) == target_str:
                        chosen = (ah, w["windowId"])
                        break
                if chosen:
                    break
            if not chosen:
                return []
            ah, wid = chosen
            st = self.rpc("getState", {
                "appHandle": ah,
                "windowId": wid,
                "details": True,
                "maxElements": 220,
                "maxDepth": 10,
            })
            tree = st.get("tree") or ""
            pat = re.compile(r"bounds=\[(-?\d+),(-?\d+),(\d+),(\d+)\]")
            quote_pat = re.compile(r'"([^"]+)"')
            out: list[dict[str, Any]] = []
            for raw_line in tree.splitlines():
                m = pat.search(raw_line)
                if not m:
                    continue
                bx, by, bw, bh = map(int, m.groups())
                if bw < 6 or bh < 6:
                    continue
                if not any(
                    k in raw_line
                    for k in ("Button", "Edit", "MenuItem", "TabItem", "Hyperlink", "ListItem", "CheckBox", "ComboBox", "TreeItem", '"')
                ):
                    continue
                nx1 = max(0, min(1000, int(bx * 1000 / max(1, sw))))
                ny1 = max(0, min(1000, int(by * 1000 / max(1, sh))))
                nx2 = max(0, min(1000, int((bx + bw) * 1000 / max(1, sw))))
                ny2 = max(0, min(1000, int((by + bh) * 1000 / max(1, sh))))
                clean = re.sub(r"\s+", " ", pat.sub("", raw_line).strip())[:80]
                qm = quote_pat.search(clean)
                out.append({
                    "name": qm.group(1) if qm else "",
                    "raw": clean,
                    "box": [nx1, ny1, nx2, ny2],
                    "center": [(nx1 + nx2) // 2, (ny1 + ny2) // 2],
                })
                if len(out) >= 40:
                    break
            return out
        except Exception as e:
            print(f"[CUA] uia warn: {e}", flush=True)
            return []

    def get_foreground_uia_compact(self, target_hwnd: int, app_query: str = "") -> list[str]:
        return [
            f"{it['raw']} => box={it['box']} center={it['center']}"
            for it in self.get_foreground_uia_structured(target_hwnd, app_query=app_query)
        ]

    def release_held_inputs(self) -> None:
        if not self.ready:
            return
        try:
            self.rpc("releaseHeldInputs", {})
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.release_held_inputs()
            if self.pipe:
                self.pipe.write(b'{"type":"close"}\n')
                self.pipe.close()
        except Exception:
            pass
        if self.proc:
            try:
                self.proc.terminate()
            except Exception:
                pass
