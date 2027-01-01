# -*- coding: utf-8 -*-
"""
Windows 10/11 Bidirectional Screen Canvas & Smooth Auto-Fade HUD:
- ColorKeyOverlay: WDA_EXCLUDEFROMCAPTURE (0x11) + LWA_COLORKEY click-through layer rendering:
  * AI's red/green circles, boxes, arrows, callouts, and top-center anti-occlusion banner;
  * User's vivid cyan freehand sketch strokes (drawn live during Summon/Sketch mode);
  * Smooth whole-window alpha fade-out (LWA_COLORKEY | LWA_ALPHA) for transient toasts (e.g. Double-RShift cleared!).
- SketchCatcher: WDA_EXCLUDEFROMCAPTURE + LWA_ALPHA (subtle 5% tint) full-screen non-activating mouse catcher
  shown ONLY during Summon-Sketch mode so the user can sketch anywhere while typing in CommandPalette,
  right-click to undo a stroke, or toggle passthrough (or hold Alt) to interact with desktop windows underneath!
- CommandPalette: WDA_EXCLUDEFROMCAPTURE top floating bar; Enter OR a 2nd Double-tap Right Ctrl submits,
  Esc cancels cleanly.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import html as _html
import math
import re
import time

from typing import Any, Callable

from PyQt6.QtCore import QAbstractNativeEventFilter, QEvent, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QPainter,
    QPen,
    QPolygonF,
    QTextCursor,
    QTextDocument,
    QTextOption,
)
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from skyboard.drivers.hotkey_engine import (
    HotkeyStateMachine,
    WinKeyboardHook,
    hotkey_display_name as _engine_hotkey_display_name,
)
from skyboard.drivers.ink_engine import build_annotation_geometry

if hasattr(ctypes, "windll"):
    import win32con
    import win32gui

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
    user32.SetWindowDisplayAffinity.restype = wt.BOOL
    user32.GetWindowDisplayAffinity.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    user32.GetWindowDisplayAffinity.restype = wt.BOOL
    user32.SetLayeredWindowAttributes.argtypes = [wt.HWND, wt.COLORREF, wt.BYTE, wt.DWORD]
    user32.SetLayeredWindowAttributes.restype = wt.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wt.HWND
    user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    user32.GetWindowThreadProcessId.restype = wt.DWORD
    user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
    user32.AttachThreadInput.restype = wt.BOOL
    user32.SetForegroundWindow.argtypes = [wt.HWND]
    user32.SetForegroundWindow.restype = wt.BOOL
    user32.BringWindowToTop.argtypes = [wt.HWND]
    user32.BringWindowToTop.restype = wt.BOOL
    user32.SetActiveWindow.argtypes = [wt.HWND]
    user32.SetActiveWindow.restype = wt.HWND
    user32.keybd_event.argtypes = [wt.BYTE, wt.BYTE, wt.DWORD, ctypes.c_size_t]
    user32.keybd_event.restype = None
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wt.DWORD

    _LRESULT = ctypes.c_ssize_t
    _WPARAM = ctypes.c_size_t
    _LPARAM = ctypes.c_ssize_t
    _HOOKPROC = ctypes.WINFUNCTYPE(_LRESULT, ctypes.c_int, _WPARAM, _LPARAM)

    class _MSLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("pt", wt.POINT),
            ("mouseData", wt.DWORD),
            ("flags", wt.DWORD),
            ("time", wt.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wt.HINSTANCE, wt.DWORD]
    user32.SetWindowsHookExW.restype = wt.HHOOK
    user32.CallNextHookEx.argtypes = [wt.HHOOK, ctypes.c_int, _WPARAM, _LPARAM]
    user32.CallNextHookEx.restype = _LRESULT
    user32.UnhookWindowsHookEx.argtypes = [wt.HHOOK]
    user32.UnhookWindowsHookEx.restype = wt.BOOL
else:
    user32 = None
    kernel32 = None
    _HOOKPROC = None
    _MSLLHOOKSTRUCT = None

WDA_EXCLUDEFROMCAPTURE = 0x00000011
LWA_COLORKEY = 0x00000001
LWA_ALPHA = 0x00000002
WM_HOTKEY = 0x0312
WH_MOUSE_LL = 14
WM_MOUSEWHEEL = 0x020A
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
VK_ESCAPE = 0x1B
VK_RETURN = 0x0D
VK_LBUTTON = 0x01
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_LMENU = 0xA4
VK_RMENU = 0xA5
VK_MENU = 0x12  # Alt
VK_F8 = 0x77
VK_F9 = 0x78
VK_PAUSE = 0x13

_HOTKEY_META: dict[str, tuple[str, int, str]] = {
    # spec: (mode, vk_code, display_label)
    "double_rctrl": ("double_mod", VK_RCONTROL, "双击右 Ctrl"),
    "double_lctrl": ("double_mod", VK_LCONTROL, "双击左 Ctrl"),
    "double_rshift": ("double_mod", VK_RSHIFT, "双击右 Shift"),
    "double_lshift": ("double_mod", VK_LSHIFT, "双击左 Shift"),
    "double_ralt": ("double_mod", VK_RMENU, "双击右 Alt"),
    "double_lalt": ("double_mod", VK_LMENU, "双击左 Alt"),
    "double_esc": ("double_key", VK_ESCAPE, "双击 Esc"),
    "f8": ("single", VK_F8, "F8"),
    "f9": ("single", VK_F9, "F9"),
    "pause": ("single", VK_PAUSE, "Pause"),
}


def hotkey_display_name(spec: str) -> str:
    return _engine_hotkey_display_name(spec)


class _TapDetector:
    """Zero-hook polling detector for double-tap modifiers, double_esc, or single keys."""

    # Common typing / chord keys that disqualify a modifier press from being a bare tap
    _CHORD_VKS = (0x43, 0x56, 0x58, 0x5A, 0x41, 0x53, 0x46, 0x09, 0x20, 0x0D, 0x08)

    def __init__(self, spec: str, double_tap_sec: float = 0.42):
        self.spec = ""
        self.mode = "none"
        self.vk = 0
        self.label = ""
        self.double_tap_sec = max(0.20, double_tap_sec)
        self._last = False
        self._down_ts = 0.0
        self._tap_ts = 0.0
        self._dirty = False
        self.configure(spec, double_tap_sec)

    def configure(self, spec: str, double_tap_sec: float) -> None:
        s = (spec or "").strip().lower()
        self.spec = s
        self.double_tap_sec = max(0.20, float(double_tap_sec))
        if s in _HOTKEY_META:
            self.mode, self.vk, self.label = _HOTKEY_META[s]
        else:
            self.mode, self.vk, self.label = "none", 0, (spec or "未设置")
        self._last = False
        self._down_ts = 0.0
        self._tap_ts = 0.0
        self._dirty = False

    def _other_key_pressed(self) -> bool:
        if user32 is None:
            return False
        for vk in self._CHORD_VKS:
            if vk != self.vk and (user32.GetAsyncKeyState(vk) & 0x8000):
                return True
        # For Shift modifiers, also check A-Z / 0-9 so typing capital letters never triggers double_rshift!
        if self.vk in (VK_LSHIFT, VK_RSHIFT):
            for vk in range(0x30, 0x5B):
                if user32.GetAsyncKeyState(vk) & 0x8000:
                    return True
        return False

    def poll(self, now: float) -> bool:
        if user32 is None or not self.vk:
            return False
        pressed = bool(user32.GetAsyncKeyState(self.vk) & 0x8000)
        fired = False
        if self.mode == "single":
            if pressed and not self._last:
                fired = True
        elif self.mode == "double_key":
            if pressed and not self._last:
                if (now - self._tap_ts) < self.double_tap_sec:
                    self._tap_ts = 0.0
                    fired = True
                else:
                    self._tap_ts = now
        elif self.mode == "double_mod":
            if pressed and not self._last:
                self._down_ts = now
                self._dirty = False
            elif pressed and self._last:
                if self._other_key_pressed():
                    self._dirty = True
            elif not pressed and self._last:
                if not self._dirty and (now - self._down_ts) < 0.30:
                    if (now - self._tap_ts) < self.double_tap_sec:
                        self._tap_ts = 0.0
                        fired = True
                    else:
                        self._tap_ts = now
        self._last = pressed
        return fired

CK_R, CK_G, CK_B = 2, 3, 4
CK_COLORREF = (CK_B << 16) | (CK_G << 8) | CK_R
CK_QCOLOR = QColor(CK_R, CK_G, CK_B)


def cloak_window(widget: QWidget, name: str) -> tuple[bool, int]:
    hwnd = int(widget.winId()) & 0xFFFFFFFF
    if user32 is None:
        return False, hwnd
    kernel32.SetLastError(0)
    ok = bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    err = int(kernel32.GetLastError()) if not ok else 0
    got = wt.DWORD(0)
    user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(got))
    print(f"[Cloak] {name} hwnd=0x{hwnd:x} ok={ok} err={err} readback=0x{got.value:x}", flush=True)
    return ok, hwnd


def force_foreground(widget: QWidget) -> bool:
    """Bypass Windows background foreground-lock reliably when summoned via GetAsyncKeyState polling."""
    hwnd = int(widget.winId()) & 0xFFFFFFFF
    ok = False
    if user32 is not None and hwnd:
        try:
            fg = user32.GetForegroundWindow()
            cur_tid = kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
            try:
                user32.BringWindowToTop(hwnd)
                ok = bool(user32.SetForegroundWindow(hwnd))
                user32.SetActiveWindow(hwnd)
            finally:
                if attached:
                    user32.AttachThreadInput(fg_tid, cur_tid, False)

            if (int(user32.GetForegroundWindow() or 0) & 0xFFFFFFFF) != hwnd:
                # Fallback when previous foreground window is elevated (UIPI blocks AttachThreadInput)
                user32.keybd_event(0, 0, 0, 0)
                user32.BringWindowToTop(hwnd)
                ok = bool(user32.SetForegroundWindow(hwnd))
                user32.SetActiveWindow(hwnd)
        except Exception:
            pass
    widget.raise_()
    widget.activateWindow()
    return ok


def _markdown_to_banner_html(text: str) -> str:
    """Render common Markdown (headings, **bold**, `code`, bullets) into clean dark-HUD HTML without losing text."""
    lines_out: list[str] = []
    for raw_line in (text or "").splitlines():
        s = raw_line.rstrip()
        if not s.strip():
            lines_out.append('<div style="height:4px;"></div>')
            continue
        m_hdr = re.match(r"^\s*#{1,4}\s+(.*)$", s)
        is_hdr = m_hdr is not None
        body = m_hdr.group(1) if m_hdr is not None else s

        # Protect inline `code` spans before escaping/bolding
        code_slots: list[str] = []

        def _stash_code(m: re.Match[str]) -> str:
            idx = len(code_slots)
            code_slots.append(
                f'<span style="background:#1E293B;color:#38BDF8;font-family:Consolas,monospace;">&nbsp;{_html.escape(m.group(1))}&nbsp;</span>'
            )
            return f"\x00CODE{idx}\x00"

        escaped = _html.escape(re.sub(r"`([^`\n]+)`", _stash_code, body))
        escaped = re.sub(r"\*\*([^*\n]+)\*\*", r'<b style="color:#F8FAFC;">\1</b>', escaped)
        for idx, html_code in enumerate(code_slots):
            escaped = escaped.replace(f"\x00CODE{idx}\x00", html_code)

        if is_hdr:
            lines_out.append(f'<div style="color:#7DD3FC;font-weight:700;margin-top:4px;margin-bottom:1px;">{escaped}</div>')
        else:
            lines_out.append(f'<div style="margin-top:1px;margin-bottom:1px;">{escaped}</div>')
    return '<div style="color:#CBD5E1;line-height:140%;">' + "".join(lines_out) + "</div>"


class SketchCatcher(QWidget):
    """Non-focus-stealing subtle veil catching mouse strokes during Summon-Sketch mode."""

    stroke_started = pyqtSignal(float, float)   # norm 0..1000
    stroke_moved = pyqtSignal(float, float)
    stroke_ended = pyqtSignal()
    undo_requested = pyqtSignal()
    wheel_scrolled = pyqtSignal(int, float, float)  # delta, global_x, global_y

    def __init__(self):
        super().__init__()
        self._cloaked = False
        self._drawing = False
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        geo = QApplication.primaryScreen().geometry()
        self.setGeometry(geo)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(6, 18, 36))
        p.end()

    def activate_catcher(self):
        self.setGeometry(QApplication.primaryScreen().geometry())
        self.show()
        if not self._cloaked and user32 is not None:
            QApplication.processEvents()
            _, hwnd = cloak_window(self, "SketchCatcher")
            ex = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            ex |= win32con.WS_EX_LAYERED | win32con.WS_EX_NOACTIVATE
            win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, ex)
            user32.SetLayeredWindowAttributes(hwnd, 0, 14, LWA_ALPHA)
            cloak_window(self, "SketchCatcher(post-layered)")
            self._cloaked = True

    def deactivate_catcher(self):
        self._drawing = False
        self.hide()

    def _norm(self, pos) -> tuple[float, float]:
        w = max(1, self.width())
        h = max(1, self.height())
        return (pos.x() * 1000.0 / w, pos.y() * 1000.0 / h)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drawing = True
            nx, ny = self._norm(ev.position())
            self.stroke_started.emit(nx, ny)
        elif ev.button() == Qt.MouseButton.RightButton:
            self.undo_requested.emit()

    def mouseMoveEvent(self, ev):
        if self._drawing:
            nx, ny = self._norm(ev.position())
            self.stroke_moved.emit(nx, ny)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            self.stroke_ended.emit()

    def wheelEvent(self, ev):
        dy = int(ev.angleDelta().y())
        if dy != 0:
            gp = ev.globalPosition()
            self.wheel_scrolled.emit(dy, float(gp.x()), float(gp.y()))
            ev.accept()
            return
        super().wheelEvent(ev)


class ColorKeyOverlay(QWidget):
    """Always-click-through cloaked canvas for AI annotations, user cyan strokes, and auto-fade top banner."""

    double_rctrl = pyqtSignal()
    single_esc = pyqtSignal()
    panic_cleared = pyqtSignal()
    human_action = pyqtSignal()
    alt_state_changed = pyqtSignal(bool)
    voice_pressed = pyqtSignal()
    voice_hold_engaged = pyqtSignal()
    voice_hold_released = pyqtSignal()
    voice_tapped = pyqtSignal()

    def __init__(
        self,
        *,
        summon_key: str = "ctrl+space",
        voice_key: str = "rctrl+space",
        panic_key: str = "double_rshift",
        double_tap_ms: int | None = None,
        double_rctrl_ms: int = 420,
        voice_hold_threshold_ms: int = 320,
        voice_mode: str = "hybrid",
        default_fade_ms: int = 1800,
        annotation_auto_fade_sec: float = 0.0,
        draw_animation_ms: int = 280,
        default_arrow_color: str = "#FF453A",
    ):
        super().__init__()
        tap_ms = double_tap_ms if double_tap_ms is not None else double_rctrl_ms
        self.double_tap_sec = max(0.20, tap_ms / 1000.0)
        self.default_fade_sec = max(0.5, default_fade_ms / 1000.0)
        self.annotation_auto_fade_sec = max(0.0, float(annotation_auto_fade_sec))
        self.draw_animation_sec = max(0.0, int(draw_animation_ms) / 1000.0)
        self.default_arrow_color = str(default_arrow_color or "#FF453A")
        self._hwnd = 0

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setGeometry(QApplication.primaryScreen().geometry())

        self.annotations: list[dict] = []
        self.script_layers: dict[str, list[dict]] = {}
        self._ann_born_ts: float = 0.0
        self._ann_expire_ts: float = 0.0
        self._layer_born_ts: dict[str, float] = {}
        self.user_strokes: list[list[tuple[float, float]]] = []
        self.top_toast: str = ""
        self.detail_line: str = ""
        self.busy_text: str = ""
        self.pulse_phase: float = 0.0

        # Scrollable HUD banner state (hover wheel scrolls long replies without blocking clicks!)
        self._banner_scroll_y: int = 0
        self._banner_max_scroll: int = 0
        self._banner_box_rect: QRectF | None = None
        self._banner_doc_cache_key: tuple[str, int] = ("", 0)
        self._banner_doc_cache: QTextDocument | None = None
        self._mouse_hook: Any = None
        self._mouse_hook_proc: Any = None
        self._wheel_ignore_rects_fn: Callable[[], list[QRect]] | None = None

        # Smooth fade-out state for transient toasts
        self._fade_deadline: float = 0.0
        self._fade_duration: float = 0.55
        self._current_alpha: int = 255
        self._summon_active: bool = False

        # Non-intrusive top-right corner toast (e.g. incoming mail alert; never overwrites main HUD banner)
        self._corner_toast_text: str = ""
        self._corner_toast_deadline: float = 0.0

        # Configurable key detectors + Win64 WH_KEYBOARD_LL chord hook
        self._summon_det = _TapDetector(summon_key, self.double_tap_sec)
        self._panic_det = _TapDetector(panic_key, self.double_tap_sec)
        self.summon_label: str = hotkey_display_name(summon_key)
        self.voice_label: str = hotkey_display_name(voice_key)
        self.panic_label: str = hotkey_display_name(panic_key)
        self._hk_machine = HotkeyStateMachine(
            summon=summon_key,
            voice=voice_key,
            panic=panic_key,
            double_tap_ms=int(tap_ms),
            voice_hold_threshold_ms=int(voice_hold_threshold_ms),
            voice_mode=str(voice_mode or "hybrid"),
        )
        self._kbd_hook = WinKeyboardHook(self._hk_machine, self._on_kbd_hook_event)
        self._last_esc = False
        self._last_lbtn = False
        self._last_enter = False
        self._last_alt = False

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(28)

    def _on_kbd_hook_event(self, ev_name: str, payload: dict[str, Any]) -> None:
        if ev_name == "summon":
            print(f"[Hotkey] Summon ({payload.get('spec', '')})!", flush=True)
            self.double_rctrl.emit()
        elif ev_name == "panic":
            if not (self._summon_active and self._hk_machine.panic_spec.raw == "double_esc"):
                print(f"[Panic] {payload.get('spec', '')} -> clear & auto-fade!", flush=True)
                self.panic_cleared.emit()
        elif ev_name == "voice_down":
            self.voice_pressed.emit()
        elif ev_name == "voice_hold_engaged":
            self.voice_hold_engaged.emit()
        elif ev_name == "voice_hold_up":
            self.voice_hold_released.emit()
        elif ev_name == "voice_tap_up":
            self.voice_tapped.emit()

    def apply_hotkey_config(
        self,
        *,
        summon_key: str,
        panic_key: str,
        voice_key: str = "rctrl+space",
        double_tap_ms: int = 420,
        voice_hold_threshold_ms: int = 320,
        voice_mode: str = "hybrid",
        default_fade_ms: int | None = None,
        annotation_auto_fade_sec: float | None = None,
        draw_animation_ms: int | None = None,
        default_arrow_color: str | None = None,
    ) -> None:
        self.double_tap_sec = max(0.20, int(double_tap_ms) / 1000.0)
        if default_fade_ms is not None:
            self.default_fade_sec = max(0.5, int(default_fade_ms) / 1000.0)
        if annotation_auto_fade_sec is not None:
            self.annotation_auto_fade_sec = max(0.0, float(annotation_auto_fade_sec))
            if self.annotation_auto_fade_sec <= 0.0:
                self._ann_expire_ts = 0.0
        if draw_animation_ms is not None:
            self.draw_animation_sec = max(0.0, int(draw_animation_ms) / 1000.0)
        if default_arrow_color:
            self.default_arrow_color = str(default_arrow_color)
        self._summon_det.configure(summon_key, self.double_tap_sec)
        self._panic_det.configure(panic_key, self.double_tap_sec)
        self._hk_machine.configure(
            summon=summon_key,
            voice=voice_key,
            panic=panic_key,
            double_tap_ms=int(double_tap_ms),
            voice_hold_threshold_ms=int(voice_hold_threshold_ms),
            voice_mode=str(voice_mode or "hybrid"),
        )
        self.summon_label = hotkey_display_name(summon_key)
        self.voice_label = hotkey_display_name(voice_key)
        self.panic_label = hotkey_display_name(panic_key)

    def show_and_cloak(self):
        self.show()
        QApplication.processEvents()
        _, hwnd = cloak_window(self, "ColorKeyOverlay")
        self._hwnd = hwnd
        if user32 is not None:
            ex = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            ex |= win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE
            win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, ex)
            user32.SetLayeredWindowAttributes(hwnd, CK_COLORREF, 255, LWA_COLORKEY | LWA_ALPHA)
            cloak_window(self, "ColorKeyOverlay(post-layered)")
            self._install_wheel_hook()
            self._kbd_hook.start()
        self.update()

    def stop_hooks(self) -> None:
        try:
            self._kbd_hook.stop()
        except Exception:
            pass

    def set_wheel_ignore_rects_provider(self, fn: Callable[[], list[QRect]]) -> None:
        self._wheel_ignore_rects_fn = fn

    def _install_wheel_hook(self) -> None:
        if user32 is None or _HOOKPROC is None or _MSLLHOOKSTRUCT is None or self._mouse_hook:
            return
        try:
            def _proc(nCode: int, wParam: int, lParam: int) -> int:
                if nCode >= 0 and wParam == WM_MOUSEWHEEL and self._banner_max_scroll > 0 and self._banner_box_rect is not None:
                    try:
                        gpos = QCursor.pos()
                        ignored = False
                        if self._wheel_ignore_rects_fn is not None:
                            for r in self._wheel_ignore_rects_fn():
                                if r.contains(gpos):
                                    ignored = True
                                    break
                        if not ignored:
                            local = self.mapFromGlobal(gpos)
                            if self._banner_box_rect.contains(QPointF(local.x(), local.y())):
                                ms = _MSLLHOOKSTRUCT.from_address(int(lParam))
                                delta = int(ctypes.c_short((ms.mouseData >> 16) & 0xFFFF).value)
                                if delta != 0:
                                    QTimer.singleShot(0, lambda d=delta: self.scroll_banner(d))
                                    return 1
                    except Exception:
                        pass
                return int(user32.CallNextHookEx(self._mouse_hook, nCode, wParam, lParam))

            self._mouse_hook_proc = _HOOKPROC(_proc)
            self._mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._mouse_hook_proc, None, 0)
            print(f"[WheelHook] installed={bool(self._mouse_hook)} handle={self._mouse_hook}", flush=True)
        except Exception as e:
            print(f"[WheelHook] failed: {e}", flush=True)
            self._mouse_hook = None

    def uninstall_wheel_hook(self) -> None:
        if user32 is not None and self._mouse_hook:
            try:
                user32.UnhookWindowsHookEx(self._mouse_hook)
            except Exception:
                pass
            self._mouse_hook = None
            self._mouse_hook_proc = None

    def closeEvent(self, ev):
        self.uninstall_wheel_hook()
        super().closeEvent(ev)

    def scroll_banner(self, angle_delta_y: int) -> bool:
        """Scroll long HUD reply text smoothly by mouse wheel or PageUp/PageDown."""
        if self._banner_max_scroll <= 0 or angle_delta_y == 0:
            return False
        step = max(24, int(round(abs(angle_delta_y) / 120.0 * 48)))
        new_y = self._banner_scroll_y - step if angle_delta_y > 0 else self._banner_scroll_y + step
        new_y = max(0, min(self._banner_max_scroll, new_y))
        if new_y != self._banner_scroll_y:
            self._banner_scroll_y = new_y
            self.update()
            return True
        return True

    def handle_external_wheel(self, angle_delta_y: int, global_x: float, global_y: float) -> bool:
        if self._banner_max_scroll <= 0 or self._banner_box_rect is None:
            return False
        local = self.mapFromGlobal(QPointF(global_x, global_y).toPoint())
        if self._banner_box_rect.contains(QPointF(local.x(), local.y())):
            return self.scroll_banner(angle_delta_y)
        return False

    def _set_layer_alpha(self, alpha: int) -> None:
        a = max(0, min(255, int(alpha)))
        if a == self._current_alpha:
            return
        self._current_alpha = a
        if user32 is not None and self._hwnd:
            user32.SetLayeredWindowAttributes(self._hwnd, CK_COLORREF, a, LWA_COLORKEY | LWA_ALPHA)

    def set_summon_active(self, active: bool) -> None:
        self._summon_active = active
        if active:
            self._fade_deadline = 0.0
            self._set_layer_alpha(255)
        self.update()

    def add_stroke_start(self, nx: float, ny: float) -> None:
        self._fade_deadline = 0.0
        self._set_layer_alpha(255)
        self.user_strokes.append([(nx, ny)])
        self.update()

    def add_stroke_point(self, nx: float, ny: float) -> None:
        if not self.user_strokes:
            self.user_strokes.append([(nx, ny)])
        else:
            last = self.user_strokes[-1][-1]
            if abs(nx - last[0]) + abs(ny - last[1]) >= 2.2:
                self.user_strokes[-1].append((nx, ny))
        self.update()

    def undo_stroke(self) -> int:
        if self.user_strokes:
            self.user_strokes.pop()
            self.update()
        return len(self.user_strokes)

    def clear_user_strokes(self) -> None:
        self.user_strokes = []
        self.update()

    def set_busy(self, text: str) -> None:
        self._fade_deadline = 0.0
        self._set_layer_alpha(255)
        self.busy_text = text
        self.update()

    def set_present(
        self,
        annotations: list[dict],
        top_toast: str,
        detail_line: str = "",
        *,
        transient: bool = False,
        fade_sec: float | None = None,
        keep_user_strokes: bool = False,
    ) -> None:
        now = time.monotonic()
        self.busy_text = ""
        self.annotations = annotations or []
        self._ann_born_ts = now if self.annotations else 0.0
        self._ann_expire_ts = (
            (now + self.annotation_auto_fade_sec)
            if (self.annotations and self.annotation_auto_fade_sec > 0.0)
            else 0.0
        )
        if not keep_user_strokes:
            self.user_strokes = []
        self.top_toast = top_toast or ""
        self.detail_line = detail_line or ""
        self._banner_scroll_y = 0
        self._set_layer_alpha(255)
        if transient and not self.annotations and not self.script_layers:
            hold = fade_sec if fade_sec is not None else self.default_fade_sec
            self._fade_deadline = now + hold
        else:
            self._fade_deadline = 0.0
        self.update()

    def set_script_layer(self, layer: str, items: list[dict], *, replace: bool = True) -> None:
        """Upsert a named layer drawn by Agent `sky_script` (independent of top HUD banner)."""
        now = time.monotonic()
        key = str(layer or "default")
        if replace or key not in self.script_layers:
            self.script_layers[key] = list(items)
        else:
            self.script_layers[key].extend(items)
        if not self.script_layers[key]:
            self.script_layers.pop(key, None)
            self._layer_born_ts.pop(key, None)
        else:
            self._layer_born_ts[key] = now
            self._fade_deadline = 0.0
            self._set_layer_alpha(255)
            if self.annotation_auto_fade_sec > 0.0:
                self._ann_expire_ts = now + self.annotation_auto_fade_sec
        self.update()

    def clear_script_layers(self, layer: str | None = None) -> None:
        if layer is None:
            self.script_layers.clear()
            self._layer_born_ts.clear()
        else:
            self.script_layers.pop(str(layer), None)
            self._layer_born_ts.pop(str(layer), None)
        self.update()

    def show_transient_toast(self, top_toast: str, detail_line: str = "", *, clear_annotations: bool = False) -> None:
        if clear_annotations:
            self.annotations = []
            self.script_layers.clear()
            self._layer_born_ts.clear()
            self._ann_born_ts = 0.0
            self._ann_expire_ts = 0.0
            self.user_strokes = []
            self._corner_toast_text = ""
            self._corner_toast_deadline = 0.0
        self.busy_text = ""
        self.top_toast = top_toast
        self.detail_line = detail_line
        self._banner_scroll_y = 0
        self._set_layer_alpha(255)
        self._fade_deadline = time.monotonic() + self.default_fade_sec
        self.update()

    def show_corner_toast(
        self,
        text: str,
        *,
        duration_ms: int | None = None,
        persistent: bool = False,
    ) -> None:
        """Show a sleek corner status pill (auto-fading by default, or persistent until cleared/replaced)."""
        msg = " ".join((text or "").split()).strip()
        if not msg:
            return
        self._corner_toast_text = msg
        if persistent:
            self._corner_toast_deadline = 0.0
        else:
            dur = (float(duration_ms) / 1000.0) if duration_ms is not None else min(self.default_fade_sec, 2.5)
            dur = max(0.5, min(6.0, dur))
            self._corner_toast_deadline = time.monotonic() + dur
        self._set_layer_alpha(255)
        self.update()

    def clear_corner_toast(self) -> None:
        if self._corner_toast_text or self._corner_toast_deadline > 0.0:
            self._corner_toast_text = ""
            self._corner_toast_deadline = 0.0
            self.update()

    def _get_sub_doc(self, sub_line: str, text_w: int, font: QFont) -> QTextDocument:
        key = (sub_line, int(text_w))
        if self._banner_doc_cache is not None and self._banner_doc_cache_key == key:
            return self._banner_doc_cache
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(font)
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        doc.setDefaultTextOption(opt)
        doc.setHtml(_markdown_to_banner_html(sub_line))
        doc.setTextWidth(float(max(120, text_w)))
        self._banner_doc_cache_key = key
        self._banner_doc_cache = doc
        return doc

    def _compute_banner_layout(self) -> dict[str, Any] | None:
        """Compute dynamic word-wrapped & scrollable top-center HUD banner geometry."""
        main_line = (self.busy_text or self.top_toast or "").strip()
        if not main_line:
            self._banner_box_rect = None
            self._banner_max_scroll = 0
            return None
        sub_line = "" if self.busy_text else (self.detail_line or "").strip()

        f1 = QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold)
        f2 = QFont("Microsoft YaHei UI", 9)
        fm1 = QFontMetrics(f1)

        pad_x = 18
        pad_y = 9
        gap = 6
        track_reserve = 10  # thin right-edge scroll indicator lane
        max_banner_w = max(360, min(self.width() - 80, 860))
        max_text_w = max(240, max_banner_w - pad_x * 2 - track_reserve)
        cap_ratio = 0.34 if self._summon_active else 0.40
        max_banner_h = max(200, int(self.height() * cap_ratio))

        base_flags = int(Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap)
        r1 = fm1.boundingRect(QRect(0, 0, max_text_w, 2000), base_flags, main_line)
        flags1 = base_flags
        if r1.width() > max_text_w:
            flags1 = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextWrapAnywhere)
            r1 = fm1.boundingRect(QRect(0, 0, max_text_w, 2000), flags1, main_line)
        elif r1.height() > fm1.lineSpacing() * 2 + 4:
            flags1 = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap)
            r1 = fm1.boundingRect(QRect(0, 0, max_text_w, 2000), flags1, main_line)
        h1 = max(fm1.lineSpacing(), r1.height() + 2)

        sub_doc: QTextDocument | None = None
        full_sub_h = 0
        sub_ideal_w = 0
        if sub_line:
            sub_doc = self._get_sub_doc(sub_line, max_text_w, f2)
            full_sub_h = int(math.ceil(sub_doc.size().height())) + 2
            sub_ideal_w = int(math.ceil(min(float(max_text_w), sub_doc.idealWidth())))

        content_w = max(r1.width(), sub_ideal_w)
        est_total_h = pad_y * 2 + h1 + ((gap + full_sub_h) if sub_line else 0)
        min_w = 420 if (sub_line and est_total_h > max_banner_h) else 180
        tw = min(max_banner_w, max(min_w, content_w + pad_x * 2 + track_reserve + 6))
        actual_text_w = max(120, int(tw - pad_x * 2 - track_reserve))
        if sub_line and sub_doc is not None and actual_text_w != max_text_w:
            sub_doc = self._get_sub_doc(sub_line, actual_text_w, f2)
            full_sub_h = int(math.ceil(sub_doc.size().height())) + 2

        total_h = pad_y * 2 + h1 + ((gap + full_sub_h) if sub_line else 0)
        scrollable = False
        footer_h = 0
        vis_sub_h = full_sub_h
        max_scroll = 0
        if total_h > max_banner_h:
            if sub_line:
                scrollable = True
                footer_h = 18
                avail = max(60, max_banner_h - pad_y * 2 - gap - footer_h)
                h1 = min(h1, int(avail * 0.45))
                vis_sub_h = max(36, avail - h1)
                max_scroll = max(0, full_sub_h - vis_sub_h)
                total_h = max_banner_h
            else:
                h1 = max(36, max_banner_h - pad_y * 2)
                total_h = max_banner_h

        self._banner_max_scroll = max_scroll
        if self._banner_scroll_y > max_scroll:
            self._banner_scroll_y = max_scroll

        th = max(34, total_h)
        rx = (self.width() - tw) / 2.0
        ry = 10.0
        box_rect = QRectF(rx, ry, tw, th)
        self._banner_box_rect = box_rect
        if sub_line:
            main_rect = QRectF(rx + pad_x, ry + pad_y, actual_text_w, h1)
            sub_rect: QRectF | None = QRectF(rx + pad_x, ry + pad_y + h1 + gap, actual_text_w, vis_sub_h)
        else:
            main_rect = QRectF(rx + pad_x, ry + (th - h1) / 2.0, tw - pad_x * 2, h1)
            sub_rect = None
        footer_rect = (
            QRectF(rx + pad_x, ry + th - footer_h - 3, tw - pad_x * 2, footer_h)
            if (scrollable and max_scroll > 0)
            else None
        )
        bottom_y = int(math.ceil(ry + th)) + 6
        return {
            "box_rect": box_rect,
            "main_rect": main_rect,
            "sub_rect": sub_rect,
            "footer_rect": footer_rect,
            "f1": f1,
            "f2": f2,
            "flags1": flags1,
            "sub_doc": sub_doc,
            "full_sub_h": full_sub_h,
            "vis_sub_h": vis_sub_h,
            "max_scroll": max_scroll,
            "bottom_y": bottom_y,
        }

    def banner_bottom_y(self) -> int:
        """Return bottom pixel Y of the top-center HUD banner so CommandPalette docks right underneath."""
        layout = self._compute_banner_layout()
        return int(layout["bottom_y"]) if layout is not None else 14

    def set_banner_text(self, top_toast: str, detail_line: str = "") -> None:
        """Update only the top-center banner text (used for seamless summon restore & reply-history live preview)."""
        self._fade_deadline = 0.0
        self._set_layer_alpha(255)
        self.busy_text = ""
        self.top_toast = top_toast or ""
        self.detail_line = detail_line or ""
        self._banner_scroll_y = 0
        self.update()

    def to_pt(self, nx: float, ny: float) -> QPointF:
        return QPointF(nx * self.width() / 1000.0, ny * self.height() / 1000.0)

    def to_rect(self, box: list[float]) -> QRectF:
        return QRectF(self.to_pt(box[0], box[1]), self.to_pt(box[2], box[3])).normalized()

    def _on_tick(self):
        self.pulse_phase = (self.pulse_phase + 0.16) % 6.28318
        now = time.monotonic()

        # Optional auto-clear for annotations (OFF by default when annotation_auto_fade_sec == 0)
        if self._ann_expire_ts > 0.0 and now >= self._ann_expire_ts:
            self._ann_expire_ts = 0.0
            self.annotations = []
            self.script_layers.clear()
            self._layer_born_ts.clear()
            self.update()

        # Auto-expire non-intrusive corner toast (never touches main HUD banner or layer alpha)
        if self._corner_toast_deadline > 0.0 and now >= self._corner_toast_deadline:
            self._corner_toast_deadline = 0.0
            self._corner_toast_text = ""
            self.update()

        # Smooth auto-fade for transient toasts (never fade the whole layer while a corner toast is visible)
        if self._fade_deadline > 0.0:
            rem = self._fade_deadline - now
            if rem <= 0.0:
                self._fade_deadline = 0.0
                self.top_toast = ""
                self.detail_line = ""
                self._set_layer_alpha(255)
                self.update()
            elif self._corner_toast_text:
                self._set_layer_alpha(255)
            elif rem < self._fade_duration and not self.annotations and not self.script_layers and not self.user_strokes:
                frac = max(0.0, min(1.0, rem / self._fade_duration))
                self._set_layer_alpha(int(255 * frac))

        if user32 is None:
            return

        # 1. Configurable Summon / Voice / Panic hotkeys (WH_KEYBOARD_LL handles all when active;
        #    polling fallback stays alive if hook couldn't install)
        if self._kbd_hook.active:
            for ev_name, payload in self._hk_machine.poll_hold_timer(now):
                self._on_kbd_hook_event(ev_name, payload)
        else:
            if self._summon_det.poll(now):
                print(f"[Hotkey] Summon ({self._summon_det.spec})!", flush=True)
                self.double_rctrl.emit()
            if not (self._summon_active and self._panic_det.spec == "double_esc"):
                if self._panic_det.poll(now):
                    print(f"[Panic] {self._panic_det.spec} -> clear & auto-fade!", flush=True)
                    self.panic_cleared.emit()

        # 2. Esc ONLY cancels while Summon palette is open (never collides with Web/IDE Esc globally!)
        esc = bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)
        if esc and not self._last_esc and self._summon_active:
            self.single_esc.emit()
        self._last_esc = esc

        # 4. Alt hold toggles temporary desktop passthrough while sketching
        alt = bool(user32.GetAsyncKeyState(VK_MENU) & 0x8000)
        if alt != self._last_alt:
            self._last_alt = alt
            if self._summon_active:
                self.alt_state_changed.emit(alt)

        # 5. Human action gate for smart auto-advance
        lbtn = bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
        ent = bool(user32.GetAsyncKeyState(VK_RETURN) & 0x8000)
        if not self._summon_active and ((lbtn and not self._last_lbtn) or (ent and not self._last_enter)):
            self.human_action.emit()
        self._last_lbtn = lbtn
        self._last_enter = ent

        # Repaint only while actually animating (hand-drawn stroke reveal or pulsing boxes / busy) — 0 idle CPU in games!
        animating = bool(self.busy_text)
        if not animating and self.draw_animation_sec > 0.0:
            if self.annotations and (now - self._ann_born_ts) < self.draw_animation_sec + 0.08:
                animating = True
            elif any((now - ts) < self.draw_animation_sec + 0.08 for ts in self._layer_born_ts.values()):
                animating = True
        if not animating and any(it.get("type") == "box" for it in self.annotations):
            animating = True
        if animating:
            self.update()

    def _draw_hand_label(self, p: QPainter, rx: float, ry: float, rw: float, rh: float, text: str, accent: QColor):
        font = QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold)
        p.setFont(font)
        # High-contrast dark ink card with colored accent bar/border — crisp over both dark games and bright apps
        p.setPen(QPen(accent, 2))
        p.setBrush(QBrush(QColor(15, 23, 42)))
        p.drawRect(QRectF(rx, ry, rw, rh))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(accent))
        p.drawRect(QRectF(rx, ry, 4.0, rh))
        p.setPen(QColor(248, 250, 252))
        p.drawText(QRectF(rx + 9.0, ry, rw - 14.0, rh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def _paint_annotation_batch(
        self,
        p: QPainter,
        items: list[dict],
        born_ts: float,
        now: float,
        pulse: float,
        occupied: list[tuple[float, float, float, float]],
        top_safe: float,
    ) -> None:
        if not items:
            return
        font = QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold)
        fm = QFontMetrics(font)

        def _measure(txt: str) -> tuple[float, float]:
            return (float(fm.horizontalAdvance(txt)), float(fm.height()))

        if self.draw_animation_sec > 0.0 and born_ts > 0.0:
            prog = max(0.05, min(1.0, (now - born_ts) / self.draw_animation_sec))
        else:
            prog = 1.0

        halo_color = QColor(11, 18, 32)
        for it in items:
            t = str(it.get("type") or "").strip().lower()
            col = QColor(it.get("color") or self.default_arrow_color)
            lbl = str(it.get("label") or it.get("text") or "").strip()

            if t == "box" and len(it.get("box") or []) == 4:
                rc = self.to_rect(it["box"])
                p.setPen(QPen(halo_color, 6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rc)
                p.setPen(QPen(col, 3))
                p.drawRect(rc.adjusted(-pulse * 2.0, -pulse * 2.0, pulse * 2.0, pulse * 2.0))
                if lbl:
                    tw, th = _measure(lbl)
                    lw, lh = min(460.0, tw + 24.0), max(28.0, th + 10.0)
                    ly = (rc.top() - lh - 6.0) if rc.top() > top_safe + lh + 6.0 else (rc.bottom() + 6.0)
                    lx = max(10.0, min(rc.left(), self.width() - lw - 10.0))
                    ly = max(top_safe, min(ly, self.height() - lh - 46.0))
                    self._draw_hand_label(p, lx, ly, lw, lh, lbl, col)
                    occupied.append((lx, ly, lw, lh))
                continue

            strokes, labels = build_annotation_geometry(
                it,
                float(self.width()),
                float(self.height()),
                progress=prog,
                occupied=occupied,
                measure_text_fn=_measure,
                top_safe=top_safe,
                default_color=self.default_arrow_color,
            )
            for st in strokes:
                scol = QColor(st.color)
                p.setPen(Qt.PenStyle.NoPen)
                # Pass 1: ALL outer halos first so shaft & both arrowhead wings fuse seamlessly
                p.setBrush(QBrush(halo_color))
                if st.halo:
                    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in st.halo]))
                for w_halo, _ in st.wings:
                    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in w_halo]))
                # Pass 2: ALL bright marker ink on top
                p.setBrush(QBrush(scol))
                if st.ink:
                    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in st.ink]))
                for _, w_ink in st.wings:
                    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in w_ink]))
            for lb in labels:
                rx, ry, rw, rh = lb.rect
                self._draw_hand_label(p, rx, ry, rw, rh, lb.text, QColor(lb.color))

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.fillRect(self.rect(), CK_QCOLOR)
        pulse = (math.sin(self.pulse_phase) + 1.0) * 0.5
        now = time.monotonic()

        # 1. User's vivid cyan freehand strokes (bidirectional canvas!)
        for st in self.user_strokes:
            if len(st) == 1:
                pt = self.to_pt(st[0][0], st[0][1])
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(0, 0, 0)))
                p.drawEllipse(pt, 7, 7)
                p.setBrush(QBrush(QColor("#00EBFF")))
                p.drawEllipse(pt, 5, 5)
            elif len(st) >= 2:
                pts = [self.to_pt(x, y) for x, y in st]
                p.setPen(QPen(QColor(0, 0, 0), 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                for i in range(len(pts) - 1):
                    p.drawLine(pts[i], pts[i + 1])
                p.setPen(QPen(QColor("#00EBFF"), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                for i in range(len(pts) - 1):
                    p.drawLine(pts[i], pts[i + 1])

        # 2. AI hand-drawn guidance annotations + script canvas layers
        occupied: list[tuple[float, float, float, float]] = []
        top_safe = float(self.banner_bottom_y()) + 8.0
        self._paint_annotation_batch(p, self.annotations, self._ann_born_ts, now, pulse, occupied, top_safe)
        for layer_name, layer_items in self.script_layers.items():
            self._paint_annotation_batch(
                p,
                layer_items,
                self._layer_born_ts.get(layer_name, 0.0),
                now,
                pulse,
                occupied,
                top_safe,
            )

        # 3. Top-center Win10-safe auto-wrapping & wheel-scrollable HUD banner
        layout = self._compute_banner_layout()
        if layout is not None:
            box_rect: QRectF = layout["box_rect"]
            main_rect: QRectF = layout["main_rect"]
            sub_rect: QRectF | None = layout["sub_rect"]
            footer_rect: QRectF | None = layout["footer_rect"]
            f1: QFont = layout["f1"]
            flags1: int = layout["flags1"]
            sub_doc: QTextDocument | None = layout["sub_doc"]
            full_sub_h: int = int(layout["full_sub_h"])
            vis_sub_h: int = int(layout["vis_sub_h"])
            max_scroll: int = int(layout["max_scroll"])

            main_line = (self.busy_text or self.top_toast or "").strip()
            bd = QColor("#38BDF8") if self.busy_text else QColor("#22C55E")
            p.setPen(QPen(bd, 2))
            p.setBrush(QBrush(QColor(15, 23, 42)))
            p.drawRect(box_rect)

            # Inside opaque dark card it is safe to enable crisp text rendering
            p.save()
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            p.setFont(f1)
            p.setPen(QColor(248, 250, 252))
            p.drawText(main_rect, flags1, main_line)

            if sub_rect is not None and sub_doc is not None:
                p.save()
                p.setClipRect(sub_rect)
                p.translate(sub_rect.left(), sub_rect.top() - float(self._banner_scroll_y))
                sub_doc.drawContents(p, QRectF(0.0, float(self._banner_scroll_y), sub_rect.width(), sub_rect.height() + 4.0))
                p.restore()

                # Sleek thin scroll progress indicator on the right edge when content overflows
                if max_scroll > 0 and full_sub_h > 0:
                    track_x = box_rect.right() - 8.0
                    track_y = sub_rect.top() + 2.0
                    track_h = max(16.0, sub_rect.height() - 4.0)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(QColor(30, 41, 59)))
                    p.drawRect(QRectF(track_x, track_y, 3.0, track_h))
                    thumb_h = max(20.0, track_h * (vis_sub_h / float(full_sub_h)))
                    ratio = self._banner_scroll_y / float(max(1, max_scroll))
                    thumb_y = track_y + (track_h - thumb_h) * ratio
                    p.setBrush(QBrush(QColor("#38BDF8")))
                    p.drawRect(QRectF(track_x, thumb_y, 3.0, thumb_h))

            if footer_rect is not None and max_scroll > 0:
                pct = int(round((self._banner_scroll_y + vis_sub_h) * 100.0 / max(1, full_sub_h)))
                hint = (
                    "↑ 已到底部 · 鼠标悬停滚轮或 PgUp 上翻"
                    if self._banner_scroll_y >= max_scroll
                    else f"↕ 鼠标移至卡片上滚轮或 PgDn 查看更多 ({min(99, pct)}%)"
                )
                p.setFont(QFont("Microsoft YaHei UI", 8))
                p.setPen(QColor("#38BDF8"))
                p.drawText(footer_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, hint)
            p.restore()

        # 4. Non-intrusive top-right corner toast (e.g. incoming mail alert / live voice status; solid rect -> zero colorkey fringing)
        if self._corner_toast_text:
            cf = QFont("Microsoft YaHei UI", 9, QFont.Weight.DemiBold)
            cfm = QFontMetrics(cf)
            max_cw = max(220, min(460, self.width() // 2))
            elided = cfm.elidedText(self._corner_toast_text, Qt.TextElideMode.ElideRight, max_cw - 24)
            cw = min(max_cw, cfm.horizontalAdvance(elided) + 24)
            ch = 32.0
            cx = float(self.width()) - float(cw) - 16.0
            cy = 12.0
            if layout is not None:
                b_rect: QRectF = layout["box_rect"]
                if cx < b_rect.right() + 12.0:
                    cy = b_rect.bottom() + 6.0
            c_rect = QRectF(cx, cy, float(cw), ch)
            is_rec = self._corner_toast_text.startswith(("🔴", "🎤"))
            border_col = QColor("#EF4444") if is_rec else QColor("#38BDF8")
            p.setPen(QPen(border_col, 1.5 if is_rec else 1))
            p.setBrush(QBrush(QColor(15, 23, 42)))
            p.drawRect(c_rect)
            p.save()
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            p.setFont(cf)
            p.setPen(QColor(248, 250, 252))
            p.drawText(QRectF(cx + 10.0, cy, float(cw) - 20.0, ch), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
            p.restore()
        p.end()

    def _draw_tag(self, p: QPainter, x: float, y: float, text: str, bg: QColor):
        font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold)
        p.setFont(font)
        w = min(460, p.fontMetrics().horizontalAdvance(text) + 18)
        h = 24
        x = max(8.0, min(x, self.width() - w - 8.0))
        y = max(72.0, min(y, self.height() - h - 8.0))
        p.setPen(QPen(QColor(255, 255, 255), 1))
        p.setBrush(QBrush(bg))
        p.drawRect(QRectF(x, y, w, h))
        p.setPen(QColor(255, 255, 255))
        p.drawText(QRectF(x + 4, y, w - 8, h), Qt.AlignmentFlag.AlignCenter, text)

    def _draw_callout(self, p: QPainter, x: float, y: float, text: str):
        if not text:
            return
        font = QFont("Microsoft YaHei UI", 10)
        p.setFont(font)
        w = min(540, p.fontMetrics().horizontalAdvance(text) + 28)
        h = 34
        x = max(8.0, min(x, self.width() - w - 8.0))
        y = max(74.0, min(y, self.height() - h - 8.0))
        p.setPen(QPen(QColor("#EF4444"), 2))
        p.setBrush(QBrush(QColor(255, 255, 255)))
        p.drawRect(QRectF(x, y, w, h))
        p.setPen(QColor(15, 23, 42))
        p.drawText(QRectF(x + 10, y, w - 20, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)


class _MicButton(QPushButton):
    """Push-to-Talk + Click-to-Toggle microphone button with dynamic hotkey tooltip."""

    mic_pressed = pyqtSignal()
    mic_hold_engaged = pyqtSignal()
    mic_hold_released = pyqtSignal()
    mic_tapped = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__("🎤", parent)
        self.hold_threshold_ms: int = 320
        self.voice_mode: str = "hybrid"
        self._voice_state: str = "idle"
        self._down_ts: float = 0.0
        self._holding: bool = False
        self._mouse_down: bool = False
        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.timeout.connect(self._on_hold_timeout)
        self.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.set_voice_state("idle")

    def configure_tooltip(self, voice_label: str, voice_mode: str = "hybrid", hold_threshold_ms: int = 320) -> None:
        self.voice_mode = (voice_mode or "hybrid").strip().lower()
        self.hold_threshold_ms = max(150, int(hold_threshold_ms))
        hk_txt = voice_label or "未设置"
        if self.voice_mode == "hold":
            hint = "按住说话，松开结束"
        elif self.voice_mode == "toggle":
            hint = "点击开始/停止收音（说完自动停）"
        else:
            hint = "轻点切换收音 / 按住说话松开结束"
        self.setToolTip(f"语音输入（快捷键: {hk_txt}）\n{hint}")

    def set_voice_state(self, state: str, detail: str = "") -> None:
        self._voice_state = state or "idle"
        if self._voice_state == "listening_hold":
            self.setText("● 松开发送")
            self.setStyleSheet(
                "QPushButton { background: #BE123C; color: #FFF1F2; border: 1px solid #FB7185; padding: 5px 10px; }"
            )
        elif self._voice_state in ("listening_toggle", "listening_wake", "listening_followup"):
            self.setText("● 聆听中")
            self.setStyleSheet(
                "QPushButton { background: #DC2626; color: #FEF2F2; border: 1px solid #F87171; padding: 5px 10px; }"
                "QPushButton:hover { background: #B91C1C; }"
            )
        elif self._voice_state == "debouncing":
            self.setText("… 停顿确认")
            self.setStyleSheet(
                "QPushButton { background: #B45309; color: #FEF3C7; border: 1px solid #FBBF24; padding: 5px 10px; }"
            )
        elif self._voice_state == "transcribing":
            self.setText("⏳ 识别中")
            self.setStyleSheet(
                "QPushButton { background: #0369A1; color: #E0F2FE; border: 1px solid #38BDF8; padding: 5px 10px; }"
            )
        else:
            self.setText("🎤 语音")
            self.setStyleSheet(
                "QPushButton { background: #1E293B; color: #E2E8F0; border: 1px solid #38BDF8; padding: 5px 10px; }"
                "QPushButton:hover { background: #334155; border-color: #7DD3FC; }"
            )

    def _on_hold_timeout(self) -> None:
        if self._mouse_down and self.voice_mode in ("hybrid", "hold"):
            self._holding = True
            self.mic_hold_engaged.emit()

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._mouse_down = True
            self._holding = self.voice_mode == "hold"
            self._down_ts = time.monotonic()
            self.mic_pressed.emit()
            if self.voice_mode in ("hybrid", "hold"):
                self._hold_timer.start(self.hold_threshold_ms)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton and self._mouse_down:
            self._mouse_down = False
            self._hold_timer.stop()
            held_ms = (time.monotonic() - self._down_ts) * 1000.0
            was_hold = self._holding or (self.voice_mode == "hold") or (
                self.voice_mode == "hybrid" and held_ms >= self.hold_threshold_ms
            )
            self._holding = False
            if was_hold:
                self.mic_hold_released.emit()
            else:
                self.mic_tapped.emit()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)


class CommandPalette(QWidget):
    """Sleek cloaked summon bar docked right beneath the top HUD banner: auto-wrap input + slash completion + ↓ reply history + ↑ input recall."""

    submitted = pyqtSignal(str)
    cancelled = pyqtSignal()
    sketch_toggled = pyqtSignal(bool)
    clear_strokes_clicked = pyqtSignal()
    mic_pressed = pyqtSignal()
    mic_hold_engaged = pyqtSignal()
    mic_hold_released = pyqtSignal()
    mic_tapped = pyqtSignal()
    reply_previewed = pyqtSignal(str, str)   # (title, detail) while browsing ↓ reply history; ("","") restores latest
    reply_copied = pyqtSignal(str)           # full reply text copied on Enter in reply history
    banner_scroll_requested = pyqtSignal(int)  # PageUp/PageDown scrolls long top HUD reply

    MIN_INPUT_HEIGHT = 36
    MAX_INPUT_HEIGHT = 152
    CHROME_HEIGHT = 46
    BASE_HEIGHT = MIN_INPUT_HEIGHT + CHROME_HEIGHT
    ITEM_HEIGHT = 30
    MAX_VISIBLE_ITEMS = 8

    def __init__(self):
        super().__init__()
        self._cloaked = False
        self.sketch_enabled = True
        self._completer_fn: Callable[[str], list[dict[str, Any]]] | None = None
        self._input_history_fn: Callable[[str], list[dict[str, Any]]] | None = None
        self._reply_history_fn: Callable[[str], list[dict[str, Any]]] | None = None
        self._suppress_complete = False
        self._list_mode: str = ""  # "" | "slash" | "replies"
        self._base_status_text: str = ""
        self._last_popup_dismiss_ts: float = 0.0
        self._hist_step_idx: int = -1
        self._hist_step_items: list[str] = []
        self._hist_draft: str = ""

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setStyleSheet("CommandPalette { background: #0F172A; border: 1px solid #38BDF8; }")
        self.setFixedSize(760, self.BASE_HEIGHT)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 6)
        layout.setSpacing(5)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.input = QPlainTextEdit(self)
        self.input.setPlaceholderText("输入回复（Shift+Enter 或 \\+Enter 换行）、/ 命令补全、↓ 回答历史、↑ 输入历史，或圈画")
        self.input.setFont(QFont("Microsoft YaHei UI", 11))
        self.input.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.input.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.input.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.input.setTabChangesFocus(False)
        self.input.document().setDocumentMargin(2)
        self.input.setFixedHeight(self.MIN_INPUT_HEIGHT)
        self.input.setStyleSheet(
            "QPlainTextEdit { background: #1E293B; color: #F8FAFC; border: 1px solid #38BDF8; padding: 4px 8px; }"
        )
        self.input.installEventFilter(self)
        self.input.textChanged.connect(self._on_text_changed)
        self.input.document().documentLayout().documentSizeChanged.connect(lambda _sz: self._sync_height())
        top_row.addWidget(self.input, 1)

        self.btn_mic = _MicButton(self)
        self.btn_mic.mic_pressed.connect(self.mic_pressed.emit)
        self.btn_mic.mic_hold_engaged.connect(self.mic_hold_engaged.emit)
        self.btn_mic.mic_hold_released.connect(self.mic_hold_released.emit)
        self.btn_mic.mic_tapped.connect(self.mic_tapped.emit)
        top_row.addWidget(self.btn_mic, 0, Qt.AlignmentFlag.AlignTop)

        self.btn_mode = QPushButton("✏ 画笔中", self)
        self.btn_mode.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.btn_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode.clicked.connect(self.toggle_sketch_mode)
        self._refresh_mode_btn()
        top_row.addWidget(self.btn_mode, 0, Qt.AlignmentFlag.AlignTop)

        self.btn_clear = QPushButton("清空笔迹", self)
        self.btn_clear.setFont(QFont("Microsoft YaHei UI", 9))
        self.btn_clear.setStyleSheet(
            "QPushButton { background: #334155; color: #E2E8F0; border: 1px solid #475569; padding: 5px 10px; }"
            "QPushButton:hover { background: #475569; }"
        )
        self.btn_clear.clicked.connect(lambda: self.clear_strokes_clicked.emit())
        top_row.addWidget(self.btn_clear, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top_row)

        self.status_label = QLabel("", self)
        self.status_label.setFont(QFont("Microsoft YaHei UI", 8))
        self.status_label.setStyleSheet("color: #94A3B8; background: transparent;")
        layout.addWidget(self.status_label)

        # Embedded cloaked dropdown (shared by / slash autocomplete & ↓ assistant reply history)
        self.comp_list = QListWidget(self)
        self.comp_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.comp_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.comp_list.setFont(QFont("Microsoft YaHei UI", 9))
        self.comp_list.setStyleSheet(
            "QListWidget { background: #111C33; color: #E2E8F0; border: 1px solid #1E3A5F; outline: none; }"
            "QListWidget::item { padding: 4px 10px; border-bottom: 1px solid #172542; }"
            "QListWidget::item:selected { background: #0E7490; color: #ECFEFF; }"
            "QListWidget::item:hover:!selected { background: #1E293B; }"
            "QListWidget QScrollBar:vertical { background: #0F172A; width: 6px; margin: 2px 1px; border: none; }"
            "QListWidget QScrollBar::handle:vertical { background: #38BDF8; min-height: 24px; border-radius: 3px; }"
            "QListWidget QScrollBar::add-line:vertical, QListWidget QScrollBar::sub-line:vertical { height: 0px; }"
            "QListWidget QScrollBar::add-page:vertical, QListWidget QScrollBar::sub-page:vertical { background: transparent; }"
        )
        self.comp_list.hide()
        self.comp_list.itemClicked.connect(self._on_completion_clicked)
        self.comp_list.currentRowChanged.connect(self._on_list_row_changed)
        layout.addWidget(self.comp_list)

    def set_completer(self, fn: Callable[[str], list[dict[str, Any]]]) -> None:
        self._completer_fn = fn

    def set_history_provider(self, fn: Callable[[str], list[dict[str, Any]]]) -> None:
        self._input_history_fn = fn

    def set_reply_history_provider(self, fn: Callable[[str], list[dict[str, Any]]]) -> None:
        self._reply_history_fn = fn

    def _get_input_text(self) -> str:
        return self.input.toPlainText()

    def _set_input_text(self, text: str) -> None:
        self.input.setPlainText(text)
        cur = self.input.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        self.input.setTextCursor(cur)

    def _calc_input_height(self) -> int:
        doc = self.input.document()
        visual_lines = 0
        blk = doc.begin()
        while blk.isValid():
            lay = blk.layout()
            lc = lay.lineCount() if lay is not None else 0
            visual_lines += max(1, lc)
            blk = blk.next()
        if visual_lines <= 0:
            visual_lines = max(1, doc.blockCount())
        try:
            doc_lines = int(math.ceil(doc.documentLayout().documentSize().height()))
            if doc_lines > visual_lines:
                visual_lines = doc_lines
        except Exception:
            pass
        line_h = max(18, self.input.fontMetrics().lineSpacing())
        desired = visual_lines * line_h + 18
        return max(self.MIN_INPUT_HEIGHT, min(self.MAX_INPUT_HEIGHT, desired))

    def _cursor_on_first_visual_line(self) -> bool:
        c = self.input.textCursor()
        before = c.position()
        moved = c.movePosition(QTextCursor.MoveOperation.Up)
        return (not moved) or (c.position() == before)

    def _cursor_on_last_visual_line(self) -> bool:
        c = self.input.textCursor()
        before = c.position()
        moved = c.movePosition(QTextCursor.MoveOperation.Down)
        return (not moved) or (c.position() == before)

    def _sync_height(self) -> None:
        input_h = self._calc_input_height()
        if self.input.height() != input_h:
            self.input.setFixedHeight(input_h)
        h = input_h + self.CHROME_HEIGHT
        if not self.comp_list.isHidden():
            h += self.comp_list.height() + 6
        if self.height() != h or self.width() != 760:
            self.setFixedSize(760, h)

    def _hide_completions(self) -> None:
        was_replies = self._list_mode == "replies"
        if not self.comp_list.isHidden() or self._list_mode:
            self._list_mode = ""
            self.comp_list.hide()
            self.comp_list.clear()
            if self._base_status_text:
                self.status_label.setText(self._base_status_text)
            self._sync_height()
            if was_replies:
                self.reply_previewed.emit("", "")

    def _on_list_row_changed(self, row: int) -> None:
        if self._list_mode != "replies" or row < 0:
            return
        it = self.comp_list.item(row)
        if it is None:
            return
        data = it.data(Qt.ItemDataRole.UserRole) or {}
        reply = str(data.get("reply") or "")
        detail = str(data.get("detail") or "")
        user_q = str(data.get("user") or "")
        ts_s = str(data.get("ts_short") or "")
        head = f"🕒 {ts_s} · {reply}" if ts_s else reply
        sub = detail if detail else (f"← 你的提问：{user_q}" if user_q else "")
        self.reply_previewed.emit(head, sub)

    def _open_reply_history(self, query: str = "") -> bool:
        if self._reply_history_fn is None:
            return False
        q = (query or "").strip()
        items = self._reply_history_fn(q) or []
        if not items:
            if self._list_mode == "replies":
                self._hide_completions()
            hint = f"💬 未找到含「{q[:20]}」的回答历史" if q else "💬 暂无对方回答历史"
            self.status_label.setText(hint + " · " + self._base_status_text)
            return False
        shown = items[:30]
        self._list_mode = "replies"
        self.comp_list.setFont(QFont("Microsoft YaHei UI", 9))
        self.comp_list.clear()
        for idx, rec in enumerate(shown, 1):
            reply_raw = str(rec.get("reply") or "")
            detail_raw = str(rec.get("detail") or "")
            user_raw = str(rec.get("user") or "")
            reply_one = reply_raw.replace("\n", " ")
            user_one = user_raw.replace("\n", " ")
            ts_short = str(rec.get("ts_short") or "")
            r_prev = (reply_one[:40] + "…") if len(reply_one) > 41 else reply_one
            q_tag = f"  ← {user_one[:16]}{'…' if len(user_one) > 16 else ''}" if user_one else ""
            t_tag = f"  [{ts_short}]" if ts_short else ""
            li = QListWidgetItem(f"#{idx:<2} {r_prev}{q_tag}{t_tag}")
            li.setData(
                Qt.ItemDataRole.UserRole,
                {"reply": reply_raw, "detail": detail_raw, "user": user_raw, "ts_short": ts_short, "mode": "replies"},
            )
            self.comp_list.addItem(li)
        self.comp_list.setCurrentRow(0)
        vis_rows = min(len(shown), self.MAX_VISIBLE_ITEMS)
        list_h = vis_rows * self.ITEM_HEIGHT + 8
        self.comp_list.setFixedHeight(list_h)
        self.comp_list.show()
        q_hint = f"搜索「{q[:18]}」命中 {len(shown)} 条回答" if q else f"对方回答历史 ({len(shown)}条)"
        self.status_label.setText(f"💬 {q_hint} · ↓下翻 ↑回顶收起 · 顶部实时预览全文 · Enter 复制回答 · Tab 复用原问")
        self._sync_height()
        self._on_list_row_changed(0)
        return True

    def _step_history_inline(self, direction: int) -> bool:
        """Pure terminal-style ↑/↓ in-place stepping through the user's own previous inputs/commands."""
        if self._input_history_fn is None:
            return False
        if direction > 0:  # Up -> older
            if self._hist_step_idx < 0:
                self._hist_draft = self._get_input_text()
                recs = self._input_history_fn(self._hist_draft.strip()) or []
                self._hist_step_items = [str(r.get("text") or "") for r in recs if str(r.get("text") or "").strip()]
                if not self._hist_step_items:
                    return False
                self._hist_step_idx = 0
            elif self._hist_step_idx + 1 < len(self._hist_step_items):
                self._hist_step_idx += 1
            else:
                return True
            val = self._hist_step_items[self._hist_step_idx]
        else:  # Down -> newer back to draft
            if self._hist_step_idx < 0:
                return False
            self._hist_step_idx -= 1
            val = self._hist_draft if self._hist_step_idx < 0 else self._hist_step_items[self._hist_step_idx]

        self._suppress_complete = True
        self._set_input_text(val)
        self._suppress_complete = False
        self._sync_height()
        return True

    def _on_text_changed(self) -> None:
        self._sync_height()
        if self._suppress_complete:
            return
        text = self._get_input_text()
        self._hist_step_idx = -1
        if text.startswith("/") and "\n" not in text and self._completer_fn is not None:
            try:
                items = self._completer_fn(text) or []
            except Exception:
                items = []
            if not items:
                self._hide_completions()
                return
            was_replies = self._list_mode == "replies"
            self._list_mode = "slash"
            if was_replies:
                self.reply_previewed.emit("", "")
            self.comp_list.setFont(QFont("Consolas", 10))
            self.comp_list.clear()
            shown = items[:24]
            pad = max(14, min(38, max(len(str(it.get("label") or it.get("insert") or "")) for it in shown) + 2))
            for it in shown:
                lbl = str(it.get("label") or it.get("insert") or "")
                desc = str(it.get("desc") or "")
                line = f"{lbl:<{pad}}  {desc}" if desc else lbl
                li = QListWidgetItem(line)
                li.setData(Qt.ItemDataRole.UserRole, {**dict(it), "mode": "slash"})
                self.comp_list.addItem(li)
            self.comp_list.setCurrentRow(0)
            vis_rows = min(len(shown), self.MAX_VISIBLE_ITEMS)
            list_h = vis_rows * self.ITEM_HEIGHT + 8
            self.comp_list.setFixedHeight(list_h)
            self.comp_list.show()
            self._sync_height()
            return

        # If reply-history dropdown is currently open, live-filter it as the user types!
        if self._list_mode == "replies":
            self._open_reply_history(text)
            return

        self._hide_completions()

    def _apply_completion_item(self, item: QListWidgetItem | None, *, allow_submit: bool) -> bool:
        if item is None:
            return False
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        mode = str(data.get("mode") or self._list_mode)
        if mode == "replies":
            if allow_submit:
                # Enter / Click -> copy full assistant reply to clipboard
                rep = str(data.get("reply") or "")
                det = str(data.get("detail") or "")
                full = f"{rep}\n{det}".strip() if det else rep
                if full:
                    self.reply_copied.emit(full)
                    self.status_label.setText(f"📋 已复制该条回答：{rep[:42]}")
                return True
            # Tab -> recall original user prompt into input box for quick follow-up/edit
            orig_q = str(data.get("user") or "").strip()
            if orig_q:
                self._hist_step_idx = -1
                self._suppress_complete = True
                self._set_input_text(orig_q)
                self._suppress_complete = False
                self._hide_completions()
                self.input.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
                return True
            return False

        ins = str(data.get("insert") or "")
        if not ins:
            return False
        should_submit = bool(allow_submit and data.get("submit"))
        self._hist_step_idx = -1
        self._suppress_complete = True
        self._set_input_text(ins)
        self._suppress_complete = False
        if should_submit:
            self.trigger_submit()
        else:
            self._on_text_changed()
            self.input.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        return True

    def _on_completion_clicked(self, item: QListWidgetItem) -> None:
        self._apply_completion_item(item, allow_submit=True)

    def dismiss_popup_if_open(self) -> bool:
        """Close reply-history popup on first Esc (with 180ms debounce vs Win32 async key poll)."""
        now = time.monotonic()
        if self._list_mode == "replies" and not self.comp_list.isHidden():
            self._hide_completions()
            self._last_popup_dismiss_ts = now
            return True
        if (now - self._last_popup_dismiss_ts) < 0.18:
            return True
        return False

    def _insert_newline(self, *, strip_trailing_backslash: bool = False) -> None:
        if self._list_mode == "slash":
            self._hide_completions()
        cur = self.input.textCursor()
        cur.beginEditBlock()
        if strip_trailing_backslash:
            cur.deletePreviousChar()
        cur.insertText("\n")
        cur.endEditBlock()
        self.input.setTextCursor(cur)
        self._sync_height()

    def eventFilter(self, obj, ev):
        if obj is self.input and ev.type() == QEvent.Type.KeyPress:
            key = ev.key()
            mods = ev.modifiers()
            if key == Qt.Key.Key_Escape:
                if self.dismiss_popup_if_open():
                    return True
                self.cancel()
                return True
            if key == Qt.Key.Key_F2:
                self.toggle_sketch_mode()
                return True
            if key == Qt.Key.Key_PageUp:
                self.banner_scroll_requested.emit(240)
                return True
            if key == Qt.Key.Key_PageDown:
                self.banner_scroll_requested.emit(-240)
                return True

            # Ctrl+R -> toggle searchable downward assistant-reply history panel
            if key == Qt.Key.Key_R and (mods & Qt.KeyboardModifier.ControlModifier):
                if self._list_mode == "replies" and not self.comp_list.isHidden():
                    self._hide_completions()
                else:
                    self._open_reply_history(self._get_input_text())
                return True

            # Shift+Enter -> always insert newline without submitting!
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and (mods & Qt.KeyboardModifier.ShiftModifier):
                self._insert_newline(strip_trailing_backslash=False)
                return True

            # \ + Enter -> strip the trailing backslash and insert newline without submitting!
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._list_mode != "replies":
                cur = self.input.textCursor()
                txt = self._get_input_text()
                pos = cur.position()
                if not cur.hasSelection() and pos > 0 and pos <= len(txt) and txt[pos - 1] == "\\":
                    self._insert_newline(strip_trailing_backslash=True)
                    return True

            # Dropdown list is currently open (slash autocomplete OR downward reply history)
            if not self.comp_list.isHidden() and self.comp_list.count() > 0:
                if key == Qt.Key.Key_Down:
                    cur_row = self.comp_list.currentRow()
                    if self._list_mode == "replies":
                        nxt = min(self.comp_list.count() - 1, cur_row + 1)
                    else:
                        nxt = (cur_row + 1) % self.comp_list.count()
                    self.comp_list.setCurrentRow(nxt)
                    return True
                if key == Qt.Key.Key_Up:
                    cur_row = self.comp_list.currentRow()
                    if self._list_mode == "replies":
                        if cur_row <= 0:
                            # Physical symmetry: ↑ from top item rolls list back up into input box!
                            self._hide_completions()
                        else:
                            self.comp_list.setCurrentRow(cur_row - 1)
                    else:
                        self.comp_list.setCurrentRow((cur_row - 1) % self.comp_list.count())
                    return True
                if key == Qt.Key.Key_Tab:
                    self._apply_completion_item(self.comp_list.currentItem(), allow_submit=False)
                    return True
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    cur_item = self.comp_list.currentItem()
                    if self._list_mode == "replies":
                        self._apply_completion_item(cur_item, allow_submit=True)
                        return True
                    data = cur_item.data(Qt.ItemDataRole.UserRole) if cur_item else None
                    raw = self._get_input_text()
                    ins = str((data or {}).get("insert") or "")
                    if data and raw.strip() != ins.strip():
                        self._apply_completion_item(cur_item, allow_submit=True)
                        return True
                    if data and not data.get("submit") and raw == ins:
                        self._on_text_changed()
                        return True
                    self.trigger_submit()
                    return True

            # Dropdown list is closed:
            # Multi-line-safe ↑/↓: move text cursor normally across inner lines;
            # trigger history ONLY when at the first visual line (↑) or last visual line (↓)!
            if key == Qt.Key.Key_Down:
                if not self._cursor_on_last_visual_line():
                    return False
                if self._hist_step_idx >= 0:
                    self._step_history_inline(-1)
                else:
                    self._open_reply_history(self._get_input_text())
                return True
            if key == Qt.Key.Key_Up:
                if not self._cursor_on_first_visual_line():
                    return False
                self._step_history_inline(+1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.trigger_submit()
                return True
        return super().eventFilter(obj, ev)

    def _refresh_mode_btn(self):
        if self.sketch_enabled:
            self.btn_mode.setText("✏ 画笔中 (Alt透传)")
            self.btn_mode.setStyleSheet(
                "QPushButton { background: #0E7490; color: #ECFEFF; border: 1px solid #00EBFF; padding: 5px 10px; }"
            )
        else:
            self.btn_mode.setText("🖱 透传操作中")
            self.btn_mode.setStyleSheet(
                "QPushButton { background: #1E293B; color: #FDE68A; border: 1px solid #F59E0B; padding: 5px 10px; }"
            )

    def toggle_sketch_mode(self):
        self.sketch_enabled = not self.sketch_enabled
        self._refresh_mode_btn()
        self.sketch_toggled.emit(self.sketch_enabled)

    def set_hotkey_labels(
        self,
        summon_label: str,
        voice_label: str = "右 Ctrl + Space",
        voice_mode: str = "hybrid",
        hold_threshold_ms: int = 320,
    ) -> None:
        self.input.setPlaceholderText(
            f"输入回复（Shift+Enter 换行）、语音（{voice_label}）、/ 命令补全、↓ 回答历史、↑ 输入历史，或圈画"
        )
        self.btn_mic.configure_tooltip(voice_label, voice_mode=voice_mode, hold_threshold_ms=hold_threshold_ms)

    def set_voice_state(self, state: str, detail: str = "") -> None:
        self.btn_mic.set_voice_state(state, detail)
        if not self.isVisible():
            return
        if state == "listening_hold":
            self.status_label.setText("🔴 录音中（按住说话，松开结束）...")
        elif state == "listening_toggle":
            self.status_label.setText("🔴 录音中（说完停顿自动停，或再点麦克风结束）...")
        elif state == "listening_wake":
            self.status_label.setText(f"🔴 已唤醒「{detail}」· 正在聆听...")
        elif state == "listening_followup":
            self.status_label.setText("🔴 连续对话聆听中...")
        elif state == "debouncing":
            self.status_label.setText("🎤 停顿确认中...")
        elif state == "transcribing":
            self.status_label.setText("⏳ 正在识别语音...")
        elif state == "idle":
            if detail == "empty":
                self.status_label.setText("⚠ 未检测到清晰人声 · 可输入 /audio 切换麦克风")
            elif detail == "cancelled":
                self.status_label.setText(self._base_status_text)
            elif not self.status_label.text().startswith("🎤 已附带原声"):
                self.status_label.setText(self._base_status_text)

    def append_voice_text(self, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        cur = self._get_input_text().strip()
        merged = f"{cur} {clean}".strip() if cur else clean
        self._set_input_text(merged)
        self.ensure_focus()

    def update_base_status(self, status_text: str) -> None:
        """Quietly refresh status bar text (e.g. unread mail badge) without disturbing input or open popups."""
        self._base_status_text = status_text
        if self.isVisible() and not self._list_mode:
            self.status_label.setText(status_text)

    def refresh_completions(self) -> None:
        """Re-run slash completion in place when async cache data arrives."""
        if self.isVisible() and self._get_input_text().startswith("/"):
            self._on_text_changed()

    def ensure_focus(self):
        if not self.isVisible():
            return
        force_foreground(self)
        self.input.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        cur = self.input.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        self.input.setTextCursor(cur)

    def summon(self, status_text: str, *, anchor_y: int = 14):
        self.sketch_enabled = True
        self._refresh_mode_btn()
        self._base_status_text = status_text
        self._hist_step_idx = -1
        self._hist_step_items = []
        self._hist_draft = ""
        self._hide_completions()
        self.status_label.setText(status_text)
        self._sync_height()
        geo = QApplication.primaryScreen().geometry()
        self.move(geo.x() + (geo.width() - self.width()) // 2, geo.y() + max(10, int(anchor_y)))
        self.show()
        if not self._cloaked:
            QApplication.processEvents()
            cloak_window(self, "CommandPalette")
            self._cloaked = True
        self.ensure_focus()
        self.input.selectAll()
        # Reinforce after first-show Win32/Qt window activation settles
        QTimer.singleShot(40, self.ensure_focus)

    def trigger_submit(self):
        text = self._get_input_text().strip()
        self._suppress_complete = True
        self.input.clear()
        self._suppress_complete = False
        self._hide_completions()
        self._sync_height()
        self.hide()
        self.submitted.emit(text)

    def cancel(self):
        self._suppress_complete = True
        self.input.clear()
        self._suppress_complete = False
        self._hide_completions()
        self._sync_height()
        self.hide()
        self.cancelled.emit()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            self.cancel()
        elif ev.key() == Qt.Key.Key_F2:
            self.toggle_sketch_mode()
        else:
            super().keyPressEvent(ev)


class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, hotkey_id: int, callback):
        super().__init__()
        self.hotkey_id = hotkey_id
        self.callback = callback

    def nativeEventFilter(self, eventType, message):
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            msg = wt.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and msg.wParam == self.hotkey_id:
                self.callback()
                return True, 0
        return False, 0
