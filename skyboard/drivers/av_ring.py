# -*- coding: utf-8 -*-
"""30s BitBlt video ring + 16x9 temporal variance video-mask + pure-ctypes WASAPI Loopback + human-action-gated watcher."""

from __future__ import annotations

import base64
import collections
import ctypes
import threading
import time
from typing import Callable

import cv2
import numpy as np

from skyboard.drivers.screen import grab_screen_bgr

if hasattr(ctypes, "windll"):
    import win32gui


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s: str) -> "_GUID":
        p = s.strip("{}").split("-")
        d4 = bytes.fromhex(p[3] + p[4])
        return cls(int(p[0], 16), int(p[1], 16), int(p[2], 16), (ctypes.c_ubyte * 8)(*d4))


class _WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


def _vt(ptr: int, idx: int, restype, argtypes, *args):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0]
    fn = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[idx]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn)(ptr, *args)


class AVRingWatcher:
    def __init__(self):
        self.stop_evt = threading.Event()
        self.video_ring: collections.deque[tuple[float, bytes]] = collections.deque(maxlen=60)
        self.gray_ring: collections.deque[np.ndarray] = collections.deque(maxlen=10)
        self.video_mask_cells = np.zeros((9, 16), dtype=np.float32)

        self.audio_rms_recent = 0.0
        self.audio_active_ts = 0.0
        self.audio_ok = False

        self.watch_armed = False
        self.watch_baseline_gray: np.ndarray | None = None
        self.watch_baseline_hwnd = 0
        self.watch_baseline_title = ""
        self.human_acted_ts = 0.0
        self.change_detected_ts = 0.0
        self.last_diff_gray: np.ndarray | None = None
        self.on_auto_advance: Callable[[], None] | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if not hasattr(ctypes, "windll"):
            return
        threading.Thread(target=self._video_loop, name="skyboard-vring", daemon=True).start()
        threading.Thread(target=self._audio_loop, name="skyboard-aring", daemon=True).start()

    def stop(self) -> None:
        self.stop_evt.set()

    def notify_human_action(self) -> None:
        with self._lock:
            self.human_acted_ts = time.monotonic()

    def arm_watch(self, hwnd: int, title: str) -> None:
        with self._lock:
            self.watch_armed = True
            self.watch_baseline_hwnd = hwnd
            self.watch_baseline_title = title
            self.watch_baseline_gray = self.gray_ring[-1].copy() if self.gray_ring else None
            self.human_acted_ts = 0.0
            self.change_detected_ts = 0.0
            self.last_diff_gray = None

    def disarm_watch(self) -> None:
        with self._lock:
            self.watch_armed = False
            self.change_detected_ts = 0.0

    def snapshot_summary(self) -> str:
        with self._lock:
            vcells = int(np.sum(self.video_mask_cells >= 2.2))
            aud = "playing" if (time.monotonic() - self.audio_active_ts < 2.5) else "silent"
            return f"vring={len(self.video_ring)}frames, dynamic_video_cells={vcells}/144, sys_audio={aud}(rms={self.audio_rms_recent:.3f})"

    def get_recent_keyframes(self, seconds: int = 8) -> list[dict[str, str]]:
        now = time.monotonic()
        with self._lock:
            items = [(ts, jb) for ts, jb in self.video_ring if now - ts <= max(2, seconds)]
        if not items:
            return []
        idxs = sorted({0, len(items) // 2, len(items) - 1})
        out: list[dict[str, str]] = []
        for idx in idxs:
            ts, jb = items[idx]
            out.append({"label": f"av_ring t-{now - ts:.1f}s", "b64": base64.b64encode(jb).decode("ascii")})
        return out

    def _video_loop(self) -> None:
        while not self.stop_evt.is_set():
            t0 = time.monotonic()
            try:
                bgr = grab_screen_bgr()
                small = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)
                _, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
                gray = cv2.cvtColor(cv2.resize(small, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

                fire_advance = False
                with self._lock:
                    if self.gray_ring:
                        prev = self.gray_ring[-1]
                        diff_cell = cv2.absdiff(gray, prev).reshape(9, 20, 16, 20).mean(axis=(1, 3))
                        self.video_mask_cells = self.video_mask_cells * 0.72 + (diff_cell > 6.0).astype(np.float32)

                    self.video_ring.append((t0, enc.tobytes()))
                    self.gray_ring.append(gray)

                    if self.watch_armed and self.watch_baseline_gray is not None:
                        cur_hwnd = win32gui.GetForegroundWindow()
                        cur_title = win32gui.GetWindowText(cur_hwnd) if cur_hwnd else ""
                        win_changed = (cur_hwnd != self.watch_baseline_hwnd) or (cur_title != self.watch_baseline_title)
                        human_recent = (t0 - self.human_acted_ts) < 6.0

                        if human_recent or win_changed:
                            static_mask = self.video_mask_cells < 2.2
                            cell_diff = cv2.absdiff(gray, self.watch_baseline_gray).reshape(9, 20, 16, 20).mean(axis=(1, 3))
                            static_ratio = float(np.sum((cell_diff > 7.5) & static_mask)) / max(1.0, float(np.sum(static_mask)))
                            if static_ratio >= 0.025 or win_changed:
                                if self.change_detected_ts == 0.0:
                                    self.change_detected_ts = t0
                                    self.last_diff_gray = gray
                                else:
                                    settle_diff = float(np.mean(cv2.absdiff(gray, self.last_diff_gray))) if self.last_diff_gray is not None else 0.0
                                    self.last_diff_gray = gray
                                    if settle_diff < 2.5 and (t0 - self.change_detected_ts) >= 0.65:
                                        self.watch_armed = False
                                        self.change_detected_ts = 0.0
                                        fire_advance = True
                            else:
                                self.change_detected_ts = 0.0

                if fire_advance and self.on_auto_advance:
                    self.on_auto_advance()
            except Exception:
                pass
            time.sleep(max(0.05, 0.50 - (time.monotonic() - t0)))

    def _audio_loop(self) -> None:
        try:
            ole32 = ctypes.windll.ole32
            ole32.CoInitializeEx(None, 0)
            clsid_enum = _GUID.from_str("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
            iid_enum = _GUID.from_str("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
            iid_ac = _GUID.from_str("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
            iid_cap = _GUID.from_str("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
            p_enum = ctypes.c_void_p()
            if ole32.CoCreateInstance(ctypes.byref(clsid_enum), None, 23, ctypes.byref(iid_enum), ctypes.byref(p_enum)) != 0:
                return
            p_dev = ctypes.c_void_p()
            if _vt(p_enum.value, 4, ctypes.c_long, [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)], 0, 1, ctypes.byref(p_dev)) != 0:
                return
            p_ac = ctypes.c_void_p()
            if _vt(p_dev.value, 3, ctypes.c_long, [ctypes.POINTER(_GUID), ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(iid_ac), 23, None, ctypes.byref(p_ac)) != 0:
                return
            p_fmt = ctypes.c_void_p()
            if _vt(p_ac.value, 8, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(p_fmt)) != 0:
                return
            wfx = ctypes.cast(p_fmt, ctypes.POINTER(_WAVEFORMATEX)).contents
            ch, bits = int(wfx.nChannels), int(wfx.wBitsPerSample)
            if _vt(p_ac.value, 3, ctypes.c_long, [ctypes.c_uint, ctypes.c_uint, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p], 0, 0x00020000, 10_000_000, 0, p_fmt, None) != 0:
                return
            p_cap = ctypes.c_void_p()
            if _vt(p_ac.value, 14, ctypes.c_long, [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(iid_cap), ctypes.byref(p_cap)) != 0:
                return
            _vt(p_ac.value, 10, ctypes.c_long, [])
            self.audio_ok = True
            while not self.stop_evt.is_set():
                pkt = ctypes.c_uint32(0)
                _vt(p_cap.value, 5, ctypes.c_long, [ctypes.POINTER(ctypes.c_uint32)], ctypes.byref(pkt))
                while pkt.value > 0:
                    p_data = ctypes.c_void_p()
                    nframes = ctypes.c_uint32(0)
                    flags = ctypes.c_uint32(0)
                    if _vt(p_cap.value, 3, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p], ctypes.byref(p_data), ctypes.byref(nframes), ctypes.byref(flags), None, None) != 0:
                        break
                    if nframes.value > 0 and p_data.value and not (flags.value & 0x2) and bits == 32:
                        arr = np.frombuffer(ctypes.string_at(p_data.value, nframes.value * ch * 4), dtype=np.float32)
                        rms = float(np.sqrt(np.mean(arr * arr)))
                        with self._lock:
                            self.audio_rms_recent = rms
                            if rms > 0.004:
                                self.audio_active_ts = time.monotonic()
                    _vt(p_cap.value, 4, ctypes.c_long, [ctypes.c_uint32], nframes.value)
                    _vt(p_cap.value, 5, ctypes.c_long, [ctypes.POINTER(ctypes.c_uint32)], ctypes.byref(pkt))
                time.sleep(0.08)
        except Exception:
            pass
