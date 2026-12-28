# -*- coding: utf-8 -*-
"""
Dual-Stream Desktop Perception Engine (Collector + DeltaBuffer + Gate + AV Ring).

Synthesizes proven mechanisms from Yuzu (`phone.py` _SurpriseDetector), Freefall
(`FrameGate` [low, high] excursion tracking), Open-Skydive (`ScreenEventBuffer`),
DeskDive (remote call budget guard), and dsh-video-storyboard (single-image process
storyboard packing):

1. Collector Stream (always-on, zero LLM calls, never blocked by Reactor):
   - Continuously samples desktop frames (~2.5 Hz), tracks dense 160x90 [low, high]
     excursions (catches typing/small labels) AND 9x16 per-cell EMA surprise baseline
     + history/ambient banks (immune to videos, GIFs, blinking cursors).
   - Tracks foreground window/title switches, human input timestamps, and WASAPI
     system audio RMS.
   - Appends non-noise changes into `DeltaBuffer` (with automatic TTL expiry -> DROP).
2. Gate (three-state arbiter evaluated on every tick: DROP / HOLD / FIRE):
   - DROP: self-action mute window, ambient/video noise, expired deltas.
   - HOLD: consecutive human operations or animations still settling.
   - FIRE: atomically `drain()`s `DeltaBuffer` into one `DeltaBundle` containing a
     single compact 2x2 timestamped process storyboard + structured timeline, and
     hands it to the async Reactor stream (while Collector keeps running!).
"""

from __future__ import annotations

import base64
import collections
import ctypes
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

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


class SurpriseDetector:
    """
    Hybrid Yuzu `_SurpriseDetector` + Freefall `[low, high]` excursion detector:
    - Per-cell EMA baseline (`ema_diff + 2 * ema_dev`) auto-absorbs video players & GIFs.
    - History (12) + ambient (24) feature banks suppress A<->B loops & user-muted noise.
    - Dense `[low, high]` pixel range catches gradual fades and small typing edits.
    - Global scene cuts (>=50% cells shifted far from history/ambient) reset ambient & fire fast.
    """

    ROWS = 9
    COLS = 16
    HISTORY_MAX = 12
    AMBIENT_MAX = 24

    def __init__(self, threshold: float = 5.0):
        self.threshold = max(1.0, min(float(threshold), 35.0))
        self._prev: np.ndarray | None = None
        self._low: np.ndarray | None = None
        self._high: np.ndarray | None = None
        self._ema_diff = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        self._ema_dev = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        self._history: list[np.ndarray] = []
        self._ambient: list[np.ndarray] = []
        self._mutes: list[tuple[float, float, float, float]] = []
        self._last_feat: np.ndarray | None = None

    def set_threshold(self, threshold: float) -> None:
        self.threshold = max(1.0, min(float(threshold), 35.0))

    def _feature(self, gray: np.ndarray) -> np.ndarray:
        # 18x32 coarse feature grid from 90x160 gray
        return gray.reshape(self.ROWS * 2, 5, self.COLS * 2, 5).mean(axis=(1, 3))

    def _masks(self) -> tuple[np.ndarray, np.ndarray]:
        cell = np.ones((self.ROWS, self.COLS), dtype=bool)
        for rx1, ry1, rx2, ry2 in self._mutes:
            r1 = max(0, min(self.ROWS, int(math.floor(ry1 * self.ROWS))))
            r2 = max(0, min(self.ROWS, int(math.ceil(ry2 * self.ROWS))))
            c1 = max(0, min(self.COLS, int(math.floor(rx1 * self.COLS))))
            c2 = max(0, min(self.COLS, int(math.ceil(rx2 * self.COLS))))
            cell[r1:r2, c1:c2] = False
        feat = np.repeat(np.repeat(cell, 2, axis=0), 2, axis=1)
        return cell, feat

    @staticmethod
    def _match_bank(feat: np.ndarray, bank: list[np.ndarray], mask: np.ndarray | None, local_tol: float, mean_tol: float) -> int:
        for idx, ref in enumerate(bank):
            if ref.shape != feat.shape:
                continue
            diff = np.abs(feat - ref)
            vals = diff[mask] if mask is not None else diff.ravel()
            if vals.size == 0:
                return idx
            if float(vals.max()) <= local_tol and float(vals.mean()) <= mean_tol:
                return idx
        return -1

    def mark_ambient(self) -> int:
        if self._last_feat is not None:
            if self._match_bank(self._last_feat, self._ambient, None, 6.0, 2.0) < 0:
                self._ambient.append(self._last_feat.copy())
                if len(self._ambient) > self.AMBIENT_MAX:
                    self._ambient.pop(0)
        return len(self._ambient)

    def mute_region_norm(self, box_1000: list[int]) -> int:
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(v) / 1000.0)) for v in box_1000[:4]]
        b = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if b[2] > b[0] and b[3] > b[1]:
            self._mutes.append(b)
        return len(self._mutes)

    def clear_mutes(self) -> None:
        self._mutes.clear()

    def _remember(self, feat: np.ndarray) -> None:
        self._history.append(feat.copy())
        if len(self._history) > self.HISTORY_MAX:
            self._history.pop(0)

    def observe(self, gray_90x160: np.ndarray) -> dict[str, Any]:
        g = gray_90x160.astype(np.float32)
        feat = self._feature(g)
        self._last_feat = feat

        if self._prev is None or self._low is None or self._high is None:
            self._prev = g
            self._low = g.copy()
            self._high = g.copy()
            self._history = [feat.copy()]
            return {"surprising": False, "moved": False, "scene_cut": False, "score": 0.0, "bbox": None, "dynamic_cells": 0}

        # Freefall-style [low, high] excursion catches slow fades & small typing edits
        exc = np.maximum(g - self._low, self._high - g)
        frame_diff = np.abs(g - self._prev)
        combined = np.maximum(frame_diff, exc * 0.85)
        self._low = np.minimum(self._low, g)
        self._high = np.maximum(self._high, g)

        blocks = combined.reshape(self.ROWS, 10, self.COLS, 10)
        cell_pct = (blocks > 18.0).mean(axis=(1, 3)) * 100.0
        cell_mean = blocks.mean(axis=(1, 3))

        # Global scene cut check
        changed_ratio = float(((cell_pct >= 22.0) | (cell_mean >= 18.0)).mean())
        min_hist = min((float(np.abs(feat - h).mean()) for h in self._history), default=255.0)
        min_amb = min((float(np.abs(feat - a).mean()) for a in self._ambient), default=255.0)
        if changed_ratio >= 0.48 and min_hist >= 16.0 and min_amb >= 16.0:
            self._ambient.clear()
            self._ema_diff.fill(0.0)
            self._ema_dev.fill(0.0)
            self._low = g.copy()
            self._high = g.copy()
            self._remember(feat)
            self._prev = g
            return {
                "surprising": True,
                "moved": True,
                "scene_cut": True,
                "score": round(changed_ratio * 100.0, 1),
                "bbox": [0, 0, 1000, 1000],
                "dynamic_cells": 0,
            }

        cell_mask, feat_mask = self._masks()
        local_tol = max(10.0, min(26.0, 10.0 + self.threshold * 0.8))
        mean_tol = max(2.5, min(11.0, 2.5 + self.threshold * 0.3))
        hist_idx = self._match_bank(feat, self._history, feat_mask, local_tol, mean_tol)
        if hist_idx >= 0:
            self._history.append(self._history.pop(hist_idx))
        amb_idx = self._match_bank(feat, self._ambient, feat_mask, local_tol * 1.25, mean_tol * 1.25)
        known = (hist_idx >= 0) or (amb_idx >= 0)

        baseline = self._ema_diff + 2.0 * self._ema_dev
        excess = np.maximum(0.0, cell_pct - baseline)
        cell_floor = max(10.0, min(55.0, self.threshold * 3.5))

        if cell_mask.any():
            max_excess = float(excess[cell_mask].max())
            max_cell = float(cell_pct[cell_mask].max())
            mean_pct = float(cell_pct[cell_mask].mean())
            mean_excess = float(excess[cell_mask].mean())
        else:
            max_excess = max_cell = mean_pct = mean_excess = 0.0

        # Compute changed bbox (0..1000) from active surprising cells
        bbox = None
        hot = (excess >= max(8.0, cell_floor * 0.65)) & cell_mask
        if hot.any():
            ys, xs = np.where(hot)
            bbox = [
                int(xs.min() * 1000 / self.COLS),
                int(ys.min() * 1000 / self.ROWS),
                int((xs.max() + 1) * 1000 / self.COLS),
                int((ys.max() + 1) * 1000 / self.ROWS),
            ]

        raw_surprise = (
            (max_excess >= cell_floor and max_cell >= cell_floor)
            or (mean_pct >= self.threshold and mean_excess >= self.threshold * 0.55)
        )
        surprising = (not known) and raw_surprise
        moved = (not known) and (
            raw_surprise or mean_pct >= max(1.0, self.threshold * 0.35) or max_cell >= max(7.0, cell_floor * 0.45)
        )

        # Reset [low, high] on cells that crossed threshold so they don't stay latched forever
        if surprising or moved:
            self._low = g.copy()
            self._high = g.copy()

        alpha = 0.10 if surprising else 0.20
        delta = np.abs(cell_pct - self._ema_diff)
        self._ema_diff = (1.0 - alpha) * self._ema_diff + alpha * cell_pct
        self._ema_dev = (1.0 - alpha) * self._ema_dev + alpha * delta
        if not known and (surprising or moved):
            self._remember(feat)
        self._prev = g

        dyn_cells = int(np.sum((self._ema_diff + self._ema_dev) >= 10.0))
        return {
            "surprising": surprising,
            "moved": moved,
            "scene_cut": False,
            "score": round(max(max_excess, mean_pct), 1),
            "bbox": bbox,
            "dynamic_cells": dyn_cells,
        }


@dataclass
class DeltaEvent:
    ts: float
    kind: str  # scene_cut | win_change | ui_change | motion | human_op
    summary: str
    score: float = 0.0
    bbox: list[int] | None = None
    window_title: str = ""
    thumb_bgr: np.ndarray | None = None  # small 480x270 BGR for storyboard packing


@dataclass
class DeltaBundle:
    trigger_reason: str  # auto_advance | wait_matched | proactive_probe | manual_context
    events: list[DeltaEvent] = field(default_factory=list)
    timeline_text: str = ""
    storyboard_b64: str = ""
    window_title: str = ""
    hwnd: int = 0


def pack_storyboard_2x2(events: list[DeltaEvent], now_ts: float) -> str:
    """Pack up to 4 chronological keyframes into ONE compact 960x540 2x2 JPEG (~350 tokens)."""
    with_img = [e for e in events if e.thumb_bgr is not None]
    if len(with_img) < 2:
        return ""
    if len(with_img) <= 4:
        picked = with_img
    else:
        idxs = [round(i * (len(with_img) - 1) / 3) for i in range(4)]
        seen: set[int] = set()
        picked = []
        for idx in idxs:
            if idx not in seen:
                seen.add(idx)
                picked.append(with_img[idx])

    cw, ch = 480, 270
    cols = 2
    rows = 1 if len(picked) <= 2 else 2
    canvas = np.zeros((rows * ch, cols * cw, 3), dtype=np.uint8)
    for i, ev in enumerate(picked):
        r, c = divmod(i, cols)
        tile = cv2.resize(ev.thumb_bgr, (cw, ch), interpolation=cv2.INTER_AREA)
        dt = max(0.0, now_ts - ev.ts)
        tag = f"#{i + 1} t-{dt:.1f}s [{ev.kind}]"
        cv2.rectangle(tile, (4, 4), (250, 26), (12, 18, 30), -1)
        cv2.putText(tile, tag, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 235, 255), 1, cv2.LINE_AA)
        canvas[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = tile

    ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""


class AVRingWatcher:
    """
    Collector + DeltaBuffer + Three-State Gate (DROP / HOLD / FIRE) + 30s AV Ring.
    Runs continuously without ever blocking on the Reactor LLM loop.
    """

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.stop_evt = threading.Event()
        self.video_ring: collections.deque[tuple[float, bytes]] = collections.deque(maxlen=60)
        self.delta_buffer: collections.deque[DeltaEvent] = collections.deque(maxlen=24)

        self.detector = SurpriseDetector(threshold=5.0)
        self.buffer_ttl_sec = 18.0
        self.settle_sec = 0.65
        self.self_action_mute_sec = 1.2
        self.auto_watch_enabled = True
        self.proactive_probe_enabled = False
        self.proactive_max_calls_per_hour = 30
        self._proactive_call_ts: collections.deque[float] = collections.deque(maxlen=400)

        self.audio_rms_recent = 0.0
        self.audio_active_ts = 0.0
        self.audio_ok = False
        self.dynamic_cells = 0

        # Collector / Gate state
        self._last_hwnd = 0
        self._last_title = ""
        self._last_change_ts = 0.0
        self._last_delta_ts = 0.0
        self._human_acted_ts = 0.0
        self._self_mute_until = 0.0
        self._reactor_busy = False
        self._summon_open = False

        # Guiding watch & sentinel wait state
        self.watch_armed = False
        self.wait_spec: dict[str, Any] | None = None

        # Telemetry
        self.dropped_count = 0
        self.fired_count = 0

        # Callback: receives `DeltaBundle` on FIRE
        self.on_gate_fire: Callable[[DeltaBundle], None] | None = None
        # Legacy alias kept for compatibility
        self.on_auto_advance: Callable[[], None] | None = None
        self._lock = threading.Lock()
        if cfg:
            self.apply_config(cfg)

    def apply_config(self, cfg: dict[str, Any]) -> None:
        p = cfg.get("perception") or {}
        g = cfg.get("general") or {}
        with self._lock:
            self.auto_watch_enabled = bool(p.get("auto_watch", g.get("auto_watch", True)))
            self.proactive_probe_enabled = bool(p.get("proactive_probe", False))
            self.proactive_max_calls_per_hour = max(1, int(p.get("proactive_max_calls_per_hour", 30)))
            self.buffer_ttl_sec = max(5.0, float(p.get("buffer_ttl_sec", 18.0)))
            self.settle_sec = max(0.25, float(p.get("settle_ms", 650)) / 1000.0)
            self.self_action_mute_sec = max(0.2, float(p.get("self_action_mute_ms", 1200)) / 1000.0)
            self.detector.set_threshold(float(p.get("surprise_threshold", 5.0)))

    def start(self) -> None:
        if not hasattr(ctypes, "windll"):
            return
        threading.Thread(target=self._collector_loop, name="skyboard-collector", daemon=True).start()
        threading.Thread(target=self._audio_loop, name="skyboard-aring", daemon=True).start()

    def stop(self) -> None:
        self.stop_evt.set()

    def notify_human_action(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._human_acted_ts = now

    def mark_self_action(self, duration_sec: float | None = None) -> None:
        """Suppress self-triggered screen diffs right after Skyboard executes cua_* / open_path."""
        dur = self.self_action_mute_sec if duration_sec is None else max(0.2, float(duration_sec))
        with self._lock:
            self._self_mute_until = max(self._self_mute_until, time.monotonic() + dur)

    def set_reactor_busy(self, busy: bool) -> None:
        with self._lock:
            self._reactor_busy = busy

    def set_summon_open(self, open_: bool) -> None:
        with self._lock:
            self._summon_open = open_

    def arm_watch(self, hwnd: int, title: str) -> None:
        with self._lock:
            self.watch_armed = True
            self._last_hwnd = hwnd
            self._last_title = title
            self._human_acted_ts = 0.0
            self.delta_buffer.clear()

    def disarm_watch(self) -> None:
        with self._lock:
            self.watch_armed = False

    def set_wait_sentinel(self, *, mode: str = "change", window_contains: str = "", timeout_sec: float = 30.0) -> dict[str, Any]:
        now = time.monotonic()
        spec = {
            "mode": mode if mode in ("change", "settle", "window") else "change",
            "window_contains": window_contains.strip(),
            "started": now,
            "deadline": now + max(3.0, min(float(timeout_sec), 180.0)),
        }
        with self._lock:
            self.wait_spec = spec
            self.delta_buffer.clear()
        return {"ok": True, "wait": {"mode": spec["mode"], "window_contains": spec["window_contains"], "timeout_sec": timeout_sec}}

    def cancel_wait_sentinel(self) -> bool:
        with self._lock:
            had = self.wait_spec is not None
            self.wait_spec = None
            return had

    def mark_ambient(self) -> dict[str, Any]:
        with self._lock:
            n = self.detector.mark_ambient()
            self.delta_buffer.clear()
            return {"ok": True, "ambient_samples": n}

    def mute_region(self, box_1000: list[int] | None) -> dict[str, Any]:
        with self._lock:
            if not box_1000:
                self.detector.clear_mutes()
                return {"ok": True, "muted_regions": 0}
            n = self.detector.mute_region_norm(box_1000)
            return {"ok": True, "muted_regions": n}

    def drain_recent_bundle(self, trigger_reason: str = "manual_context", max_age_sec: float = 12.0) -> DeltaBundle | None:
        now = time.monotonic()
        with self._lock:
            evs = [e for e in self.delta_buffer if (now - e.ts) <= max_age_sec]
            self.delta_buffer.clear()
            hwnd = self._last_hwnd
            title = self._last_title
        if not evs:
            return None
        return self._build_bundle(trigger_reason, evs, now, hwnd, title)

    def _build_bundle(self, reason: str, evs: list[DeltaEvent], now: float, hwnd: int, title: str) -> DeltaBundle:
        lines: list[str] = []
        for e in evs[-8:]:
            dt = max(0.0, now - e.ts)
            b_s = f" area={e.bbox}" if e.bbox else ""
            lines.append(f"- t-{dt:.1f}s [{e.kind}] {e.summary}{b_s}")
        sb = pack_storyboard_2x2(evs, now)
        return DeltaBundle(
            trigger_reason=reason,
            events=evs,
            timeline_text="\n".join(lines),
            storyboard_b64=sb,
            window_title=title,
            hwnd=hwnd,
        )

    def snapshot_summary(self) -> str:
        with self._lock:
            aud = "playing" if (time.monotonic() - self.audio_active_ts < 2.5) else "silent"
            w_s = f", wait={self.wait_spec['mode']}" if self.wait_spec else ""
            return (
                f"buf={len(self.delta_buffer)}ev, dyn_cells={self.dynamic_cells}/144, "
                f"fired={self.fired_count}/drop={self.dropped_count}, audio={aud}({self.audio_rms_recent:.3f}){w_s}"
            )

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

    def _can_spend_proactive_budget(self, now: float) -> bool:
        while self._proactive_call_ts and (now - self._proactive_call_ts[0]) > 3600.0:
            self._proactive_call_ts.popleft()
        if len(self._proactive_call_ts) >= self.proactive_max_calls_per_hour:
            return False
        # At least 6s cooldown between consecutive L1 probes
        if self._proactive_call_ts and (now - self._proactive_call_ts[-1]) < 6.0:
            return False
        self._proactive_call_ts.append(now)
        return True

    def _collector_loop(self) -> None:
        while not self.stop_evt.is_set():
            t0 = time.monotonic()
            try:
                bgr = grab_screen_bgr()
                thumb = cv2.resize(bgr, (480, 270), interpolation=cv2.INTER_AREA)
                gray90 = cv2.cvtColor(cv2.resize(thumb, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

                # Store compact JPEG into 30s AV ring every ~0.5s
                _, enc = cv2.imencode(".jpg", cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA), [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                cur_hwnd = win32gui.GetForegroundWindow()
                cur_title = win32gui.GetWindowText(cur_hwnd) if cur_hwnd else ""

                fire_bundle: DeltaBundle | None = None
                with self._lock:
                    self.video_ring.append((t0, enc.tobytes()))
                    obs = self.detector.observe(gray90)
                    self.dynamic_cells = int(obs.get("dynamic_cells") or 0)

                    # Expire old un-fired deltas cleanly (DROP)
                    while self.delta_buffer and (t0 - self.delta_buffer[0].ts) > self.buffer_ttl_sec:
                        self.delta_buffer.popleft()
                        self.dropped_count += 1

                    win_changed = (cur_hwnd != self._last_hwnd) or (cur_title != self._last_title)
                    in_self_mute = t0 < self._self_mute_until
                    self._last_hwnd = cur_hwnd
                    self._last_title = cur_title

                    # 1. Collector ingestion (runs EVEN while Reactor is busy!)
                    if in_self_mute:
                        if obs["surprising"] or win_changed:
                            self.dropped_count += 1
                    elif not self._summon_open:
                        if obs["scene_cut"]:
                            self.delta_buffer.append(
                                DeltaEvent(t0, "scene_cut", f"大切屏 -> {cur_title[:40]}", obs["score"], obs["bbox"], cur_title, thumb)
                            )
                            self._last_change_ts = t0
                        elif win_changed and cur_title:
                            self.delta_buffer.append(
                                DeltaEvent(t0, "win_change", f"切换窗口 -> {cur_title[:45]}", obs["score"], obs["bbox"], cur_title, thumb)
                            )
                            self._last_change_ts = t0
                        elif obs["surprising"]:
                            self.delta_buffer.append(
                                DeltaEvent(t0, "ui_change", f"画面惊奇变化 score={obs['score']}", obs["score"], obs["bbox"], cur_title, thumb)
                            )
                            self._last_change_ts = t0
                        elif obs["moved"]:
                            self._last_change_ts = t0

                    # 2. Gate arbiter (DROP / HOLD / FIRE) — never fires while Reactor or Summon is active
                    if not self._reactor_busy and not self._summon_open:
                        settled = (self._last_change_ts > 0.0) and ((t0 - self._last_change_ts) >= self.settle_sec)
                        has_buf = len(self.delta_buffer) > 0

                        # Priority A: explicit wait_screen sentinel
                        if self.wait_spec is not None:
                            ws = self.wait_spec
                            if t0 >= ws["deadline"]:
                                evs = list(self.delta_buffer)
                                self.delta_buffer.clear()
                                self.wait_spec = None
                                self.fired_count += 1
                                fire_bundle = self._build_bundle("wait_timeout", evs, t0, cur_hwnd, cur_title)
                            elif ws["mode"] == "window" and ws["window_contains"].lower() in cur_title.lower():
                                evs = list(self.delta_buffer)
                                self.delta_buffer.clear()
                                self.wait_spec = None
                                self.fired_count += 1
                                fire_bundle = self._build_bundle("wait_matched", evs, t0, cur_hwnd, cur_title)
                            elif ws["mode"] == "change" and has_buf and settled:
                                evs = list(self.delta_buffer)
                                self.delta_buffer.clear()
                                self.wait_spec = None
                                self.fired_count += 1
                                fire_bundle = self._build_bundle("wait_matched", evs, t0, cur_hwnd, cur_title)
                            elif ws["mode"] == "settle" and (t0 - max(ws["started"], self._last_change_ts)) >= max(1.5, self.settle_sec):
                                evs = list(self.delta_buffer)
                                self.delta_buffer.clear()
                                self.wait_spec = None
                                self.fired_count += 1
                                fire_bundle = self._build_bundle("wait_matched", evs, t0, cur_hwnd, cur_title)

                        # Priority B: guiding mode auto-advance (human-action or window-change gated)
                        elif self.watch_armed and self.auto_watch_enabled and has_buf and settled:
                            human_recent = (t0 - self._human_acted_ts) < 8.0
                            has_win_or_cut = any(e.kind in ("win_change", "scene_cut") for e in self.delta_buffer)
                            if human_recent or has_win_or_cut:
                                evs = list(self.delta_buffer)
                                self.delta_buffer.clear()
                                self.watch_armed = False
                                self.fired_count += 1
                                fire_bundle = self._build_bundle("auto_advance", evs, t0, cur_hwnd, cur_title)

                        # Priority C: optional L1 ephemeral_probe (proactive semantic gate)
                        elif self.proactive_probe_enabled and has_buf and settled:
                            max_score = max(e.score for e in self.delta_buffer)
                            has_major = any(e.kind in ("scene_cut", "win_change") for e in self.delta_buffer) or max_score >= 22.0
                            if has_major and self._can_spend_proactive_budget(t0):
                                evs = list(self.delta_buffer)
                                self.delta_buffer.clear()
                                self.fired_count += 1
                                fire_bundle = self._build_bundle("proactive_probe", evs, t0, cur_hwnd, cur_title)

                if fire_bundle is not None:
                    if self.on_gate_fire is not None:
                        self.on_gate_fire(fire_bundle)
                    elif self.on_auto_advance is not None and fire_bundle.trigger_reason == "auto_advance":
                        self.on_auto_advance()
            except Exception:
                pass
            time.sleep(max(0.05, 0.38 - (time.monotonic() - t0)))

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
