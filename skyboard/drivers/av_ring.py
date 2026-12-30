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
from skyboard.drivers.win_ocr import WinOcrClient, match_ocr_text

if hasattr(ctypes, "windll"):
    import win32gui


@dataclass
class FocusWave:
    """Single smooth 2D Gaussian attention wave (positive = focus, negative = soft inhibit)."""

    x: float          # center X in 0..1000
    y: float          # center Y in 0..1000
    radius: float     # Gaussian sigma in 0..1000 (35..450)
    weight: float     # initial weight: +0.05..+1.0 (focus) or -1.0..-0.05 (soft mute)
    half_life_sec: float = 90.0
    created_ts: float = field(default_factory=time.monotonic)
    label: str = ""


class GaussianAttentionField:
    """
    Conserved-budget, exponentially decaying 2D Gaussian spatial attention field (1~4 foci).

    Instead of discontinuous hard boxes, Gaussian waves redistribute a conserved total
    attention mass across the 9x16 spatial grid:
      W(x,y,t) = (1 - alpha(t)) * 1.0 + alpha(t) * N * sum_i(w_i(t) * G_i_norm(x,y)) / sum(w_i)
    where alpha(t) = min(0.85, sum_{w_i>0} w_i(t)) decays smoothly over time back to uniform
    peripheral vigilance, while tighter radii concentrate sharper local sensitivity and multiple
    foci compete fairly for the bounded total budget.
    """

    ROWS = 9
    COLS = 16
    MAX_POSITIVE_FOCI = 4
    MAX_NEGATIVE_FOCI = 2
    MAX_ALPHA = 0.85

    def __init__(self):
        self._waves: list[FocusWave] = []
        # Precompute normalized 0..1000 cell center coordinates (9, 16)
        xs = (np.arange(self.COLS, dtype=np.float32) + 0.5) * (1000.0 / self.COLS)
        ys = (np.arange(self.ROWS, dtype=np.float32) + 0.5) * (1000.0 / self.ROWS)
        self._gx, self._gy = np.meshgrid(xs, ys)

    def clear(self) -> None:
        self._waves.clear()

    def set_foci(self, foci: list[dict[str, Any]], *, clear: bool = True, now: float | None = None) -> list[dict[str, Any]]:
        t = time.monotonic() if now is None else float(now)
        if clear:
            self._waves.clear()
        for item in foci or []:
            if not isinstance(item, dict):
                continue
            x = max(0.0, min(1000.0, float(item.get("x", 500.0))))
            y = max(0.0, min(1000.0, float(item.get("y", 500.0))))
            rad = max(35.0, min(450.0, float(item.get("radius", 140.0))))
            w = float(item.get("weight", 0.6))
            if abs(w) < 0.05:
                continue
            w = max(-1.0, min(1.0, w))
            hl = max(10.0, min(1800.0, float(item.get("half_life_sec", 90.0))))
            lbl = str(item.get("label") or "")[:32]
            self._waves.append(FocusWave(x=x, y=y, radius=rad, weight=w, half_life_sec=hl, created_ts=t, label=lbl))

        # Enforce caps (max 4 positive foci, max 2 inhibitory waves)
        pos = [w for w in self._waves if w.weight > 0][-self.MAX_POSITIVE_FOCI :]
        neg = [w for w in self._waves if w.weight < 0][-self.MAX_NEGATIVE_FOCI :]
        # Conserve total positive attention budget <= 1.0
        pos_sum = sum(w.weight for w in pos)
        if pos_sum > 1.0:
            scale = 1.0 / pos_sum
            for w in pos:
                w.weight *= scale
        self._waves = pos + neg
        return self.describe(now=t)

    def compute(self, now: float | None = None) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
        t = time.monotonic() if now is None else float(now)
        alive: list[FocusWave] = []
        pos_active: list[tuple[FocusWave, float]] = []
        neg_active: list[tuple[FocusWave, float]] = []

        for w in self._waves:
            dt = max(0.0, t - w.created_ts)
            eff = w.weight * (0.5 ** (dt / w.half_life_sec))
            if abs(eff) >= 0.03:
                alive.append(w)
                if eff > 0:
                    pos_active.append((w, eff))
                else:
                    neg_active.append((w, -eff))
        self._waves = alive

        n_cells = float(self.ROWS * self.COLS)
        grid = np.ones((self.ROWS, self.COLS), dtype=np.float32)

        alpha = 0.0
        if pos_active:
            total_w = sum(eff for _, eff in pos_active)
            alpha = min(self.MAX_ALPHA, total_w)
            mix = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
            for w, eff in pos_active:
                dx = self._gx - w.x
                dy = self._gy - w.y
                # Smooth 2D Gaussian PDF normalized over grid so tight radius concentrates sensitivity
                g = np.exp(-0.5 * (dx * dx + dy * dy) / (w.radius * w.radius)).astype(np.float32)
                g_sum = float(g.sum())
                if g_sum > 1e-6:
                    mix += (eff / max(1e-6, total_w)) * (g / g_sum)
            m_sum = float(mix.sum())
            if m_sum > 1e-6:
                prob = (1.0 - alpha) * (1.0 / n_cells) + alpha * (mix / m_sum)
                grid = (prob * n_cells).astype(np.float32)

        for w, eff in neg_active:
            dx = self._gx - w.x
            dy = self._gy - w.y
            g = np.exp(-0.5 * (dx * dx + dy * dy) / (w.radius * w.radius)).astype(np.float32)
            grid *= np.clip(1.0 - min(0.92, eff) * g, 0.08, 1.0)

        return grid, float(alpha), self.describe(now=t)

    def focus_bounding_box(self, now: float | None = None) -> list[int] | None:
        t = time.monotonic() if now is None else float(now)
        xs1, ys1, xs2, ys2 = [], [], [], []
        for w in self._waves:
            eff = w.weight * (0.5 ** (max(0.0, t - w.created_ts) / w.half_life_sec))
            if eff >= 0.05:
                span = min(450.0, w.radius * 2.0)
                xs1.append(max(0, int(w.x - span)))
                ys1.append(max(0, int(w.y - span)))
                xs2.append(min(1000, int(w.x + span)))
                ys2.append(min(1000, int(w.y + span)))
        if not xs1:
            return None
        return [min(xs1), min(ys1), max(xs2), max(ys2)]

    def describe(self, now: float | None = None) -> list[dict[str, Any]]:
        t = time.monotonic() if now is None else float(now)
        out: list[dict[str, Any]] = []
        for w in self._waves:
            eff = w.weight * (0.5 ** (max(0.0, t - w.created_ts) / w.half_life_sec))
            if abs(eff) >= 0.03:
                out.append({
                    "x": int(round(w.x)),
                    "y": int(round(w.y)),
                    "radius": int(round(w.radius)),
                    "weight": round(eff, 3),
                    "half_life_sec": round(w.half_life_sec, 1),
                    "label": w.label,
                })
        return out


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

    def observe(self, gray_90x160: np.ndarray, attn_grid: np.ndarray | None = None) -> dict[str, Any]:
        g = gray_90x160.astype(np.float32)
        feat = self._feature(g)
        self._last_feat = feat

        if self._prev is None or self._low is None or self._high is None:
            self._prev = g
            self._low = g.copy()
            self._high = g.copy()
            self._history = [feat.copy()]
            return {
                "surprising": False,
                "moved": False,
                "scene_cut": False,
                "score": 0.0,
                "bbox": None,
                "dynamic_cells": 0,
                "raw_max_excess": 0.0,
                "raw_mean_excess": 0.0,
                "raw_mean_pct": 0.0,
                "attn_weighted_surprise": 0.0,
                "focus_peak_excess": 0.0,
                "edge_delta": 0.0,
                "hist_known": 0.0,
                "excess_grid": np.zeros((self.ROWS, self.COLS), dtype=np.float32),
            }

        # Freefall-style [low, high] excursion catches slow fades & small typing edits
        exc = np.maximum(g - self._low, self._high - g)
        frame_diff = np.abs(g - self._prev)
        combined = np.maximum(frame_diff, exc * 0.85)
        self._low = np.minimum(self._low, g)
        self._high = np.maximum(self._high, g)

        # Edge-gradient change catches crisp small text transitions even if mean luminance barely shifts
        prev_gx = np.abs(self._prev[:, 1:] - self._prev[:, :-1])
        curr_gx = np.abs(g[:, 1:] - g[:, :-1])
        edge_delta = float(np.abs(curr_gx - prev_gx).mean())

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
            sc = round(changed_ratio * 100.0, 1)
            return {
                "surprising": True,
                "moved": True,
                "scene_cut": True,
                "score": sc,
                "bbox": [0, 0, 1000, 1000],
                "dynamic_cells": 0,
                "raw_max_excess": sc,
                "raw_mean_excess": sc,
                "raw_mean_pct": sc,
                "attn_weighted_surprise": sc,
                "focus_peak_excess": sc,
                "edge_delta": round(edge_delta, 3),
                "hist_known": 0.0,
                "excess_grid": cell_pct.astype(np.float32),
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
        w_grid = attn_grid if (attn_grid is not None and attn_grid.shape == (self.ROWS, self.COLS)) else np.ones((self.ROWS, self.COLS), dtype=np.float32)
        weighted_excess = excess * w_grid
        weighted_pct = cell_pct * w_grid
        cell_floor = max(10.0, min(55.0, self.threshold * 3.5))

        if cell_mask.any():
            raw_max_excess = float(excess[cell_mask].max())
            raw_mean_excess = float(excess[cell_mask].mean())
            raw_mean_pct = float(cell_pct[cell_mask].mean())
            max_w_excess = float(weighted_excess[cell_mask].max())
            max_w_cell = float(weighted_pct[cell_mask].max())
            mean_w_pct = float(weighted_pct[cell_mask].mean())
            mean_w_excess = float(weighted_excess[cell_mask].mean())
            hi_attn = (w_grid >= 1.35) & cell_mask
            focus_peak_excess = float(weighted_excess[hi_attn].max()) if hi_attn.any() else raw_max_excess
        else:
            raw_max_excess = raw_mean_excess = raw_mean_pct = 0.0
            max_w_excess = max_w_cell = mean_w_pct = mean_w_excess = focus_peak_excess = 0.0

        # Compute changed bbox (0..1000) from active weighted surprising cells
        bbox = None
        hot = (weighted_excess >= max(8.0, cell_floor * 0.65)) & cell_mask
        if hot.any():
            ys, xs = np.where(hot)
            bbox = [
                int(xs.min() * 1000 / self.COLS),
                int(ys.min() * 1000 / self.ROWS),
                int((xs.max() + 1) * 1000 / self.COLS),
                int((ys.max() + 1) * 1000 / self.ROWS),
            ]

        raw_surprise = (
            (max_w_excess >= cell_floor and max_w_cell >= cell_floor)
            or (mean_w_pct >= self.threshold and mean_w_excess >= self.threshold * 0.55)
        )
        # Inside strong Gaussian focus (>1.6x weight), bypass full-screen history-bank suppression so small local changes fire!
        focus_override = bool((w_grid >= 1.6).any() and focus_peak_excess >= cell_floor)
        surprising = ((not known) or focus_override) and raw_surprise
        moved = ((not known) or focus_override) and (
            raw_surprise or mean_w_pct >= max(1.0, self.threshold * 0.35) or max_w_cell >= max(7.0, cell_floor * 0.45)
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
        attn_score = round(max(max_w_excess, mean_w_pct), 1)
        return {
            "surprising": surprising,
            "moved": moved,
            "scene_cut": False,
            "score": attn_score,
            "bbox": bbox,
            "dynamic_cells": dyn_cells,
            "raw_max_excess": round(raw_max_excess, 2),
            "raw_mean_excess": round(raw_mean_excess, 2),
            "raw_mean_pct": round(raw_mean_pct, 2),
            "attn_weighted_surprise": attn_score,
            "focus_peak_excess": round(focus_peak_excess, 2),
            "edge_delta": round(edge_delta, 3),
            "hist_known": 1.0 if known else 0.0,
            "excess_grid": excess.astype(np.float32),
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
    trigger_reason: str  # auto_advance | wait_matched | wait_timeout | proactive_probe | manual_context
    events: list[DeltaEvent] = field(default_factory=list)
    timeline_text: str = ""
    storyboard_b64: str = ""
    window_title: str = ""
    hwnd: int = 0
    event_id: str = ""
    extra_note: str = ""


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

    def __init__(self, cfg: dict[str, Any] | None = None, *, telemetry: Any = None, ocr: WinOcrClient | None = None):
        self.stop_evt = threading.Event()
        self.video_ring: collections.deque[tuple[float, bytes]] = collections.deque(maxlen=60)
        self.delta_buffer: collections.deque[DeltaEvent] = collections.deque(maxlen=24)

        self.attention = GaussianAttentionField()
        self.detector = SurpriseDetector(threshold=5.0)
        self.ocr = ocr if ocr is not None else WinOcrClient()
        self.telemetry = telemetry
        self._episode_id_fn: Callable[[], str] = lambda: ""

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
        self._prev_gray90: np.ndarray | None = None

        # Guiding watch & sentinel wait state
        self.watch_armed = False
        self.wait_spec: dict[str, Any] | None = None

        # Telemetry
        self.dropped_count = 0
        self.fired_count = 0
        self.last_gate_prob = 0.0
        self._black_streak = 0
        self.black_frame_suspect = False

        # Callback: receives `DeltaBundle` on FIRE
        self.on_gate_fire: Callable[[DeltaBundle], None] | None = None
        # Legacy alias kept for compatibility
        self.on_auto_advance: Callable[[], None] | None = None
        self._lock = threading.Lock()
        if cfg:
            self.apply_config(cfg)

    def set_episode_provider(self, fn: Callable[[], str]) -> None:
        self._episode_id_fn = fn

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
        self.ocr.close()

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

    def set_focus_waves(self, foci: list[dict[str, Any]], *, clear: bool = True) -> dict[str, Any]:
        with self._lock:
            active = self.attention.set_foci(foci, clear=clear)
            grid, alpha, _ = self.attention.compute()
            return {
                "ok": True,
                "active_foci": active,
                "focus_energy": round(alpha, 3),
                "peak_gain": round(float(grid.max()), 2),
                "peripheral_floor": round(float(grid.min()), 2),
            }

    def get_focus_status(self) -> dict[str, Any]:
        with self._lock:
            grid, alpha, active = self.attention.compute()
            return {
                "active_foci": active,
                "focus_energy": round(alpha, 3),
                "peak_gain": round(float(grid.max()), 2),
            }

    def find_text_now(self, query: str = "", region: list[int] | None = None, bgr: np.ndarray | None = None) -> dict[str, Any]:
        frame = bgr if bgr is not None else (grab_screen_bgr() if hasattr(ctypes, "windll") else None)
        if frame is None:
            return {"ok": False, "error": "No desktop frame available"}
        items = self.ocr.recognize_bgr(frame, region_norm=region)
        matches = match_ocr_text(items, query) if query.strip() else items
        return {
            "ok": True,
            "query": query,
            "lang": self.ocr.lang,
            "total_lines": len(items),
            "matches": matches[:25],
        }

    @staticmethod
    def _crop_gray90(gray90: np.ndarray, region_norm: list[int] | None) -> np.ndarray:
        if not region_norm or len(region_norm) != 4:
            return gray90
        h, w = gray90.shape[:2]
        x1, y1, x2, y2 = [max(0.0, min(1000.0, float(v))) for v in region_norm]
        c1 = max(0, min(w - 1, int(min(x1, x2) * w / 1000.0)))
        r1 = max(0, min(h - 1, int(min(y1, y2) * h / 1000.0)))
        c2 = max(c1 + 1, min(w, int(math.ceil(max(x1, x2) * w / 1000.0))))
        r2 = max(r1 + 1, min(h, int(math.ceil(max(y1, y2) * h / 1000.0))))
        return gray90[r1:r2, c1:c2]

    @staticmethod
    def _roi_changed_for_ocr(prev_roi: np.ndarray | None, cur_roi: np.ndarray) -> bool:
        if prev_roi is None or prev_roi.shape != cur_roi.shape:
            return True
        diff = np.abs(cur_roi.astype(np.float32) - prev_roi.astype(np.float32))
        return float((diff > 14.0).mean()) >= 0.008 or float(diff.mean()) >= 1.8

    def set_wait_sentinel(
        self,
        *,
        mode: str = "change",
        window_contains: str = "",
        text: str = "",
        gone: bool = False,
        region: list[int] | None = None,
        timeout_sec: float = 30.0,
        cur_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        target_text = (text or "").strip()
        eff_mode = "text" if target_text else (mode if mode in ("change", "settle", "window", "text") else "change")

        # Default OCR region to active Gaussian focus union if caller did not specify a box
        eff_region = list(region[:4]) if (region and len(region) == 4) else None
        if eff_region is None and eff_mode == "text":
            with self._lock:
                eff_region = self.attention.focus_bounding_box(now)

        # Yuzu-style 0-tick synchronous precheck for text conditions!
        if eff_mode == "text" and target_text:
            frame = cur_bgr if cur_bgr is not None else (grab_screen_bgr() if hasattr(ctypes, "windll") else None)
            if frame is not None and self.ocr.available:
                items = self.ocr.recognize_bgr(frame, region_norm=eff_region)
                matches = match_ocr_text(items, target_text)
                satisfied = (not matches) if gone else bool(matches)
                if satisfied:
                    msg = f"画面里已经没有「{target_text}」" if gone else f"画面里已经出现「{target_text}」"
                    return {
                        "ok": True,
                        "immediate": True,
                        "reason": msg,
                        "region": eff_region,
                        "matches": [] if gone else matches[:8],
                    }

        spec = {
            "mode": eff_mode,
            "window_contains": window_contains.strip(),
            "text": target_text,
            "gone": bool(gone),
            "region": eff_region,
            "started": now,
            "deadline": now + max(3.0, min(float(timeout_sec), 180.0)),
            "ocr_checked": False,
            "last_ocr_ts": 0.0,
            "last_ocr_roi": None,
            "gone_streak": 0,
            "gone_first_ts": 0.0,
        }
        with self._lock:
            self.wait_spec = spec
            self.delta_buffer.clear()
        return {
            "ok": True,
            "immediate": False,
            "wait": {
                "mode": spec["mode"],
                "window_contains": spec["window_contains"],
                "text": spec["text"],
                "gone": spec["gone"],
                "region": spec["region"],
                "timeout_sec": timeout_sec,
            },
        }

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

    def _build_bundle(
        self,
        reason: str,
        evs: list[DeltaEvent],
        now: float,
        hwnd: int,
        title: str,
        *,
        event_id: str = "",
        extra_note: str = "",
    ) -> DeltaBundle:
        lines: list[str] = []
        if extra_note:
            lines.append(f"- [sentinel] {extra_note}")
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
            event_id=event_id,
            extra_note=extra_note,
        )

    def _build_feature_vec_locked(self, obs: dict[str, Any], win_changed: bool, focus_alpha: float, now: float) -> list[float]:
        aud_active = 1.0 if (now - self.audio_active_ts < 2.5) else 0.0
        dt_human = min(1.0, max(0.0, (now - self._human_acted_ts) / 15.0)) if self._human_acted_ts > 0 else 1.0
        buf_n = min(1.0, len(self.delta_buffer) / 8.0)
        buf_span = min(1.0, max(0.0, (now - self.delta_buffer[0].ts) / 15.0)) if self.delta_buffer else 0.0
        return [
            float(obs.get("attn_weighted_surprise") or 0.0) / 100.0,
            float(obs.get("raw_max_excess") or 0.0) / 100.0,
            float(obs.get("raw_mean_excess") or 0.0) / 100.0,
            float(obs.get("raw_mean_pct") or 0.0) / 100.0,
            float(obs.get("edge_delta") or 0.0) / 25.0,
            1.0 if obs.get("scene_cut") else 0.0,
            1.0 if win_changed else 0.0,
            float(self.dynamic_cells) / 144.0,
            float(focus_alpha),
            float(obs.get("focus_peak_excess") or 0.0) / 100.0,
            min(1.0, float(self.audio_rms_recent) * 10.0),
            aud_active,
            dt_human,
            buf_n,
            buf_span,
            float(obs.get("hist_known") or 0.0),
        ]

    def snapshot_summary(self) -> str:
        with self._lock:
            aud = "playing" if (time.monotonic() - self.audio_active_ts < 2.5) else "silent"
            _, alpha, active_foci = self.attention.compute()
            f_s = f", foci={len(active_foci)}(E={alpha:.2f})" if active_foci else ""
            w_s = ""
            if self.wait_spec:
                ws = self.wait_spec
                if ws["mode"] == "text":
                    w_s = f", wait={'gone:' if ws['gone'] else 'text:'}{ws['text']}"
                else:
                    w_s = f", wait={ws['mode']}"
            bf_s = ", BLACK_FRAME(UAC/独占全屏/断连)" if self.black_frame_suspect else ""
            return (
                f"buf={len(self.delta_buffer)}ev, dyn_cells={self.dynamic_cells}/144, "
                f"fired={self.fired_count}/drop={self.dropped_count}, audio={aud}({self.audio_rms_recent:.3f}){f_s}{w_s}{bf_s}"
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

                # Consecutive black-frame / exclusive-fullscreen / UAC guard (SkydiveSafetyGuard)
                if float(gray90.mean()) < 2.0 and float(gray90.std()) < 1.5:
                    with self._lock:
                        self._black_streak += 1
                        if self._black_streak >= 3:
                            self.black_frame_suspect = True
                    time.sleep(0.45)
                    continue
                elif self._black_streak:
                    with self._lock:
                        self._black_streak = 0
                        self.black_frame_suspect = False

                # Store compact JPEG into 30s AV ring every ~0.5s
                _, enc = cv2.imencode(".jpg", cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA), [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                cur_hwnd = win32gui.GetForegroundWindow()
                cur_title = win32gui.GetWindowText(cur_hwnd) if cur_hwnd else ""

                fire_bundle: DeltaBundle | None = None
                ocr_job: dict[str, Any] | None = None
                log_args: dict[str, Any] | None = None

                with self._lock:
                    self.video_ring.append((t0, enc.tobytes()))
                    attn_grid, focus_alpha, active_foci = self.attention.compute(t0)
                    prev_gray = self._prev_gray90
                    obs = self.detector.observe(gray90, attn_grid=attn_grid)
                    self._prev_gray90 = gray90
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

                    feat_vec = self._build_feature_vec_locked(obs, win_changed, focus_alpha, t0)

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
                                fire_bundle = self._build_bundle(
                                    "wait_timeout", evs, t0, cur_hwnd, cur_title,
                                    extra_note=f"等待超时 ({ws['mode']}: {ws.get('text') or ws.get('window_contains') or ''})",
                                )
                            elif ws["mode"] == "text" and ws.get("text"):
                                cur_roi = self._crop_gray90(gray90, ws.get("region"))
                                need_ocr = (
                                    (not ws["ocr_checked"])
                                    or self._roi_changed_for_ocr(ws["last_ocr_roi"], cur_roi)
                                    or ((t0 - ws["last_ocr_ts"]) >= 2.2)
                                )
                                if need_ocr:
                                    ocr_job = {
                                        "text": ws["text"],
                                        "gone": ws["gone"],
                                        "region": ws.get("region"),
                                        "roi_gray": cur_roi.copy(),
                                        "feat_vec": feat_vec,
                                        "foci": active_foci,
                                        "attn_grid": attn_grid,
                                        "obs": obs,
                                        "prev_gray": prev_gray,
                                    }
                                elif ws["gone"] and ws["gone_streak"] == 1 and (t0 - ws["gone_first_ts"]) >= 0.75:
                                    evs = list(self.delta_buffer)
                                    self.delta_buffer.clear()
                                    self.wait_spec = None
                                    self.fired_count += 1
                                    fire_bundle = self._build_bundle(
                                        "wait_matched", evs, t0, cur_hwnd, cur_title,
                                        extra_note=f"文字「{ws['text']}」已确认消失（双帧防抖）",
                                    )
                            elif ws["mode"] == "window" and ws["window_contains"].lower() in cur_title.lower():
                                evs = list(self.delta_buffer)
                                self.delta_buffer.clear()
                                self.wait_spec = None
                                self.fired_count += 1
                                fire_bundle = self._build_bundle(
                                    "wait_matched", evs, t0, cur_hwnd, cur_title,
                                    extra_note=f"前台窗口命中关键字「{ws['window_contains']}」",
                                )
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
                        log_args = {
                            "decision": "WAIT_MATCHED" if fire_bundle.trigger_reason == "wait_matched" else "FIRE",
                            "reason": fire_bundle.trigger_reason,
                            "features": feat_vec,
                            "foci": active_foci,
                            "obs": obs,
                            "prev_gray": prev_gray,
                            "attn_grid": attn_grid,
                        }
                    elif (obs["surprising"] or obs["moved"] or win_changed) and not in_self_mute:
                        log_args = {
                            "decision": "HOLD" if len(self.delta_buffer) > 0 else "DROP",
                            "reason": "collector_sample",
                            "features": feat_vec,
                            "foci": active_foci,
                            "obs": obs,
                            "prev_gray": prev_gray,
                            "attn_grid": attn_grid,
                        }

                # Execute offline WinRT OCR outside the lock so collector latency stays smooth
                if ocr_job is not None and fire_bundle is None and self.ocr.available:
                    items = self.ocr.recognize_bgr(bgr, region_norm=ocr_job["region"])
                    matches = match_ocr_text(items, ocr_job["text"])
                    now_ocr = time.monotonic()
                    with self._lock:
                        ws = self.wait_spec
                        if ws is not None and ws.get("mode") == "text" and ws.get("text") == ocr_job["text"]:
                            ws["ocr_checked"] = True
                            ws["last_ocr_ts"] = now_ocr
                            ws["last_ocr_roi"] = ocr_job["roi_gray"]
                            if not ws["gone"]:
                                if matches:
                                    evs = list(self.delta_buffer)
                                    self.delta_buffer.clear()
                                    self.wait_spec = None
                                    self.fired_count += 1
                                    top_m = matches[0]
                                    note = f"画面出现「{ws['text']}」(匹配「{top_m['text']}」 box={top_m['box']} center={top_m['center']})"
                                    fire_bundle = self._build_bundle("wait_matched", evs, now_ocr, cur_hwnd, cur_title, extra_note=note)
                                    log_args = {
                                        "decision": "WAIT_MATCHED",
                                        "reason": "wait_text_appear",
                                        "features": ocr_job["feat_vec"],
                                        "foci": ocr_job["foci"],
                                        "obs": ocr_job["obs"],
                                        "prev_gray": ocr_job["prev_gray"],
                                        "attn_grid": ocr_job["attn_grid"],
                                    }
                            else:
                                if not matches:
                                    if ws["gone_streak"] == 0:
                                        ws["gone_streak"] = 1
                                        ws["gone_first_ts"] = now_ocr
                                    elif (now_ocr - ws["gone_first_ts"]) >= 0.70:
                                        evs = list(self.delta_buffer)
                                        self.delta_buffer.clear()
                                        self.wait_spec = None
                                        self.fired_count += 1
                                        note = f"文字「{ws['text']}」已确认消失（双帧防抖）"
                                        fire_bundle = self._build_bundle("wait_matched", evs, now_ocr, cur_hwnd, cur_title, extra_note=note)
                                        log_args = {
                                            "decision": "WAIT_MATCHED",
                                            "reason": "wait_text_gone",
                                            "features": ocr_job["feat_vec"],
                                            "foci": ocr_job["foci"],
                                            "obs": ocr_job["obs"],
                                            "prev_gray": ocr_job["prev_gray"],
                                            "attn_grid": ocr_job["attn_grid"],
                                        }
                                else:
                                    ws["gone_streak"] = 0
                                    ws["gone_first_ts"] = 0.0

                # Record multi-timescale telemetry & gate net score outside the lock
                if self.telemetry is not None and log_args is not None:
                    ev_id = self.telemetry.log_perception(
                        decision=log_args["decision"],
                        reason=log_args["reason"],
                        episode_id=self._episode_id_fn(),
                        window_title=cur_title,
                        features=log_args["features"],
                        foci=log_args["foci"],
                        changed_bbox=log_args["obs"].get("bbox"),
                        prev_gray_90x160=log_args["prev_gray"],
                        curr_gray_90x160=gray90,
                        attn_map=log_args["attn_grid"],
                        excess_grid=log_args["obs"].get("excess_grid"),
                    )
                    if fire_bundle is not None and ev_id:
                        fire_bundle.event_id = ev_id

                if fire_bundle is not None:
                    if self.on_gate_fire is not None:
                        self.on_gate_fire(fire_bundle)
                    elif self.on_auto_advance is not None and fire_bundle.trigger_reason == "auto_advance":
                        self.on_auto_advance()
            except Exception:
                with self._lock:
                    self._black_streak += 1
                    if self._black_streak >= 3:
                        self.black_frame_suspect = True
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
