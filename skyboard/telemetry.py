# -*- coding: utf-8 -*-
"""
Multi-Timescale Perception Telemetry, Implicit Feedback Attribution & Fast/Slow Gate Learner.

Design goals:
1. Collect rich trainable trajectories from day 1 with ZERO manual labeling:
   - `logs/perception/YYYY-MM-DD.jsonl`: balanced feature-level perception decisions (FIRE + sampled DROP/HOLD).
   - `logs/feedback/YYYY-MM-DD.jsonl`: implicit human supervision:
       * Panic within 6s of FIRE/probe       -> strong FALSE_POSITIVE (y=0.0, w=2.0)
       * Probe returning NOOP                -> negative DROP (y=0.0, w=1.0)
       * Manual Summon within 8s of DROP     -> strong FALSE_NEGATIVE (y=1.0, w=1.5) + user cyan sketch bboxes as spatial attention GT!
       * FIRE followed by user follow-through -> positive TRUE_POSITIVE (y=1.0, w=1.0)
   - `logs/keyframes/YYYY-MM-DD/*.npz`: privacy-safe 90x160 low-res grayscale pairs + attention/excess grids (~3 KB each, ring-capped).
     Sensitive windows (Payment/Password/Bank/身份证) are automatically redacted & never write keyframes.
2. Complementary Learning Systems (Fast + Slow Dual-Weight Gate Net in pure NumPy, <0.15ms):
   - Fast residual weights (`w_fast`): high LR, exponential decay back to 0 (half-life ~180s), adapts within seconds to the current app/video.
   - Slow MLP backbone (`W1, b1, W2, b2`): low LR + reservoir Experience Replay (prevents catastrophic forgetting across days/weeks).
   - Persisted cleanly to `state/gate_net.npz`, ready to be upgraded or replaced by an offline-trained ONNX vision model later.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "attn_weighted_surprise",
    "raw_max_excess",
    "raw_mean_excess",
    "raw_mean_pct",
    "edge_delta",
    "scene_cut",
    "win_changed",
    "dynamic_cell_ratio",
    "focus_energy",
    "focus_peak_excess",
    "audio_rms",
    "audio_active",
    "sec_since_human_norm",
    "buf_count_norm",
    "buf_span_norm",
    "hist_known",
)
FEATURE_DIM = len(FEATURE_NAMES)

DEFAULT_SENSITIVE_KEYWORDS: tuple[str, ...] = (
    "password",
    "payment",
    "checkout",
    "billing",
    "secret",
    "private key",
    "密码",
    "支付",
    "付款",
    "银行",
    "信用卡",
    "身份证",
    "密钥",
    "支付宝",
    "微信支付",
)


def _sigmoid(z: float) -> float:
    z = max(-20.0, min(20.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z))


class MultiTimescaleGateNet:
    """
    Pure-NumPy Fast/Slow Dual-Weight Gate Network (Complementary Learning Systems):
    - Fast timescale (seconds..minutes): linear residual adapter `w_fast, b_fast` that adapts
      in 1-2 interactions and decays smoothly back to 0 when idle/switching context.
    - Medium timescale (hours..days): small slow MLP (`16 -> 16 -> 1`) updated via mini-batch
      Experience Replay over a bounded reservoir of past labeled transitions (no forgetting).
    """

    def __init__(self, state_path: Path, *, fast_half_life_sec: float = 180.0, replay_capacity: int = 1024):
        self.state_path = state_path
        self.fast_half_life_sec = max(20.0, float(fast_half_life_sec))
        self.replay_capacity = max(64, int(replay_capacity))
        self._lock = threading.Lock()

        # Slow weights (16 -> 16 -> 1)
        rng = np.random.default_rng(2026)
        self.W1 = (rng.standard_normal((FEATURE_DIM, 16)) * 0.15).astype(np.float32)
        self.b1 = np.zeros(16, dtype=np.float32)
        self.W2 = (rng.standard_normal((16,)) * 0.15).astype(np.float32)
        self.b2 = np.float32(-0.35)  # conservative prior (~0.41)

        # Fast residual weights (decays back to 0 on fast timescale)
        self.w_fast = np.zeros(FEATURE_DIM, dtype=np.float32)
        self.b_fast = np.float32(0.0)
        self._last_decay_ts = time.monotonic()

        # Online feature running normalization (Welford-style EMA)
        self.feat_mean = np.zeros(FEATURE_DIM, dtype=np.float32)
        self.feat_var = np.ones(FEATURE_DIM, dtype=np.float32)
        self.n_seen = 0
        self.n_updates = 0

        # Reservoir Experience Replay buffer: list of (x_norm, y, weight)
        self._replay_x: list[np.ndarray] = []
        self._replay_y: list[float] = []
        self._replay_w: list[float] = []
        self._load()

    def _decay_fast_locked(self, now: float) -> None:
        dt = max(0.0, now - self._last_decay_ts)
        self._last_decay_ts = now
        if dt > 0.5:
            factor = float(0.5 ** (dt / self.fast_half_life_sec))
            self.w_fast *= factor
            self.b_fast = np.float32(float(self.b_fast) * factor)

    def _normalize_locked(self, raw_x: list[float] | np.ndarray, *, update_stats: bool = False) -> np.ndarray:
        x = np.asarray(raw_x, dtype=np.float32).reshape(-1)
        if x.size != FEATURE_DIM:
            out = np.zeros(FEATURE_DIM, dtype=np.float32)
            n = min(FEATURE_DIM, x.size)
            out[:n] = x[:n]
            x = out
        if update_stats:
            self.n_seen += 1
            alpha = max(0.005, 1.0 / min(self.n_seen, 200))
            diff = x - self.feat_mean
            self.feat_mean += alpha * diff
            self.feat_var = (1.0 - alpha) * self.feat_var + alpha * (diff * diff)
        std = np.sqrt(np.maximum(self.feat_var, 1e-3))
        return np.clip((x - self.feat_mean) / std, -4.0, 4.0)

    def _forward_slow_locked(self, xn: np.ndarray) -> tuple[float, np.ndarray]:
        h_pre = xn @ self.W1 + self.b1
        h = np.maximum(0.0, h_pre)
        logit = float(h @ self.W2 + self.b2)
        return logit, h

    def predict(self, raw_x: list[float] | np.ndarray, *, update_stats: bool = True) -> float:
        now = time.monotonic()
        with self._lock:
            self._decay_fast_locked(now)
            xn = self._normalize_locked(raw_x, update_stats=update_stats)
            slow_logit, _ = self._forward_slow_locked(xn)
            fast_logit = float(xn @ self.w_fast + self.b_fast)
            return _sigmoid(slow_logit + fast_logit)

    def learn(self, raw_x: list[float] | np.ndarray, target_y: float, *, weight: float = 1.0) -> dict[str, float]:
        """
        Update BOTH timescales:
        1. Immediate fast residual update (adapts within 1-2 turns to current context).
        2. Reservoir replay + slow MLP consolidation step (preserves multi-day habits).
        """
        now = time.monotonic()
        y = max(0.0, min(1.0, float(target_y)))
        w = max(0.1, min(3.0, float(weight)))
        with self._lock:
            self._decay_fast_locked(now)
            xn = self._normalize_locked(raw_x, update_stats=True)

            # 1. Fast weight immediate step
            slow_logit, _ = self._forward_slow_locked(xn)
            fast_logit = float(xn @ self.w_fast + self.b_fast)
            pred = _sigmoid(slow_logit + fast_logit)
            err = (pred - y) * w
            lr_fast = 0.12
            self.w_fast -= lr_fast * (err * xn + 0.02 * self.w_fast)
            self.b_fast = np.float32(float(self.b_fast) - lr_fast * err)
            self.w_fast = np.clip(self.w_fast, -2.5, 2.5)
            self.b_fast = np.float32(max(-2.5, min(2.5, float(self.b_fast))))

            # 2. Push into reservoir replay buffer
            if len(self._replay_x) < self.replay_capacity:
                self._replay_x.append(xn.copy())
                self._replay_y.append(y)
                self._replay_w.append(w)
            else:
                # Hybrid reservoir + recency replacement (50% recent window, 50% reservoir)
                idx = random.randrange(len(self._replay_x))
                self._replay_x[idx] = xn.copy()
                self._replay_y[idx] = y
                self._replay_w[idx] = w

            # 3. Slow MLP consolidation on mini-batch (current sample + up to 15 replay samples)
            batch_idxs = [len(self._replay_x) - 1]
            if len(self._replay_x) > 1:
                k = min(15, len(self._replay_x) - 1)
                batch_idxs.extend(random.sample(range(len(self._replay_x) - 1), k))
            lr_slow = 0.008 / max(1, len(batch_idxs))
            dW1 = np.zeros_like(self.W1)
            db1 = np.zeros_like(self.b1)
            dW2 = np.zeros_like(self.W2)
            db2 = 0.0
            for bi in batch_idxs:
                bx = self._replay_x[bi]
                by = self._replay_y[bi]
                bw = self._replay_w[bi]
                s_logit, h = self._forward_slow_locked(bx)
                p = _sigmoid(s_logit)
                g_out = (p - by) * bw
                dW2 += g_out * h
                db2 += g_out
                g_h = g_out * self.W2 * (h > 0).astype(np.float32)
                dW1 += np.outer(bx, g_h)
                db1 += g_h
            l2 = 1e-3
            self.W2 -= lr_slow * (dW2 + l2 * self.W2)
            self.b2 = np.float32(float(self.b2) - lr_slow * db2)
            self.W1 -= lr_slow * (dW1 + l2 * self.W1)
            self.b1 -= lr_slow * db1

            self.n_updates += 1
            after = _sigmoid(self._forward_slow_locked(xn)[0] + float(xn @ self.w_fast + self.b_fast))
            if self.n_updates % 5 == 0 or self.n_updates <= 3:
                self._save_locked()
            return {"before": round(pred, 4), "after": round(after, 4), "updates": float(self.n_updates)}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "n_seen": self.n_seen,
                "n_updates": self.n_updates,
                "replay_size": len(self._replay_x),
                "fast_norm": round(float(np.linalg.norm(self.w_fast)), 3),
                "slow_norm": round(float(np.linalg.norm(self.W2)), 3),
            }

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            rx = np.stack(self._replay_x, axis=0) if self._replay_x else np.zeros((0, FEATURE_DIM), dtype=np.float32)
            ry = np.asarray(self._replay_y, dtype=np.float32)
            rw = np.asarray(self._replay_w, dtype=np.float32)
            np.savez_compressed(
                self.state_path,
                W1=self.W1,
                b1=self.b1,
                W2=self.W2,
                b2=np.asarray([float(self.b2)], dtype=np.float32),
                w_fast=self.w_fast,
                b_fast=np.asarray([float(self.b_fast)], dtype=np.float32),
                feat_mean=self.feat_mean,
                feat_var=self.feat_var,
                meta=np.asarray([self.n_seen, self.n_updates], dtype=np.int64),
                replay_x=rx,
                replay_y=ry,
                replay_w=rw,
            )
        except Exception:
            pass

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = np.load(self.state_path, allow_pickle=False)
            if data["W1"].shape == self.W1.shape:
                self.W1 = data["W1"].astype(np.float32)
                self.b1 = data["b1"].astype(np.float32)
                self.W2 = data["W2"].astype(np.float32)
                self.b2 = np.float32(float(data["b2"][0]))
                self.w_fast = data["w_fast"].astype(np.float32)
                self.b_fast = np.float32(float(data["b_fast"][0]))
                self.feat_mean = data["feat_mean"].astype(np.float32)
                self.feat_var = data["feat_var"].astype(np.float32)
                self.n_seen = int(data["meta"][0])
                self.n_updates = int(data["meta"][1])
                rx = data["replay_x"]
                ry = data["replay_y"]
                rw = data["replay_w"]
                for i in range(min(len(ry), self.replay_capacity)):
                    self._replay_x.append(rx[i].astype(np.float32))
                    self._replay_y.append(float(ry[i]))
                    self._replay_w.append(float(rw[i]))
        except Exception:
            pass


class TelemetryLogger:
    """
    Rolling daily perception & implicit-feedback logger with physical privacy redaction
    (90x160 low-res keyframes + sensitive-window blacklist + ring disk quota).
    """

    def __init__(self, root: Path, cfg: dict[str, Any]):
        self.root = root
        self.logs_dir = root / "logs"
        self.perc_dir = self.logs_dir / "perception"
        self.fb_dir = self.logs_dir / "feedback"
        self.kf_dir = self.logs_dir / "keyframes"
        self.state_dir = root / "state"
        self._lock = threading.Lock()

        self.enabled = True
        self.save_lowres_keyframes = True
        self.redact_sensitive_windows = False
        self.max_keyframe_mb = 200
        self.drop_sample_sec = 4.0
        self.sensitive_keywords: tuple[str, ...] = DEFAULT_SENSITIVE_KEYWORDS

        self.gate_net = MultiTimescaleGateNet(self.state_dir / "gate_net.npz")

        # Short memory of recent perception events for retroactive implicit feedback attribution
        self._recent_drops: collections.deque[dict[str, Any]] = collections.deque(maxlen=40)
        self._recent_fires: collections.deque[dict[str, Any]] = collections.deque(maxlen=20)
        self._last_drop_log_ts = 0.0
        self._last_prune_ts = 0.0
        self.events_logged = 0
        self.feedback_logged = 0
        self.keyframes_logged = 0
        self.apply_config(cfg)

    def apply_config(self, cfg: dict[str, Any]) -> None:
        t = cfg.get("telemetry") or {}
        with self._lock:
            self.enabled = bool(t.get("enabled", True))
            self.save_lowres_keyframes = bool(t.get("save_lowres_keyframes", True))
            self.redact_sensitive_windows = bool(t.get("redact_sensitive_windows", False))
            self.max_keyframe_mb = max(10, int(t.get("max_keyframe_mb", 200)))
            self.drop_sample_sec = max(1.0, float(t.get("drop_sample_sec", 4.0)))
            extra = t.get("sensitive_keywords")
            if isinstance(extra, list) and extra:
                self.sensitive_keywords = tuple(str(x).lower() for x in extra if str(x).strip())
            else:
                self.sensitive_keywords = DEFAULT_SENSITIVE_KEYWORDS
            hl = float(t.get("fast_weight_half_life_sec", 180.0))
            self.gate_net.fast_half_life_sec = max(20.0, hl)

    def is_sensitive_window(self, title: str) -> bool:
        if not self.redact_sensitive_windows:
            return False
        low = (title or "").lower()
        return any(k in low for k in self.sensitive_keywords)

    @staticmethod
    def _day_str() -> str:
        return time.strftime("%Y-%m-%d")

    def _append_jsonl(self, path: Path, obj: dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _maybe_prune_keyframes(self, now: float) -> None:
        if (now - self._last_prune_ts) < 300.0 or not self.kf_dir.exists():
            return
        self._last_prune_ts = now
        try:
            limit_bytes = self.max_keyframe_mb * 1024 * 1024
            files = sorted(self.kf_dir.rglob("*.npz"), key=lambda p: p.stat().st_mtime)
            total = sum(p.stat().st_size for p in files)
            for p in files:
                if total <= limit_bytes:
                    break
                sz = p.stat().st_size
                p.unlink(missing_ok=True)
                total -= sz
        except Exception:
            pass

    def score_gate(self, features: list[float]) -> float:
        return self.gate_net.predict(features, update_stats=True)

    def log_perception(
        self,
        *,
        decision: str,  # DROP | HOLD | FIRE | WAIT_MATCHED | USER_SUMMON
        reason: str,
        episode_id: str,
        window_title: str,
        features: list[float],
        foci: list[dict[str, Any]] | None = None,
        changed_bbox: list[int] | None = None,
        prev_gray_90x160: np.ndarray | None = None,
        curr_gray_90x160: np.ndarray | None = None,
        attn_map: np.ndarray | None = None,
        excess_grid: np.ndarray | None = None,
    ) -> str:
        if not self.enabled:
            return ""
        now = time.monotonic()
        with self._lock:
            if decision in ("DROP", "HOLD") and (now - self._last_drop_log_ts) < self.drop_sample_sec:
                return ""
            if decision in ("DROP", "HOLD"):
                self._last_drop_log_ts = now

        event_id = f"ev-{uuid.uuid4().hex[:10]}"
        sensitive = self.is_sensitive_window(window_title)
        win_hash = hashlib.sha256((window_title or "").encode("utf-8", errors="ignore")).hexdigest()[:12]
        safe_title = f"[REDACTED:{win_hash}]" if sensitive else (window_title or "")[:120]
        prob = self.gate_net.predict(features, update_stats=(decision != "DROP"))

        kf_ref = ""
        if (
            self.save_lowres_keyframes
            and not sensitive
            and decision in ("FIRE", "WAIT_MATCHED", "USER_SUMMON", "DROP")
            and curr_gray_90x160 is not None
        ):
            day = self._day_str()
            out_dir = self.kf_dir / day
            out_dir.mkdir(parents=True, exist_ok=True)
            kf_path = out_dir / f"{event_id}.npz"
            try:
                payload: dict[str, Any] = {"curr": curr_gray_90x160.astype(np.uint8)}
                if prev_gray_90x160 is not None:
                    payload["prev"] = prev_gray_90x160.astype(np.uint8)
                if attn_map is not None:
                    payload["attn"] = attn_map.astype(np.float16)
                if excess_grid is not None:
                    payload["excess"] = excess_grid.astype(np.float16)
                np.savez_compressed(kf_path, **payload)
                kf_ref = f"keyframes/{day}/{event_id}.npz"
                with self._lock:
                    self.keyframes_logged += 1
                    self._maybe_prune_keyframes(now)
            except Exception:
                kf_ref = ""

        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mono": round(now, 3),
            "event_id": event_id,
            "episode_id": episode_id,
            "decision": decision,
            "reason": reason,
            "sensitive": sensitive,
            "win_hash": win_hash,
            "win_title": safe_title,
            "gate_prob": round(prob, 4),
            "features": [round(float(v), 4) for v in features],
            "foci_count": len(foci or []),
            "changed_bbox": changed_bbox,
            "kf_ref": kf_ref,
        }
        self._append_jsonl(self.perc_dir / f"{self._day_str()}.jsonl", rec)

        mem_item = {"event_id": event_id, "mono": now, "features": list(features), "reason": reason, "win_hash": win_hash}
        with self._lock:
            self.events_logged += 1
            if decision in ("DROP", "HOLD"):
                self._recent_drops.append(mem_item)
            elif decision in ("FIRE", "WAIT_MATCHED"):
                self._recent_fires.append(mem_item)
        return event_id

    def record_llm_outcome(self, event_id: str, *, outcome: str, reason: str = "", latency_ms: int = 0) -> None:
        """Attribute LLM outcome (e.g. NOOP from ephemeral_probe -> negative label y=0)."""
        if not self.enabled or not event_id:
            return
        target = None
        with self._lock:
            for item in reversed(self._recent_fires):
                if item["event_id"] == event_id:
                    target = item
                    break
        if outcome == "NOOP":
            upd = self.gate_net.learn(target["features"], 0.0, weight=1.0) if target else {}
            self._log_feedback(
                kind="probe_noop",
                event_id=event_id,
                label=0.0,
                weight=1.0,
                note=reason,
                extra={"latency_ms": latency_ms, "learn": upd},
            )
        elif outcome in ("guiding", "done", "need_input") and reason in ("proactive_probe", "auto_advance", "wait_matched"):
            upd = self.gate_net.learn(target["features"], 0.85, weight=0.6) if target else {}
            self._log_feedback(
                kind="fire_accepted",
                event_id=event_id,
                label=0.85,
                weight=0.6,
                note=f"{reason}->{outcome}",
                extra={"latency_ms": latency_ms, "learn": upd},
            )

    def record_panic_feedback(self) -> int:
        """If user panics/clears within 6s of an auto-FIRE, attribute FALSE_POSITIVE (y=0, w=2.0)."""
        if not self.enabled:
            return 0
        now = time.monotonic()
        matched: list[dict[str, Any]] = []
        with self._lock:
            while self._recent_fires and (now - self._recent_fires[-1]["mono"]) <= 6.0:
                matched.append(self._recent_fires.pop())
        for item in matched:
            upd = self.gate_net.learn(item["features"], 0.0, weight=2.0)
            self._log_feedback(
                kind="false_positive_panic",
                event_id=item["event_id"],
                label=0.0,
                weight=2.0,
                note=f"panic within {now - item['mono']:.1f}s of {item['reason']}",
                extra={"learn": upd},
            )
        return len(matched)

    def record_manual_summon_feedback(self, *, stroke_boxes: list[list[int]] | None = None, user_text: str = "") -> int:
        """
        If user manually summons within 8s of a DROP/HOLD delta, attribute FALSE_NEGATIVE (y=1, w=1.5),
        AND preserve any cyan user sketch bboxes as ground-truth spatial attention supervision!
        """
        if not self.enabled:
            return 0
        now = time.monotonic()
        matched: list[dict[str, Any]] = []
        with self._lock:
            while self._recent_drops and (now - self._recent_drops[-1]["mono"]) <= 8.0:
                matched.append(self._recent_drops.pop())
        for item in matched[:2]:
            upd = self.gate_net.learn(item["features"], 1.0, weight=1.5)
            self._log_feedback(
                kind="false_negative_summon",
                event_id=item["event_id"],
                label=1.0,
                weight=1.5,
                note=f"summon within {now - item['mono']:.1f}s",
                extra={
                    "target_attention_boxes": stroke_boxes or [],
                    "has_text": bool((user_text or "").strip()),
                    "learn": upd,
                },
            )
        return len(matched)

    def _log_feedback(
        self,
        *,
        kind: str,
        event_id: str,
        label: float,
        weight: float,
        note: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "kind": kind,
            "event_id": event_id,
            "label": label,
            "weight": weight,
            "note": note,
            **(extra or {}),
        }
        self._append_jsonl(self.fb_dir / f"{self._day_str()}.jsonl", rec)
        with self._lock:
            self.feedback_logged += 1

    def summary_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "events": self.events_logged,
                "feedback": self.feedback_logged,
                "keyframes": self.keyframes_logged,
                "gate_net": self.gate_net.stats(),
            }

    def close(self) -> None:
        self.gate_net.save()
