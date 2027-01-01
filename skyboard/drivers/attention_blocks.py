# -*- coding: utf-8 -*-
"""
Composable Predictive Attention Blocks for Skyboard (`av_ring.py`).

Aligned with `phone-mesh/py/phone_attention.py` so desktop and mobile perception share one
transparent, inspectable vocabulary of blocks:
  - Modulators:  `AttentionBoost` (temporary post-attention sensitivity boost with exponential decay)
  - Reinforcers: `TotalChange`, `ChangeRate`, `Heartbeat`, `TextAppear`, `TextGone`
  - Suppressors: `SuppressRegion` (hard mute OR predictive rate-band where out-of-band spikes
                 break through!), `SuppressWhileText` (suppress while expected text is present)

Coordinates accept BOTH Skyboard native `[x1, y1, x2, y2]` in `0..1000` AND normalized `[0..1]`.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

NormROI = tuple[float, float, float, float]
FULL_ROI: NormROI = (0.0, 0.0, 1.0, 1.0)


def normalize_region(region: list[float] | tuple[float, ...] | None) -> NormROI:
    """Convert `[x1,y1,x2,y2]` in either `0..1000` or `0..1` into clamped normalized `[0..1]`."""
    if not region or len(region) != 4:
        return FULL_ROI
    vals = [float(v) for v in region]
    scale = 1000.0 if max(abs(v) for v in vals) > 1.01 else 1.0
    x0, y0, x1, y1 = [max(0.0, min(1.0, v / scale)) for v in vals]
    a, b = min(x0, x1), max(x0, x1)
    c, d = min(y0, y1), max(y0, y1)
    return (a, c, max(a + 1e-4, b), max(c + 1e-4, d))


def roi_to_1000(roi: NormROI) -> list[int]:
    return [int(round(v * 1000.0)) for v in roi]


def gray_roi_diff(
    a: np.ndarray,
    b: np.ndarray,
    roi: NormROI = FULL_ROI,
    *,
    mask: np.ndarray | None = None,
) -> float:
    """Mean normalized absolute diff `[0.0, 1.0]` inside `roi`, excluding `mask==True` cells."""
    h, w = a.shape[:2]
    r0, r1 = int(roi[1] * h), max(int(roi[1] * h) + 1, int(roi[3] * h))
    c0, c1 = int(roi[0] * w), max(int(roi[0] * w) + 1, int(roi[2] * w))
    delta = np.abs(a[r0:r1, c0:c1].astype(np.float32) - b[r0:r1, c0:c1].astype(np.float32)) * (1.0 / 255.0)
    if mask is not None:
        active = ~mask[r0:r1, c0:c1]
        if not np.any(active):
            return 0.0
        return float(np.mean(delta[active]))
    return float(np.mean(delta))


def apply_roi_mask(mask: np.ndarray, roi: NormROI) -> None:
    h, w = mask.shape[:2]
    r0, r1 = int(roi[1] * h), max(int(roi[1] * h) + 1, int(roi[3] * h))
    c0, c1 = int(roi[0] * w), max(int(roi[0] * w) + 1, int(roi[2] * w))
    mask[r0:r1, c0:c1] = True


@dataclass
class BlockTrigger:
    ts: float
    block: str
    kind: str
    region_1000: list[int]
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlockTickContext:
    now: float
    gray: np.ndarray
    prev_gray: np.ndarray | None
    dt: float
    sensitivity: float
    last_attention_ts: float
    ocr_check: Callable[[str, list[int] | None, bool], list[dict[str, Any]]] | None = None
    suppress_mask: np.ndarray | None = None


class AttentionBlock:
    kind: str = "block"
    polarity: str = "reinforce"  # "modulate" | "suppress" | "reinforce"

    def __init__(self, *, name: str = "", region: Any = None, ttl_s: float | None = None, once: bool = False):
        self.name = name or self.kind
        self.roi: NormROI = normalize_region(region)
        self.ttl_s = float(ttl_s) if ttl_s is not None else None
        self.once = bool(once)
        self._armed_at: float | None = None
        self.fired_count = 0
        self.active = True

    def expired(self, now: float) -> bool:
        if not self.active:
            return True
        if self.ttl_s is None:
            return False
        if self._armed_at is None:
            self._armed_at = now
        return (now - self._armed_at) >= self.ttl_s

    def describe(self, now: float) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "polarity": self.polarity,
            "region": roi_to_1000(self.roi),
            "fired": self.fired_count,
        }
        if self.ttl_s is not None:
            rem = self.ttl_s if self._armed_at is None else max(0.0, self.ttl_s - (now - self._armed_at))
            out["ttl_rem_s"] = round(rem, 1)
        return out


class AttentionBoost(AttentionBlock):
    """Post-attention sensitivity multiplier that decays exponentially back to 1.0."""

    kind = "attention_boost"
    polarity = "modulate"

    def __init__(self, *, gain: float = 2.0, half_life_s: float = 15.0, name: str = "attention_boost"):
        super().__init__(name=name)
        self.gain = max(1.0, float(gain))
        self.half_life_s = max(0.5, float(half_life_s))

    def multiplier(self, now: float, last_attention_ts: float) -> float:
        if last_attention_ts <= 0.0:
            return 1.0
        age = max(0.0, now - last_attention_ts)
        return 1.0 + (self.gain - 1.0) * (0.5 ** (age / self.half_life_s))

    def describe(self, now: float) -> dict[str, Any]:
        d = super().describe(now)
        d.update({"gain": self.gain, "half_life_s": self.half_life_s})
        return d


class SuppressRegion(AttentionBlock):
    """Hard mute (`max_rate=None`) or predictive rate-band mute (`max_rate=<float>` change/sec)."""

    kind = "suppress_region"
    polarity = "suppress"

    def __init__(self, region: Any, *, max_rate: float | None = None, ttl_s: float | None = None, name: str = ""):
        super().__init__(name=name or "suppress_region", region=region, ttl_s=ttl_s)
        self.max_rate = float(max_rate) if max_rate is not None else None
        self.last_suppressed = False
        self.last_rate = 0.0

    def active_roi(self, ctx: BlockTickContext) -> NormROI | None:
        if self.max_rate is None:
            self.last_suppressed = True
            return self.roi
        if ctx.prev_gray is None or ctx.dt <= 1e-4:
            self.last_rate = 0.0
            self.last_suppressed = True
            return self.roi
        rate = gray_roi_diff(ctx.prev_gray, ctx.gray, self.roi) / ctx.dt
        self.last_rate = rate
        self.last_suppressed = rate <= self.max_rate
        return self.roi if self.last_suppressed else None

    def describe(self, now: float) -> dict[str, Any]:
        d = super().describe(now)
        d.update({"max_rate": self.max_rate, "suppressed": self.last_suppressed})
        return d


class SuppressWhileText(AttentionBlock):
    """Predictive mute: while `pattern` is present in `region`, suppress visual triggers in `target_region`."""

    kind = "suppress_while_text"
    polarity = "suppress"

    def __init__(
        self,
        pattern: str,
        *,
        region: Any = None,
        target_region: Any = None,
        regex: bool = False,
        ttl_s: float | None = None,
        name: str = "",
    ):
        super().__init__(name=name or f"suppress_while:{pattern}", region=region, ttl_s=ttl_s)
        self.pattern = pattern
        self.target_roi = normalize_region(target_region)
        self.regex = bool(regex)
        if self.regex:
            re.compile(pattern)  # fail fast at configuration time
        self.last_present = False
        self._last_roi_gray: np.ndarray | None = None

    def active_roi(self, ctx: BlockTickContext) -> NormROI | None:
        if ctx.ocr_check is None:
            return self.target_roi if self.last_present else None
        if self._last_roi_gray is None or gray_roi_diff(self._last_roi_gray, ctx.gray, self.roi) >= 0.005:
            reg = None if self.roi == FULL_ROI else roi_to_1000(self.roi)
            hits = ctx.ocr_check(self.pattern, reg, self.regex)
            self.last_present = bool(hits)
            self._last_roi_gray = ctx.gray.copy()
        return self.target_roi if self.last_present else None

    def describe(self, now: float) -> dict[str, Any]:
        d = super().describe(now)
        d.update({"pattern": self.pattern, "target_region": roi_to_1000(self.target_roi), "suppressed": self.last_present})
        return d


class Heartbeat(AttentionBlock):
    """Fixed-interval wake block."""

    kind = "heartbeat"
    polarity = "reinforce"

    def __init__(self, interval_s: float = 30.0, *, name: str = "heartbeat"):
        super().__init__(name=name)
        self.interval_s = max(0.5, float(interval_s))
        self._last_fire: float | None = None

    def check(self, ctx: BlockTickContext) -> BlockTrigger | None:
        if self._last_fire is None:
            self._last_fire = ctx.now
            return None
        if (ctx.now - self._last_fire) >= self.interval_s:
            elapsed = ctx.now - self._last_fire
            self._last_fire = ctx.now
            self.fired_count += 1
            return BlockTrigger(ctx.now, self.name, self.kind, roi_to_1000(self.roi), {"elapsed_s": round(elapsed, 2)})
        return None


class TotalChange(AttentionBlock):
    """Cumulative drift relative to the baseline frame when armed/reset."""

    kind = "total_change"
    polarity = "reinforce"

    def __init__(self, threshold: float = 0.04, *, region: Any = None, once: bool = False, ttl_s: float | None = None, name: str = ""):
        super().__init__(name=name or "total_change", region=region, ttl_s=ttl_s, once=once)
        self.threshold = float(threshold)
        self._baseline: np.ndarray | None = None

    def check(self, ctx: BlockTickContext) -> BlockTrigger | None:
        if self._baseline is None:
            self._baseline = ctx.gray.copy()
            return None
        diff = gray_roi_diff(self._baseline, ctx.gray, self.roi, mask=ctx.suppress_mask)
        eff = self.threshold / max(1.0, ctx.sensitivity)
        if diff >= eff:
            self._baseline = ctx.gray.copy()
            self.fired_count += 1
            if self.once:
                self.active = False
            return BlockTrigger(ctx.now, self.name, self.kind, roi_to_1000(self.roi), {
                "total_diff": round(diff, 4),
                "eff_threshold": round(eff, 4),
            })
        return None


class ChangeRate(AttentionBlock):
    """Frame-to-frame velocity detector (`diff / dt`); detects spikes (`min_rate`) or settle (`max_rate + sustain_s`)."""

    kind = "change_rate"
    polarity = "reinforce"

    def __init__(
        self,
        *,
        region: Any = None,
        min_rate: float | None = 0.03,
        max_rate: float | None = None,
        sustain_s: float = 0.0,
        cooldown_s: float = 1.2,
        once: bool = False,
        ttl_s: float | None = None,
        name: str = "",
    ):
        super().__init__(name=name or "change_rate", region=region, ttl_s=ttl_s, once=once)
        self.min_rate = float(min_rate) if min_rate is not None else None
        self.max_rate = float(max_rate) if max_rate is not None else None
        self.sustain_s = max(0.0, float(sustain_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._cond_since: float | None = None
        self._last_fire: float | None = None
        self.last_rate = 0.0

    def check(self, ctx: BlockTickContext) -> BlockTrigger | None:
        if ctx.prev_gray is None or ctx.dt <= 1e-4:
            return None
        diff = gray_roi_diff(ctx.prev_gray, ctx.gray, self.roi, mask=ctx.suppress_mask)
        rate = diff / ctx.dt
        self.last_rate = rate

        matched = False
        if self.min_rate is not None:
            if rate >= (self.min_rate / max(1.0, ctx.sensitivity)):
                matched = True
        elif self.max_rate is not None:
            if rate <= self.max_rate:
                matched = True

        if not matched:
            self._cond_since = None
            return None
        if self._cond_since is None:
            self._cond_since = ctx.now
        if (ctx.now - self._cond_since) < self.sustain_s:
            return None
        if self._last_fire is not None and (ctx.now - self._last_fire) < self.cooldown_s:
            return None

        self._last_fire = ctx.now
        self._cond_since = None
        self.fired_count += 1
        if self.once:
            self.active = False
        return BlockTrigger(ctx.now, self.name, self.kind, roi_to_1000(self.roi), {
            "rate_per_s": round(rate, 4),
            "diff": round(diff, 4),
        })


class TextAppear(AttentionBlock):
    kind = "text_appear"
    polarity = "reinforce"

    def __init__(self, pattern: str, *, region: Any = None, regex: bool = False, confirm: int = 1, once: bool = True, ttl_s: float | None = None, name: str = ""):
        super().__init__(name=name or f"text_appear:{pattern}", region=region, ttl_s=ttl_s, once=once)
        self.pattern = pattern
        self.regex = bool(regex)
        if self.regex:
            re.compile(pattern)  # fail fast at configuration time
        self.confirm = max(1, int(confirm))
        self._streak = 0
        self._last_roi_gray: np.ndarray | None = None
        self._last_hits: list[dict[str, Any]] = []

    def check(self, ctx: BlockTickContext) -> BlockTrigger | None:
        if ctx.ocr_check is None:
            return None
        if self._last_roi_gray is None or gray_roi_diff(self._last_roi_gray, ctx.gray, self.roi) >= 0.005:
            reg = None if self.roi == FULL_ROI else roi_to_1000(self.roi)
            self._last_hits = ctx.ocr_check(self.pattern, reg, self.regex)
            self._last_roi_gray = ctx.gray.copy()
        if self._last_hits:
            self._streak += 1
        else:
            self._streak = 0
        if self._streak >= self.confirm:
            self._streak = 0
            self.fired_count += 1
            if self.once:
                self.active = False
            top = self._last_hits[0]
            return BlockTrigger(ctx.now, self.name, self.kind, roi_to_1000(self.roi), {
                "pattern": self.pattern,
                "text": top.get("text", ""),
                "center": top.get("center"),
                "box": top.get("box"),
            })
        return None


class TextGone(AttentionBlock):
    kind = "text_gone"
    polarity = "reinforce"

    def __init__(self, pattern: str, *, region: Any = None, regex: bool = False, confirm: int = 2, once: bool = True, ttl_s: float | None = None, name: str = ""):
        super().__init__(name=name or f"text_gone:{pattern}", region=region, ttl_s=ttl_s, once=once)
        self.pattern = pattern
        self.regex = bool(regex)
        if self.regex:
            re.compile(pattern)  # fail fast at configuration time
        self.confirm = max(1, int(confirm))
        self._miss = 0
        self._last_roi_gray: np.ndarray | None = None
        self._last_hits: list[dict[str, Any]] = []

    def check(self, ctx: BlockTickContext) -> BlockTrigger | None:
        if ctx.ocr_check is None:
            return None
        if self._last_roi_gray is None or gray_roi_diff(self._last_roi_gray, ctx.gray, self.roi) >= 0.005:
            reg = None if self.roi == FULL_ROI else roi_to_1000(self.roi)
            self._last_hits = ctx.ocr_check(self.pattern, reg, self.regex)
            self._last_roi_gray = ctx.gray.copy()
        if not self._last_hits:
            self._miss += 1
        else:
            self._miss = 0
        if self._miss >= self.confirm:
            self._miss = 0
            self.fired_count += 1
            if self.once:
                self.active = False
            return BlockTrigger(ctx.now, self.name, self.kind, roi_to_1000(self.roi), {"pattern": self.pattern})
        return None


def make_attention_preset(name: str = "passive") -> list[AttentionBlock]:
    key = (name or "passive").strip().lower()
    if key == "passive":
        # Default desktop mode: adds post-attention sensitivity boost without unsolicited heartbeat wakeups
        return [AttentionBoost(gain=1.6, half_life_s=15.0, name="post_attention_boost")]
    if key == "watchful":
        return [
            ChangeRate(min_rate=0.03, cooldown_s=1.5, name="motion"),
            TotalChange(threshold=0.045, name="drift"),
            AttentionBoost(gain=2.0, half_life_s=15.0, name="post_attention_boost"),
            Heartbeat(interval_s=30.0, name="heartbeat"),
        ]
    if key == "gaming":
        return [
            ChangeRate(min_rate=0.05, cooldown_s=0.8, name="action_motion"),
            AttentionBoost(gain=1.8, half_life_s=8.0, name="post_action_boost"),
            Heartbeat(interval_s=8.0, name="heartbeat"),
        ]
    if key == "quiet":
        return [Heartbeat(interval_s=60.0, name="heartbeat")]
    raise ValueError(f"unknown attention preset {name!r} (expected passive/watchful/gaming/quiet)")


def build_attention_block(spec: dict[str, Any]) -> AttentionBlock:
    kind = str(spec.get("kind") or spec.get("type") or "").strip().lower()
    name = str(spec.get("name") or "")
    region = spec.get("region") or spec.get("roi")
    ttl_s = float(spec["ttl_s"]) if spec.get("ttl_s") is not None else None
    once = bool(spec.get("once", False))

    if kind == "attention_boost":
        return AttentionBoost(
            gain=float(spec.get("gain", 2.0)),
            half_life_s=float(spec.get("half_life_s", spec.get("half_life_sec", 15.0))),
            name=name or "attention_boost",
        )
    if kind == "heartbeat":
        return Heartbeat(interval_s=float(spec.get("interval_s", spec.get("interval_sec", 30.0))), name=name or "heartbeat")
    if kind == "total_change":
        return TotalChange(threshold=float(spec.get("threshold", 0.04)), region=region, once=once, ttl_s=ttl_s, name=name or "total_change")
    if kind == "change_rate":
        return ChangeRate(
            region=region,
            min_rate=float(spec["min_rate"]) if spec.get("min_rate") is not None else None,
            max_rate=float(spec["max_rate"]) if spec.get("max_rate") is not None else None,
            sustain_s=float(spec.get("sustain_s", spec.get("sustain_sec", 0.0))),
            cooldown_s=float(spec.get("cooldown_s", spec.get("cooldown_sec", 1.2))),
            once=once,
            ttl_s=ttl_s,
            name=name or "change_rate",
        )
    if kind == "suppress_region":
        mr = float(spec["max_rate"]) if spec.get("max_rate") is not None else None
        return SuppressRegion(region, max_rate=mr, ttl_s=ttl_s, name=name or "suppress_region")
    if kind == "suppress_while_text":
        pat = str(spec.get("pattern") or spec.get("text") or "").strip()
        if not pat:
            raise ValueError("suppress_while_text requires pattern")
        return SuppressWhileText(
            pat,
            region=region,
            target_region=spec.get("target_region") or spec.get("target_roi"),
            regex=bool(spec.get("regex", False)),
            ttl_s=ttl_s,
            name=name or f"suppress_while:{pat}",
        )
    if kind == "text_appear":
        pat = str(spec.get("pattern") or spec.get("text") or "").strip()
        if not pat:
            raise ValueError("text_appear requires pattern")
        return TextAppear(pat, region=region, regex=bool(spec.get("regex", False)), confirm=int(spec.get("confirm", 1)), once=bool(spec.get("once", True)), ttl_s=ttl_s, name=name or f"text_appear:{pat}")
    if kind == "text_gone":
        pat = str(spec.get("pattern") or spec.get("text") or "").strip()
        if not pat:
            raise ValueError("text_gone requires pattern")
        return TextGone(pat, region=region, regex=bool(spec.get("regex", False)), confirm=int(spec.get("confirm", 2)), once=bool(spec.get("once", True)), ttl_s=ttl_s, name=name or f"text_gone:{pat}")
    raise ValueError(f"unsupported attention block kind={kind!r}")


class AttentionComposition:
    """Mutable, inspectable collection of predictive attention blocks evaluated per collector tick."""

    def __init__(self, preset: str = "passive"):
        self.preset_name = preset
        self.blocks: list[AttentionBlock] = make_attention_preset(preset)
        self.last_attention_ts: float = 0.0
        self.last_error: str = ""
        self._prev_gray: np.ndarray | None = None
        self._prev_ts: float = 0.0

    def note_attention(self, now: float | None = None) -> None:
        self.last_attention_ts = time.monotonic() if now is None else float(now)

    def sensitivity(self, now: float | None = None) -> float:
        t = time.monotonic() if now is None else float(now)
        mult = 1.0
        for b in self.blocks:
            if isinstance(b, AttentionBoost) and not b.expired(t):
                mult = max(mult, b.multiplier(t, self.last_attention_ts))
        return mult

    def configure(
        self,
        *,
        preset: str = "",
        add: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        clear: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        if clear:
            self.blocks.clear()
            self.preset_name = "custom"
        if preset:
            self.blocks = make_attention_preset(preset)
            self.preset_name = preset
        for name in remove or []:
            self.blocks = [b for b in self.blocks if b.name != name]
        for spec in add or []:
            self.blocks.append(build_attention_block(spec))
        return self.status(now=now)

    def step(
        self,
        gray_90x160: np.ndarray,
        now: float,
        *,
        ocr_check: Callable[[str, list[int] | None, bool], list[dict[str, Any]]] | None = None,
    ) -> tuple[list[BlockTrigger], np.ndarray | None, float]:
        """Evaluate all blocks on one frame; returns `(triggers, suppress_mask_90x160, sensitivity)`."""
        self.blocks = [b for b in self.blocks if not b.expired(now)]
        dt = (now - self._prev_ts) if self._prev_gray is not None else 0.0
        sens = self.sensitivity(now)
        ctx = BlockTickContext(
            now=now,
            gray=gray_90x160,
            prev_gray=self._prev_gray,
            dt=dt,
            sensitivity=sens,
            last_attention_ts=self.last_attention_ts,
            ocr_check=ocr_check,
        )

        suppress_mask: np.ndarray | None = None
        suppressors = [b for b in self.blocks if b.polarity == "suppress"]
        if suppressors:
            mask = np.zeros(gray_90x160.shape[:2], dtype=bool)
            any_m = False
            for sup in suppressors:
                try:
                    sroi = sup.active_roi(ctx)  # type: ignore[attr-defined]
                except Exception as exc:
                    self.last_error = f"block {sup.name}: {type(exc).__name__}: {exc}"
                    continue
                if sroi is not None:
                    apply_roi_mask(mask, sroi)
                    any_m = True
            if any_m:
                suppress_mask = mask
                ctx.suppress_mask = mask

        triggers: list[BlockTrigger] = []
        for blk in self.blocks:
            if blk.polarity != "reinforce":
                continue
            try:
                ev = blk.check(ctx)  # type: ignore[attr-defined]
            except Exception as exc:
                self.last_error = f"block {blk.name}: {type(exc).__name__}: {exc}"
                continue
            if ev is not None:
                triggers.append(ev)

        self._prev_gray = gray_90x160.copy()
        self._prev_ts = now
        return triggers, suppress_mask, sens

    def status(self, now: float | None = None) -> dict[str, Any]:
        t = time.monotonic() if now is None else float(now)
        self.blocks = [b for b in self.blocks if not b.expired(t)]
        return {
            "preset": self.preset_name,
            "sensitivity": round(self.sensitivity(t), 2),
            "last_error": self.last_error,
            "blocks": [b.describe(t) for b in self.blocks],
        }
