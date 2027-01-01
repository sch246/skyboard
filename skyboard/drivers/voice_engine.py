# -*- coding: utf-8 -*-
"""
Unified Audio Attention Blocks, Pluggable End-of-Turn (EOT) Predictor,
Offline Wake Word (sherpa-onnx KWS), iPad-Style Voiceprint Verification,
and Native Audio Pass-Through Routing for Skyboard.

Architecture parallel with visual `attention_blocks.py`:
  - Reinforcers: `AudioWakeWordBlock` (e.g. default "哈基米" or any custom phrases),
                 `AudioEnergySpikeBlock` (ambient / speech onset trigger)
  - Suppressors: `AudioVoiceprintGateBlock` (suppresses wake triggers from non-enrolled speakers)
  - Modulators:  `AudioEndOfTurnBlock` (configurable silence debounce + statistical/pluggable EOT),
                 `AudioAttentionBoostBlock` (post-reply follow-up sensitivity window)

Wake words are NOT a special-case config: they are ordinary composable blocks in
`voice.attention_blocks`. Removing or disabling all continuous blocks shuts down the
background microphone stream completely (0% idle CPU).
"""

from __future__ import annotations

import base64
import copy
import ctypes
import io
import json
import math
import os
import re
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from skyboard.drivers.audio_models import (
    SileroVadOnnx,
    SmartTurnV3Onnx,
    discover_silero_vad_path,
    discover_smart_turn_path,
    load_silero_vad,
    load_smart_turn_v3,
)
from skyboard.drivers.media import (
    AdaptiveVadTracker,
    WAVE_FORMAT_PCM,
    WAVE_MAPPER,
    WHDR_DONE,
    _WAVEFORMATEX,
    _WAVEHDR,
    _get_winmm,
)


def _pcm16_rms(pcm16: bytes) -> float:
    if not pcm16:
        return 0.0
    samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(samples * samples))))

# ---------------------------------------------------------------------------
# Pinyin -> sherpa-onnx KWS token helpers (supports arbitrary Chinese phrases)
# ---------------------------------------------------------------------------

# Built-in fallback table for common wake words when `pypinyin` is not installed.
_BUILTIN_PINYIN_TOKENS: dict[str, str] = {
    "哈": "h ā",
    "基": "j ī",
    "米": "m ǐ",
    "天": "t iān",
    "空": "k ōng",
    "板": "b ǎn",
    "小": "x iǎo",
    "猫": "m āo",
    "喵": "m iāo",
    "柚": "y òu",
    "子": "z ǐ",
    "你": "n ǐ",
    "好": "h ǎo",
    "嘿": "h ēi",
    "助": "zh ù",
    "手": "sh ǒu",
    "宝": "b ǎo",
    "贝": "b èi",
    "星": "x īng",
    "辰": "ch én",
    "醒": "x ǐng",
    "来": "l ái",
    "起": "q ǐ",
    "床": "ch uáng",
    "开": "k āi",
    "始": "sh ǐ",
}

_INITIALS = (
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "r", "z", "c", "s", "y", "w",
)


def _split_pinyin_syllable(syllable: str) -> list[str]:
    """Split a tone-marked pinyin syllable like 'hā' or 'zhuāng' into sherpa-onnx wenetspeech tokens."""
    s = syllable.strip().lower()
    if not s:
        return []
    for ini in _INITIALS:
        if s.startswith(ini) and len(s) > len(ini):
            return [ini, s[len(ini):]]
    return [s]


def _load_valid_tokens(tokens_path: Path | None) -> set[str]:
    if tokens_path is None or not tokens_path.exists():
        return set()
    valid: set[str] = set()
    try:
        for ln in tokens_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split()
            if parts:
                valid.add(parts[0])
    except Exception:
        pass
    return valid


def phrase_to_kws_line(
    phrase: str,
    *,
    boost_score: float | None = None,
    threshold: float | None = None,
    tokens_path: Path | None = None,
) -> str:
    """
    Convert a user-configured wake phrase (plain Chinese like '哈基米', or explicit
    sherpa-onnx token line like 'h ā j ī m ǐ @哈基米') into a valid `keywords.txt` line.
    """
    raw = str(phrase or "").strip()
    if not raw:
        return ""

    # Already formatted with explicit @label or space-separated tokens (no CJK outside @label)
    if "@" in raw:
        return raw

    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in raw)
    if not has_cjk:
        # User provided raw token sequence directly (e.g. "h ā j ī m ǐ")
        line = " ".join(raw.split())
        meta: list[str] = []
        if boost_score is not None:
            meta.append(f":{boost_score:.2f}")
        if threshold is not None:
            meta.append(f"#{threshold:.2f}")
        return f"{line} {' '.join(meta)} @{raw}".replace("  ", " ").strip()

    valid_tokens = _load_valid_tokens(tokens_path)
    tokens: list[str] = []

    py_list: list[str] | None = None
    try:
        from pypinyin import Style, pinyin  # type: ignore

        py_list = [item[0] for item in pinyin(raw, style=Style.TONE, errors="ignore") if item and item[0]]
    except Exception:
        py_list = None

    if py_list:
        for syl in py_list:
            parts = _split_pinyin_syllable(syl)
            if valid_tokens and len(parts) == 2 and parts[1] not in valid_tokens and syl in valid_tokens:
                tokens.append(syl)
            else:
                tokens.extend(parts)
    else:
        for ch in raw:
            if ch.isspace():
                continue
            if ch in _BUILTIN_PINYIN_TOKENS:
                tokens.extend(_BUILTIN_PINYIN_TOKENS[ch].split())
            else:
                # Preserve unknown char so caller can see unresolved token rather than silently matching everything
                tokens.append(ch)

    if not tokens:
        return ""
    extras: list[str] = []
    if boost_score is not None:
        extras.append(f":{boost_score:.2f}")
    if threshold is not None:
        extras.append(f"#{threshold:.2f}")
    extras.append(f"@{raw}")
    return " ".join(tokens + extras)


# ---------------------------------------------------------------------------
# Audio Attention Blocks (parallel to skyboard/drivers/attention_blocks.py)
# ---------------------------------------------------------------------------

@dataclass
class AudioChunkInfo:
    ts: float
    pcm16: bytes
    sample_rate: int
    rms: float
    peak: float
    zcr: float
    duration_sec: float


@dataclass
class AudioBlockTrigger:
    ts: float
    block: str
    kind: str
    detail: dict[str, Any] = field(default_factory=dict)


class AudioAttentionBlock:
    kind: str = "audio_block"
    polarity: str = "reinforce"  # "modulate" | "suppress" | "reinforce"

    def __init__(
        self,
        *,
        name: str = "",
        enabled: bool = True,
        ttl_s: float | None = None,
        once: bool = False,
    ):
        self.name = name or self.kind
        self.enabled = bool(enabled)
        self.ttl_s = float(ttl_s) if ttl_s is not None else None
        self.once = bool(once)
        self._armed_at: float | None = None
        self.fired_count: int = 0
        self.active: bool = True

    def expired(self, now: float) -> bool:
        if not self.active:
            return True
        if self.ttl_s is None:
            return False
        if self._armed_at is None:
            self._armed_at = now
        return (now - self._armed_at) >= self.ttl_s

    def to_spec(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": self.kind,
            "name": self.name,
            "enabled": self.enabled,
        }
        if self.ttl_s is not None:
            d["ttl_s"] = self.ttl_s
        if self.once:
            d["once"] = True
        return d

    def describe(self, now: float) -> dict[str, Any]:
        d = self.to_spec()
        d["polarity"] = self.polarity
        d["fired"] = self.fired_count
        if self.ttl_s is not None:
            rem = self.ttl_s if self._armed_at is None else max(0.0, self.ttl_s - (now - self._armed_at))
            d["ttl_rem_s"] = round(rem, 1)
        return d


class AudioWakeWordBlock(AudioAttentionBlock):
    """Keyword-spotting block supporting wake, barge-in interrupt, and early stop-listening actions."""

    kind = "audio_wake_word"
    polarity = "reinforce"

    def __init__(
        self,
        phrases: list[str] | None = None,
        *,
        action: str = "wake",  # "wake" | "interrupt" | "stop"
        enabled: bool = True,
        cooldown_s: float = 1.8,
        boost_score: float = 1.5,
        threshold: float = 0.25,
        require_voiceprint: bool | None = None,
        ttl_s: float | None = None,
        once: bool = False,
        name: str = "wake_word",
    ):
        super().__init__(name=name, enabled=enabled, ttl_s=ttl_s, once=once)
        clean = [str(p).strip() for p in (phrases if phrases is not None else ["哈基米"]) if str(p).strip()]
        self.phrases: list[str] = clean
        act = str(action or "wake").strip().lower()
        self.action: str = act if act in ("wake", "interrupt", "stop") else "wake"
        self.cooldown_s = max(0.2, float(cooldown_s))
        self.boost_score = float(boost_score)
        self.threshold = max(0.05, min(0.99, float(threshold)))
        self.require_voiceprint: bool | None = None if require_voiceprint is None else bool(require_voiceprint)
        self._last_fire: float = 0.0

    def can_fire(self, now: float) -> bool:
        return self.enabled and self.active and bool(self.phrases) and (now - self._last_fire) >= self.cooldown_s

    def record_fire(self, now: float, keyword: str, extra: dict[str, Any] | None = None) -> AudioBlockTrigger:
        self._last_fire = now
        self.fired_count += 1
        if self.once:
            self.active = False
        detail = {"keyword": keyword, "action": self.action, "phrases": list(self.phrases)}
        if extra:
            detail.update(extra)
        return AudioBlockTrigger(ts=now, block=self.name, kind=self.kind, detail=detail)

    def to_spec(self) -> dict[str, Any]:
        d = super().to_spec()
        d.update(
            {
                "phrases": list(self.phrases),
                "action": self.action,
                "cooldown_s": self.cooldown_s,
                "boost_score": self.boost_score,
                "threshold": self.threshold,
            }
        )
        if self.require_voiceprint is not None:
            d["require_voiceprint"] = self.require_voiceprint
        return d


class AudioVoiceprintGateBlock(AudioAttentionBlock):
    """Inhibitory gate block: suppresses wake-word triggers from non-enrolled speakers (iPad-style)."""

    kind = "audio_voiceprint_gate"
    polarity = "suppress"

    def __init__(
        self,
        *,
        enabled: bool = False,
        threshold: float = 0.58,
        require_enrolled: bool = False,
        name: str = "voiceprint_gate",
    ):
        super().__init__(name=name, enabled=enabled)
        self.threshold = max(0.10, min(0.98, float(threshold)))
        self.require_enrolled = bool(require_enrolled)
        self.last_score: float | None = None
        self.last_passed: bool | None = None
        self.rejected_count: int = 0

    def evaluate_score(self, score: float | None, *, has_enrolled: bool, sensitivity: float = 1.0) -> tuple[bool, str]:
        if not self.enabled:
            self.last_passed = True
            return True, "gate_disabled"
        if not has_enrolled:
            if self.require_enrolled:
                self.last_passed = False
                self.rejected_count += 1
                return False, "no_voiceprint_enrolled"
            self.last_passed = True
            return True, "no_voiceprint_passthrough"
        if score is None:
            # Extractor unavailable -> fail open unless strict
            if self.require_enrolled:
                self.last_passed = False
                self.rejected_count += 1
                return False, "extractor_unavailable"
            self.last_passed = True
            return True, "extractor_unavailable_passthrough"
        # Post-attention boost gently relaxes threshold by up to 0.05
        eff_thresh = max(0.25, self.threshold - min(0.05, max(0.0, (sensitivity - 1.0) * 0.04)))
        self.last_score = float(score)
        passed = float(score) >= eff_thresh
        self.last_passed = passed
        if not passed:
            self.rejected_count += 1
            return False, f"voiceprint_mismatch({score:.2f}<{eff_thresh:.2f})"
        return True, f"voiceprint_ok({score:.2f}>={eff_thresh:.2f})"

    def to_spec(self) -> dict[str, Any]:
        d = super().to_spec()
        d.update(
            {
                "threshold": self.threshold,
                "require_enrolled": self.require_enrolled,
            }
        )
        return d

    def describe(self, now: float) -> dict[str, Any]:
        d = super().describe(now)
        d.update(
            {
                "last_score": round(self.last_score, 3) if self.last_score is not None else None,
                "last_passed": self.last_passed,
                "rejected": self.rejected_count,
            }
        )
        return d


class AudioEndOfTurnBlock(AudioAttentionBlock):
    """Modulator block controlling utterance silence debounce, dynamic VAD & EOT prediction."""

    kind = "audio_end_of_turn"
    polarity = "modulate"

    def __init__(
        self,
        *,
        enabled: bool = True,
        silence_debounce_sec: float = 0.8,
        min_speech_sec: float = 0.25,
        vad_threshold: float = 0.012,
        dynamic_vad: bool = True,
        vad_snr_ratio: float = 2.4,
        wake_only_timeout_sec: float = 2.0,
        adaptive: bool = True,
        max_record_sec: float | None = None,
        no_speech_timeout_sec: float | None = None,
        continue_on_rising_energy: bool = True,
        ttl_s: float | None = None,
        once: bool = False,
        name: str = "end_of_turn",
    ):
        super().__init__(name=name, enabled=enabled, ttl_s=ttl_s, once=once)
        self.silence_debounce_sec = max(0.25, min(5.0, float(silence_debounce_sec)))
        self.min_speech_sec = max(0.08, min(3.0, float(min_speech_sec)))
        self.vad_threshold = max(0.001, min(0.5, float(vad_threshold)))
        self.dynamic_vad = bool(dynamic_vad)
        self.vad_snr_ratio = max(1.4, min(6.0, float(vad_snr_ratio)))
        self.wake_only_timeout_sec = max(0.8, min(10.0, float(wake_only_timeout_sec)))
        self.adaptive = bool(adaptive)
        self.max_record_sec = None if max_record_sec is None else max(2.0, min(120.0, float(max_record_sec)))
        self.no_speech_timeout_sec = (
            None if no_speech_timeout_sec is None else max(1.5, min(30.0, float(no_speech_timeout_sec)))
        )
        self.continue_on_rising_energy = bool(continue_on_rising_energy)

    def to_spec(self) -> dict[str, Any]:
        d = super().to_spec()
        d.update(
            {
                "silence_debounce_sec": self.silence_debounce_sec,
                "min_speech_sec": self.min_speech_sec,
                "vad_threshold": self.vad_threshold,
                "dynamic_vad": self.dynamic_vad,
                "vad_snr_ratio": self.vad_snr_ratio,
                "wake_only_timeout_sec": self.wake_only_timeout_sec,
                "adaptive": self.adaptive,
                "continue_on_rising_energy": self.continue_on_rising_energy,
            }
        )
        if self.max_record_sec is not None:
            d["max_record_sec"] = self.max_record_sec
        if self.no_speech_timeout_sec is not None:
            d["no_speech_timeout_sec"] = self.no_speech_timeout_sec
        return d


class AudioSuppressBlock(AudioAttentionBlock):
    """Inhibitory block that temporarily suppresses passive wake/followup/energy triggers."""

    kind = "audio_suppress"
    polarity = "suppress"

    def __init__(
        self,
        *,
        enabled: bool = True,
        allow_interrupt: bool = True,
        reason: str = "",
        ttl_s: float | None = None,
        once: bool = False,
        name: str = "audio_suppress",
    ):
        super().__init__(name=name, enabled=enabled, ttl_s=ttl_s, once=once)
        self.allow_interrupt = bool(allow_interrupt)
        self.reason = str(reason or "").strip()

    def to_spec(self) -> dict[str, Any]:
        d = super().to_spec()
        d.update({"allow_interrupt": self.allow_interrupt, "reason": self.reason})
        return d


class AudioAttentionBoostBlock(AudioAttentionBlock):
    """Post-reply attention sensitivity boost with exponential decay (audio sibling of AttentionBoost)."""

    kind = "audio_attention_boost"
    polarity = "modulate"

    def __init__(
        self,
        *,
        enabled: bool = False,
        gain: float = 1.6,
        half_life_s: float = 12.0,
        allow_followup_without_wake: bool = False,
        ttl_s: float | None = None,
        once: bool = False,
        name: str = "audio_attention_boost",
    ):
        super().__init__(name=name, enabled=enabled, ttl_s=ttl_s, once=once)
        self.gain = max(1.0, float(gain))
        self.half_life_s = max(0.5, float(half_life_s))
        self.allow_followup_without_wake = bool(allow_followup_without_wake)

    def multiplier(self, now: float, last_attention_ts: float) -> float:
        if not self.enabled or last_attention_ts <= 0.0:
            return 1.0
        age = max(0.0, now - last_attention_ts)
        return 1.0 + (self.gain - 1.0) * (0.5 ** (age / self.half_life_s))

    def in_followup_window(self, now: float, last_attention_ts: float) -> bool:
        if not self.enabled or not self.allow_followup_without_wake or last_attention_ts <= 0.0:
            return False
        return (now - last_attention_ts) <= self.half_life_s

    def to_spec(self) -> dict[str, Any]:
        d = super().to_spec()
        d.update(
            {
                "gain": self.gain,
                "half_life_s": self.half_life_s,
                "allow_followup_without_wake": self.allow_followup_without_wake,
            }
        )
        return d


class AudioEnergySpikeBlock(AudioAttentionBlock):
    """Audio RMS onset reinforcer (audio sibling of visual ChangeRate)."""

    kind = "audio_energy_spike"
    polarity = "reinforce"

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_rms: float = 0.025,
        sustain_s: float = 0.25,
        cooldown_s: float = 3.0,
        ttl_s: float | None = None,
        once: bool = False,
        name: str = "audio_energy_spike",
    ):
        super().__init__(name=name, enabled=enabled, ttl_s=ttl_s, once=once)
        self.min_rms = max(0.002, min(0.8, float(min_rms)))
        self.sustain_s = max(0.0, float(sustain_s))
        self.cooldown_s = max(0.2, float(cooldown_s))
        self._above_since: float | None = None
        self._last_fire: float = 0.0

    def check(self, chunk: AudioChunkInfo, sensitivity: float = 1.0) -> AudioBlockTrigger | None:
        if not self.enabled or not self.active:
            return None
        eff = self.min_rms / max(1.0, sensitivity)
        if chunk.rms < eff:
            self._above_since = None
            return None
        if self._above_since is None:
            self._above_since = chunk.ts
        if (chunk.ts - self._above_since) < self.sustain_s:
            return None
        if (chunk.ts - self._last_fire) < self.cooldown_s:
            return None
        self._last_fire = chunk.ts
        self._above_since = None
        self.fired_count += 1
        if self.once:
            self.active = False
        return AudioBlockTrigger(
            ts=chunk.ts,
            block=self.name,
            kind=self.kind,
            detail={"rms": round(chunk.rms, 4), "eff_min_rms": round(eff, 4)},
        )

    def to_spec(self) -> dict[str, Any]:
        d = super().to_spec()
        d.update({"min_rms": self.min_rms, "sustain_s": self.sustain_s, "cooldown_s": self.cooldown_s})
        return d


def build_audio_attention_block(spec: dict[str, Any]) -> AudioAttentionBlock:
    kind = str(spec.get("kind") or spec.get("type") or "").strip().lower()
    name = str(spec.get("name") or "")
    enabled = bool(spec.get("enabled", True))
    ttl_s = float(spec["ttl_s"]) if spec.get("ttl_s") is not None else None
    once = bool(spec.get("once", False))

    if kind in ("audio_wake_word", "wake_word", "audio_barge_in", "barge_in", "interrupt_word", "stop_word"):
        phrases = spec.get("phrases")
        if isinstance(phrases, str):
            phrases = [x.strip() for x in re.split(r"[,，;\n]+", phrases) if x.strip()]
        default_action = (
            "interrupt"
            if kind in ("audio_barge_in", "barge_in", "interrupt_word")
            else ("stop" if kind == "stop_word" else "wake")
        )
        action = str(spec.get("action") or default_action).strip().lower()
        req_vp = spec.get("require_voiceprint")
        return AudioWakeWordBlock(
            phrases=list(phrases) if isinstance(phrases, list) else (["停", "等等"] if action == "interrupt" else ["哈基米"]),
            action=action,
            enabled=enabled,
            cooldown_s=float(spec.get("cooldown_s", 1.2 if action in ("interrupt", "stop") else 1.8)),
            boost_score=float(spec.get("boost_score", 1.5)),
            threshold=float(spec.get("threshold", 0.25)),
            require_voiceprint=None if req_vp is None else bool(req_vp),
            ttl_s=ttl_s,
            once=once,
            name=name or (f"wake_{action}" if action != "wake" else "wake_word"),
        )
    if kind in ("audio_voiceprint_gate", "voiceprint_gate"):
        return AudioVoiceprintGateBlock(
            enabled=enabled,
            threshold=float(spec.get("threshold", 0.58)),
            require_enrolled=bool(spec.get("require_enrolled", False)),
            name=name or "voiceprint_gate",
        )
    if kind in ("audio_end_of_turn", "end_of_turn"):
        return AudioEndOfTurnBlock(
            enabled=enabled,
            silence_debounce_sec=float(spec.get("silence_debounce_sec", 0.8)),
            min_speech_sec=float(spec.get("min_speech_sec", 0.25)),
            vad_threshold=float(spec.get("vad_threshold", 0.012)),
            dynamic_vad=bool(spec.get("dynamic_vad", True)),
            vad_snr_ratio=float(spec.get("vad_snr_ratio", 2.4)),
            wake_only_timeout_sec=float(spec.get("wake_only_timeout_sec", 2.0)),
            adaptive=bool(spec.get("adaptive", True)),
            max_record_sec=float(spec["max_record_sec"]) if spec.get("max_record_sec") is not None else None,
            no_speech_timeout_sec=(
                float(spec["no_speech_timeout_sec"]) if spec.get("no_speech_timeout_sec") is not None else None
            ),
            continue_on_rising_energy=bool(spec.get("continue_on_rising_energy", True)),
            ttl_s=ttl_s,
            once=once,
            name=name or "end_of_turn",
        )
    if kind in ("audio_attention_boost",):
        return AudioAttentionBoostBlock(
            enabled=enabled,
            gain=float(spec.get("gain", 1.6)),
            half_life_s=float(spec.get("half_life_s", spec.get("half_life_sec", 12.0))),
            allow_followup_without_wake=bool(spec.get("allow_followup_without_wake", False)),
            ttl_s=ttl_s,
            once=once,
            name=name or "audio_attention_boost",
        )
    if kind in ("audio_energy_spike", "energy_spike"):
        return AudioEnergySpikeBlock(
            enabled=enabled,
            min_rms=float(spec.get("min_rms", 0.025)),
            sustain_s=float(spec.get("sustain_s", 0.25)),
            cooldown_s=float(spec.get("cooldown_s", 3.0)),
            ttl_s=ttl_s,
            once=once,
            name=name or "audio_energy_spike",
        )
    if kind in ("audio_suppress", "suppress_audio"):
        return AudioSuppressBlock(
            enabled=enabled,
            allow_interrupt=bool(spec.get("allow_interrupt", True)),
            reason=str(spec.get("reason") or ""),
            ttl_s=ttl_s,
            once=once,
            name=name or "audio_suppress",
        )
    raise ValueError(f"unknown audio attention block kind {kind!r}")


def make_audio_attention_preset(name: str = "wake_default") -> list[AudioAttentionBlock]:
    key = (name or "wake_default").strip().lower()
    if key == "wake_default":
        return [
            AudioWakeWordBlock(phrases=["哈基米"], enabled=True, name="wake_word"),
            AudioVoiceprintGateBlock(enabled=False, threshold=0.58, name="voiceprint_gate"),
            AudioEndOfTurnBlock(enabled=True, silence_debounce_sec=0.8, min_speech_sec=0.25, vad_threshold=0.012),
            AudioAttentionBoostBlock(enabled=False, gain=1.6, half_life_s=10.0, allow_followup_without_wake=False),
        ]
    if key == "wake_with_followup":
        return [
            AudioWakeWordBlock(phrases=["哈基米"], enabled=True, name="wake_word"),
            AudioVoiceprintGateBlock(enabled=False, threshold=0.58, name="voiceprint_gate"),
            AudioEndOfTurnBlock(enabled=True, silence_debounce_sec=0.8, min_speech_sec=0.25, vad_threshold=0.012),
            AudioAttentionBoostBlock(enabled=True, gain=1.6, half_life_s=12.0, allow_followup_without_wake=True),
        ]
    if key == "dictation_relaxed":
        return [
            AudioWakeWordBlock(phrases=["哈基米"], enabled=True, name="wake_word"),
            AudioVoiceprintGateBlock(enabled=False, threshold=0.58, name="voiceprint_gate"),
            AudioEndOfTurnBlock(
                enabled=True,
                silence_debounce_sec=1.8,
                min_speech_sec=0.25,
                vad_threshold=0.011,
                max_record_sec=60.0,
                no_speech_timeout_sec=8.0,
            ),
            AudioAttentionBoostBlock(enabled=True, gain=1.5, half_life_s=18.0, allow_followup_without_wake=True),
        ]
    if key == "manual_only":
        return [
            AudioWakeWordBlock(phrases=["哈基米"], enabled=False, name="wake_word"),
            AudioVoiceprintGateBlock(enabled=False, threshold=0.58, name="voiceprint_gate"),
            AudioEndOfTurnBlock(enabled=True, silence_debounce_sec=0.8, min_speech_sec=0.25, vad_threshold=0.012),
        ]
    raise ValueError(
        f"unknown audio attention preset {name!r} (expected wake_default/wake_with_followup/dictation_relaxed/manual_only)"
    )


def default_audio_attention_specs() -> list[dict[str, Any]]:
    return [b.to_spec() for b in make_audio_attention_preset("wake_default")]


# ---------------------------------------------------------------------------
# Pluggable End-of-Turn (EOT) Predictor + Barge-in Telemetry
# ---------------------------------------------------------------------------

@dataclass
class EotDecision:
    should_commit: bool
    effective_debounce_sec: float
    trailing_silence_sec: float
    speech_sec: float
    reason: str
    features: dict[str, float] = field(default_factory=dict)


class StatisticalEotPredictor:
    """
    Lightweight statistical End-of-Turn predictor with clean plug-in interface so a tiny
    neural EOT model (e.g. 0.6B/ONNX Smart-Turn) can drop in later without changing callers.

    Tracks trailing silence, utterance length, RMS decay slope, and learns an optional gentle
    personal bias from logged user barge-in events (`record_barge_in`).
    """

    def __init__(self, stats_path: Path | None = None, *, log_enabled: bool = True):
        self.stats_path = stats_path
        self.log_enabled = bool(log_enabled)
        self._lock = threading.Lock()
        self._barge_in_bias_sec: float = 0.0  # nudges debounce slightly up if user often continues right after commit
        self._commits_logged: int = 0
        self._barge_ins_logged: int = 0
        self._load_recent_bias()

    def _load_recent_bias(self) -> None:
        if not self.stats_path or not self.stats_path.exists():
            return
        try:
            lines = self.stats_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-80:]
            commits = 0
            barges = 0
            for ln in lines:
                obj = json.loads(ln)
                ev = obj.get("event")
                if ev == "eot_commit":
                    commits += 1
                elif ev == "barge_in":
                    barges += 1
            self._commits_logged = commits
            self._barge_ins_logged = barges
            if commits >= 5:
                rate = barges / max(1, commits)
                # Gentle bounded adjustment: +0.0s .. +0.35s if frequent premature cutoffs
                self._barge_in_bias_sec = round(min(0.35, max(0.0, (rate - 0.15) * 0.8)), 3)
        except Exception:
            pass

    def evaluate(
        self,
        *,
        speech_sec: float,
        trailing_silence_sec: float,
        total_sec: float,
        recent_rms: list[float],
        block: AudioEndOfTurnBlock,
        max_record_sec: float = 30.0,
        is_wake_source: bool = False,
        eff_vad_threshold: float | None = None,
        smart_turn_prob: float | None = None,
    ) -> EotDecision:
        base = block.silence_debounce_sec
        eff = base
        slope = 0.0
        if len(recent_rms) >= 4:
            first_half = sum(recent_rms[-4:-2]) / 2.0
            second_half = sum(recent_rms[-2:]) / 2.0
            slope = second_half - first_half

        if block.adaptive:
            # Very short utterances ("打开", "停") settle slightly faster; longer multi-clause
            # thoughts get a small breathing cushion + learned personal barge-in bias.
            if speech_sec < 0.9:
                eff = max(0.35, base * 0.88)
            elif speech_sec > 3.5:
                eff = min(4.5, base * 1.15)
            eff = min(5.0, eff + self._barge_in_bias_sec)
        ref_vad = float(eff_vad_threshold) if eff_vad_threshold is not None else block.vad_threshold
        if block.continue_on_rising_energy and slope > (ref_vad * 0.25):
            # User energy is trending back up (mid-thought breath / restarting clause) -> hold slightly longer
            eff = min(5.5, eff + 0.25)

        if smart_turn_prob is not None:
            p_st = max(0.0, min(1.0, float(smart_turn_prob)))
            if p_st >= 0.65:
                # High semantic/prosodic completion confidence -> crisp early commit
                eff = min(eff, max(0.30, base * 0.45))
            elif p_st <= 0.30:
                # Speaker paused mid-thought -> wait patiently before cutting off
                eff = max(eff, min(3.2, base + 0.65))

        feats = {
            "speech_sec": round(speech_sec, 3),
            "trailing_silence_sec": round(trailing_silence_sec, 3),
            "total_sec": round(total_sec, 3),
            "rms_slope": round(slope, 5),
            "barge_in_bias_sec": round(self._barge_in_bias_sec, 3),
            "eff_vad_threshold": round(ref_vad, 5),
        }
        if smart_turn_prob is not None:
            feats["smart_turn_prob"] = round(float(smart_turn_prob), 4)

        eff_max_rec = block.max_record_sec if block.max_record_sec is not None else max_record_sec
        eff_no_speech = (
            block.no_speech_timeout_sec if block.no_speech_timeout_sec is not None else max(3.5, eff * 4.0)
        )

        if total_sec >= eff_max_rec:
            return EotDecision(True, eff, trailing_silence_sec, speech_sec, "max_duration", feats)
        if speech_sec >= block.min_speech_sec and trailing_silence_sec >= eff:
            return EotDecision(True, eff, trailing_silence_sec, speech_sec, "silence_debounce", feats)
        # Bare wake-word ("哈基米" followed by silence): respond promptly without forcing follow-up speech!
        if (
            is_wake_source
            and speech_sec < block.min_speech_sec
            and total_sec >= block.wake_only_timeout_sec
            and (speech_sec <= 0.0 or trailing_silence_sec >= 0.45)
        ):
            return EotDecision(True, eff, trailing_silence_sec, speech_sec, "wake_only", feats)
        # Prevent dead-zone hang when 0 < speech_sec < min_speech_sec (e.g. a brief click/breath)
        if (
            speech_sec < block.min_speech_sec
            and total_sec >= eff_no_speech
            and (speech_sec <= 0.0 or trailing_silence_sec >= eff)
        ):
            return EotDecision(True, eff, trailing_silence_sec, speech_sec, "no_speech_timeout", feats)
        return EotDecision(False, eff, trailing_silence_sec, speech_sec, "listening", feats)

    def _append_log(self, row: dict[str, Any]) -> None:
        if not self.log_enabled or not self.stats_path:
            return
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with self.stats_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def record_commit(self, decision: EotDecision, *, trigger_source: str, text_len: int) -> None:
        with self._lock:
            self._commits_logged += 1
        self._append_log(
            {
                "ts": round(time.time(), 3),
                "event": "eot_commit",
                "source": trigger_source,
                "reason": decision.reason,
                "text_len": int(text_len),
                **decision.features,
            }
        )

    def record_barge_in(self, gap_sec: float, *, trigger_source: str) -> None:
        with self._lock:
            self._barge_ins_logged += 1
            if self._commits_logged >= 3:
                rate = self._barge_ins_logged / max(1, self._commits_logged)
                self._barge_in_bias_sec = round(min(0.35, max(0.0, (rate - 0.15) * 0.8)), 3)
        self._append_log(
            {
                "ts": round(time.time(), 3),
                "event": "barge_in",
                "source": trigger_source,
                "gap_sec": round(gap_sec, 3),
                "barge_in_bias_sec": self._barge_in_bias_sec,
            }
        )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "commits": self._commits_logged,
                "barge_ins": self._barge_ins_logged,
                "barge_in_bias_sec": self._barge_in_bias_sec,
            }


# ---------------------------------------------------------------------------
# End-to-End Voice Pipeline Waterfall Telemetry (`state/voice_latency.jsonl`)
# ---------------------------------------------------------------------------

class VoiceLatencyRecorder:
    """
    Aligned per-turn voice latency & microphone RMS waterfall recorder.
    Captures: EOT trailing silence -> ASR -> screen prep -> LLM rounds -> TTS synth -> first visual / first audio (TTFA).
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._active_gen: int = -1
        self._active_trace: dict[str, Any] | None = None
        self._last_flushed_trace: dict[str, Any] | None = None

    def begin_utterance(self, utt: VoiceUtterance, *, asr_ms: int, asr_ok: bool, asr_text: str, asr_error: str = "") -> dict[str, Any]:
        commit_m = utt.commit_mono if utt.commit_mono > 0 else time.monotonic()
        sp_end_m = utt.speech_end_mono if utt.speech_end_mono > 0 else commit_m
        eot_wait_ms = max(0, int(round((commit_m - sp_end_m) * 1000)))
        stats = dict(utt.audio_stats or {})
        return {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": utt.source,
            "stop_reason": utt.stop_reason,
            "wake_keyword": utt.wake_keyword,
            "device": str(stats.get("device") or "default"),
            "duration_sec": float(utt.duration_sec),
            "speech_sec": float(utt.speech_sec),
            "eot_wait_ms": eot_wait_ms,
            "vad": {
                "dynamic": bool(stats.get("dynamic_vad", True)),
                "noise_floor_rms": float(stats.get("noise_floor_rms", 0.0)),
                "effective_threshold": float(stats.get("effective_vad_threshold", 0.0)),
                "rms_p10": float(stats.get("rms_p10", 0.0)),
                "rms_p50": float(stats.get("rms_p50", 0.0)),
                "rms_p90": float(stats.get("rms_p90", 0.0)),
                "rms_max": float(stats.get("rms_max", 0.0)),
                "trailing_silence_sec": float(stats.get("trailing_silence_sec", 0.0)),
                "effective_debounce_sec": float(stats.get("effective_debounce_sec", 0.0)),
            },
            "asr_ms": int(asr_ms),
            "asr_ok": bool(asr_ok),
            "asr_text_len": len((asr_text or "").strip()),
            "asr_error": str(asr_error or "")[:160],
            "screen_prep_ms": 0,
            "llm_total_ms": 0,
            "rounds": 0,
            "round_timings": [],
            "tools_used": [],
            "tts_calls": [],
            "tts_total_synth_ms": 0,
            "first_visual_ms": None,
            "first_audio_ms": None,
            "turn_total_ms": None,
            "ok": True,
            "error": "",
            "_speech_end_mono": sp_end_m,
            "_commit_mono": commit_m,
            "_flushed": False,
        }

    def bind_active_turn(self, gen: int, trace: dict[str, Any] | None) -> None:
        with self._lock:
            self._active_gen = int(gen)
            self._active_trace = trace

    def record_tts_call(self, metric: dict[str, Any]) -> None:
        update_row: dict[str, Any] | None = None
        with self._lock:
            tr = self._active_trace
            already_flushed = False
            if tr is None or tr.get("_flushed"):
                # Streaming async speak() can finish chunk 1 shortly AFTER the visual turn flushed!
                # Backfill first_audio_ms / tts_calls onto the just-flushed trace if within 20s.
                lf = self._last_flushed_trace
                if lf is not None and (time.monotonic() - float(lf.get("_flushed_mono") or 0.0)) <= 20.0:
                    tr = lf
                    already_flushed = True
                else:
                    return
            sp_end_m = float(tr.get("_speech_end_mono") or 0.0)
            play_m = float(metric.get("play_start_mono") or time.monotonic())
            offset_ms = max(0, int(round((play_m - sp_end_m) * 1000))) if sp_end_m > 0 else 0
            synth_ms = int(metric.get("synth_ms") or 0)
            entry: dict[str, Any] = {
                "text_len": int(metric.get("text_len") or 0),
                "backend": str(metric.get("backend") or ""),
                "synth_ms": synth_ms,
                "audio_dur_sec": round(float(metric.get("audio_dur_sec") or 0.0), 3),
                "offset_from_speech_end_ms": offset_ms,
            }
            if metric.get("streaming"):
                entry["streaming"] = True
                entry["chunk_index"] = int(metric.get("chunk_index") or 0)
                entry["chunks_total"] = int(metric.get("chunks_total") or 1)
            tr["tts_calls"].append(entry)
            tr["tts_total_synth_ms"] = int(tr.get("tts_total_synth_ms") or 0) + synth_ms
            if tr.get("first_audio_ms") is None and metric.get("played", True):
                tr["first_audio_ms"] = offset_ms
            if already_flushed:
                update_row = {k: v for k, v in tr.items() if not k.startswith("_")}
        if update_row is not None:
            self._replace_last_row(update_row)

    def finish_turn(
        self,
        trace: dict[str, Any] | None,
        *,
        provider: str = "",
        model: str = "",
        screen_prep_ms: int = 0,
        llm_total_ms: int = 0,
        rounds: int = 0,
        round_timings: list[dict[str, Any]] | None = None,
        tools_used: list[str] | None = None,
        ok: bool = True,
        error: str = "",
    ) -> dict[str, Any] | None:
        if trace is None:
            return None
        now_m = time.monotonic()
        with self._lock:
            if trace.get("_flushed"):
                return None
            trace["_flushed"] = True
            trace["_flushed_mono"] = now_m
            sp_end_m = float(trace.get("_speech_end_mono") or now_m)
            total_ms = max(0, int(round((now_m - sp_end_m) * 1000)))
            trace["provider"] = provider
            trace["model"] = model
            trace["screen_prep_ms"] = int(screen_prep_ms)
            trace["llm_total_ms"] = int(llm_total_ms)
            trace["rounds"] = int(rounds)
            trace["round_timings"] = list(round_timings or [])
            trace["tools_used"] = list(tools_used or [])
            trace["first_visual_ms"] = total_ms if ok else None
            trace["turn_total_ms"] = total_ms
            trace["ok"] = bool(ok)
            trace["error"] = str(error or "")[:240]
            clean = {k: v for k, v in trace.items() if not k.startswith("_")}
            if self._active_trace is trace:
                self._active_trace = None
            self._last_flushed_trace = trace
        self._append(clean)
        return clean

    def _replace_last_row(self, row: dict[str, Any]) -> None:
        try:
            with self._lock:
                if not self.path.exists():
                    return
                lines = self.path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if not lines:
                    return
                lines[-1] = json.dumps(row, ensure_ascii=False)
                self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass

    def _append(self, row: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def load_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8", errors="ignore").splitlines()[-max(1, int(limit)) :]
            out: list[dict[str, Any]] = []
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        out.append(obj)
                except Exception:
                    continue
            return out
        except Exception:
            return []

    def summarize(self, limit: int = 15) -> dict[str, Any]:
        rows = self.load_recent(limit=limit)
        if not rows:
            return {"count": 0, "metrics": {}, "latest": None}

        def _agg(vals: list[float]) -> dict[str, int]:
            if not vals:
                return {}
            s = sorted(vals)
            n = len(s)
            return {
                "n": n,
                "avg": int(round(sum(s) / n)),
                "p50": int(round(s[min(n - 1, int(n * 0.50))])),
                "p90": int(round(s[min(n - 1, int(n * 0.90))])),
            }

        def _collect(key: str, *, nonzero_only: bool = False) -> list[float]:
            out: list[float] = []
            for r in rows:
                v = r.get(key)
                if isinstance(v, (int, float)):
                    if nonzero_only and v <= 0:
                        continue
                    out.append(float(v))
            return out

        metrics = {
            "eot_wait_ms": _agg(_collect("eot_wait_ms")),
            "asr_ms": _agg(_collect("asr_ms", nonzero_only=True)),
            "screen_prep_ms": _agg(_collect("screen_prep_ms", nonzero_only=True)),
            "llm_total_ms": _agg(_collect("llm_total_ms", nonzero_only=True)),
            "tts_synth_ms": _agg(_collect("tts_total_synth_ms", nonzero_only=True)),
            "first_visual_ms": _agg(_collect("first_visual_ms")),
            "first_audio_ms": _agg(_collect("first_audio_ms")),
        }
        floors = [float((r.get("vad") or {}).get("noise_floor_rms") or 0.0) for r in rows if isinstance(r.get("vad"), dict)]
        peaks = [float((r.get("vad") or {}).get("rms_max") or 0.0) for r in rows if isinstance(r.get("vad"), dict)]
        return {
            "count": len(rows),
            "metrics": metrics,
            "avg_noise_floor_rms": round(sum(floors) / len(floors), 5) if floors else 0.0,
            "avg_rms_max": round(sum(peaks) / len(peaks), 5) if peaks else 0.0,
            "latest": rows[-1],
        }


# ---------------------------------------------------------------------------
# iPad-Style Voiceprint Store (multi-sample L2-normalized embeddings)
# ---------------------------------------------------------------------------

def _l2_normalize(vec: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def cosine_similarity(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = _l2_normalize(a)
    vb = _l2_normalize(b)
    if va.size == 0 or va.size != vb.size:
        return 0.0
    return float(np.clip(np.dot(va, vb), -1.0, 1.0))


class VoiceprintStore:
    """Persists multi-sample owner voiceprint embeddings (`state/voiceprint.json`)."""

    RECOMMENDED_SAMPLES = 3
    MAX_SAMPLES = 8

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._samples: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._samples = []
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            raw = data.get("samples") if isinstance(data, dict) else []
            valid: list[dict[str, Any]] = []
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and isinstance(item.get("embedding"), list) and item["embedding"]:
                        valid.append(item)
            self._samples = valid[: self.MAX_SAMPLES]
        except Exception:
            self._samples = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": round(time.time(), 3),
            "samples": self._samples,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples)

    @property
    def is_enrolled(self) -> bool:
        with self._lock:
            return len(self._samples) > 0

    def add_sample(
        self,
        embedding: list[float] | np.ndarray,
        *,
        duration_sec: float = 0.0,
        rms: float = 0.0,
        label: str = "",
    ) -> dict[str, Any]:
        vec = _l2_normalize(embedding)
        if vec.size < 8:
            raise ValueError("Invalid speaker embedding dimension")
        with self._lock:
            consistency = 1.0
            if self._samples:
                sims = [cosine_similarity(vec, s["embedding"]) for s in self._samples]
                consistency = float(sum(sims) / len(sims))
            self._samples.append(
                {
                    "ts": round(time.time(), 3),
                    "duration_sec": round(float(duration_sec), 3),
                    "rms": round(float(rms), 4),
                    "label": str(label or ""),
                    "embedding": [round(float(x), 6) for x in vec.tolist()],
                }
            )
            if len(self._samples) > self.MAX_SAMPLES:
                self._samples = self._samples[-self.MAX_SAMPLES :]
            self._save()
            cnt = len(self._samples)
        return {
            "sample_count": cnt,
            "recommended_samples": self.RECOMMENDED_SAMPLES,
            "ready": cnt >= self.RECOMMENDED_SAMPLES,
            "consistency": round(consistency, 3),
        }

    def score(self, embedding: list[float] | np.ndarray) -> float | None:
        vec = _l2_normalize(embedding)
        with self._lock:
            if not self._samples:
                return None
            embs = [_l2_normalize(s["embedding"]) for s in self._samples if len(s.get("embedding") or []) == vec.size]
            if not embs:
                return None
            centroid = _l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))
            c_sim = cosine_similarity(vec, centroid)
            max_sim = max(cosine_similarity(vec, e) for e in embs)
            # Blend centroid + best sample (mirrors iPad multi-utterance speaker verification)
            return float(0.65 * c_sim + 0.35 * max_sim)

    def clear(self) -> None:
        with self._lock:
            self._samples = []
            if self.path.exists():
                try:
                    self.path.unlink()
                except Exception:
                    self._save()

    def status(self) -> dict[str, Any]:
        with self._lock:
            cnt = len(self._samples)
            dim = len(self._samples[0]["embedding"]) if cnt else 0
            return {
                "enrolled": cnt > 0,
                "ready": cnt >= self.RECOMMENDED_SAMPLES,
                "sample_count": cnt,
                "recommended_samples": self.RECOMMENDED_SAMPLES,
                "embedding_dim": dim,
                "path": str(self.path),
            }


# ---------------------------------------------------------------------------
# Native Audio Pass-Through Router (scene/intent-aware)
# ---------------------------------------------------------------------------

_AUDIO_INTENT_HINTS = (
    "听听", "听一下", "语气", "情绪", "唱", "歌", "旋律", "音效", "背景音", "口音",
    "发音", "读音", "节奏", "鼓点", "笑声", "杂音", "噪音", "声音", "什么声",
    "listen to my tone", "pronunciation", "accent", "singing", "music", "audio",
)


class AudioPassthroughRouter:
    """
    Decides whether to attach raw `audio/wav` inline alongside ASR text when the active
    LLM provider supports native audio input (`provider.supports_audio == True`).
    """

    @staticmethod
    def should_attach_audio(
        *,
        mode: str,
        provider_supports_audio: bool,
        asr_text: str,
        asr_ok: bool,
        duration_sec: float,
    ) -> tuple[bool, str]:
        if not provider_supports_audio:
            return False, "provider_no_audio"
        m = (mode or "auto").strip().lower()
        if m == "off":
            return False, "mode_off"
        if m == "always":
            return True, "mode_always"
        # "auto": intent / scene / ASR-uncertainty driven
        txt = (asr_text or "").strip()
        low = txt.lower()
        if not asr_ok or not txt:
            return (duration_sec >= 0.35), "asr_failed_or_empty"
        for kw in _AUDIO_INTENT_HINTS:
            if kw in low:
                return True, f"audio_intent:{kw}"
        # Very short unclear ASR relative to long speech -> likely non-speech/music/accent
        if duration_sec >= 2.5 and len(txt) <= 3:
            return True, "low_asr_density"
        return False, "text_sufficient"


# ---------------------------------------------------------------------------
# Optional sherpa-onnx Backends (lazy-loaded, pure CPU, 0 VRAM)
# ---------------------------------------------------------------------------

def _pcm16_to_float32(pcm16: bytes) -> np.ndarray:
    if not pcm16:
        return np.zeros((0,), dtype=np.float32)
    return np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0


def _pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def _discover_kws_model_dir(root: Path, configured: str = "") -> Path | None:
    cands: list[Path] = []
    if configured:
        p = Path(os.path.expandvars(configured)).expanduser()
        cands.append(p if p.is_absolute() else root / p)
    models_root = root / "state" / "models" / "kws"
    cands.append(models_root)
    if models_root.is_dir():
        for sub in sorted(models_root.iterdir()):
            if sub.is_dir():
                cands.append(sub)
    for d in cands:
        if not d.is_dir():
            continue
        has_tokens = (d / "tokens.txt").exists()
        has_enc = any(d.glob("encoder*.onnx"))
        has_dec = any(d.glob("decoder*.onnx"))
        has_join = any(d.glob("joiner*.onnx"))
        if has_tokens and has_enc and has_dec and has_join:
            return d
    return None


def _discover_speaker_model_path(root: Path, configured: str = "") -> Path | None:
    cands: list[Path] = []
    if configured:
        p = Path(os.path.expandvars(configured)).expanduser()
        cands.append(p if p.is_absolute() else root / p)
    sp_dir = root / "state" / "models" / "speaker"
    if sp_dir.is_dir():
        for f in sorted(sp_dir.glob("*.onnx")):
            cands.append(f)
    for p in cands:
        if p.is_file() and p.suffix.lower() == ".onnx":
            return p
    return None


def _pick_onnx(d: Path, prefix: str) -> Path:
    # Prefer int8 for smallest CPU footprint, fallback to fp32
    int8 = sorted(d.glob(f"{prefix}*int8*.onnx"))
    if int8:
        return int8[0]
    all_m = sorted(d.glob(f"{prefix}*.onnx"))
    return all_m[0]


class SherpaKwsBackend:
    """Offline streaming keyword spotter powered by `sherpa-onnx` (pure CPU)."""

    def __init__(self, root: Path, model_dir: Path, sample_rate: int = 16000):
        self.root = root
        self.model_dir = model_dir
        self.sample_rate = int(sample_rate)
        self._kws: Any = None
        self._stream: Any = None
        self._keywords_key: str = ""
        self._keywords_file = root / "state" / "kws_keywords.txt"

    def configure(self, phrases: list[str], *, boost_score: float = 1.5, threshold: float = 0.25) -> None:
        self.configure_specs([(p, boost_score, threshold) for p in phrases])

    def configure_specs(self, items: list[tuple[str, float, float]]) -> None:
        tokens_path = self.model_dir / "tokens.txt"
        lines: list[str] = []
        seen: set[str] = set()
        default_boost = 1.5
        default_thresh = 0.25
        for p, b_sc, th in items:
            ps = str(p).strip()
            if not ps or ps in seen:
                continue
            seen.add(ps)
            default_boost = float(b_sc)
            default_thresh = float(th)
            ln = phrase_to_kws_line(ps, boost_score=float(b_sc), threshold=float(th), tokens_path=tokens_path)
            if ln:
                lines.append(ln)
        key = "\n".join(lines)
        if key == self._keywords_key and self._kws is not None:
            return
        self._keywords_key = key
        if not lines:
            self._kws = None
            self._stream = None
            return

        import sherpa_onnx  # type: ignore

        self._keywords_file.parent.mkdir(parents=True, exist_ok=True)
        self._keywords_file.write_text(key + "\n", encoding="utf-8")
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens_path),
            encoder=str(_pick_onnx(self.model_dir, "encoder")),
            decoder=str(_pick_onnx(self.model_dir, "decoder")),
            joiner=str(_pick_onnx(self.model_dir, "joiner")),
            num_threads=2,
            keywords_file=str(self._keywords_file),
            keywords_score=default_boost,
            keywords_threshold=default_thresh,
            provider="cpu",
        )
        self._stream = self._kws.create_stream()

    def feed(self, pcm16: bytes) -> str:
        if self._kws is None or self._stream is None or not pcm16:
            return ""
        samples = _pcm16_to_float32(pcm16)
        self._stream.accept_waveform(self.sample_rate, samples.tolist())
        hit = ""
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            res = str(self._kws.get_result(self._stream) or "").strip()
            if res:
                hit = res
                self._kws.reset_stream(self._stream)
                break
        return hit

    def reset(self) -> None:
        if self._kws is not None and self._stream is not None:
            try:
                self._kws.reset_stream(self._stream)
            except Exception:
                pass


class SherpaSpeakerBackend:
    """Offline speaker embedding extractor powered by `sherpa-onnx` (pure CPU, ~20ms/call)."""

    def __init__(self, model_path: Path, sample_rate: int = 16000):
        import sherpa_onnx  # type: ignore

        self.model_path = model_path
        self.sample_rate = int(sample_rate)
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=2,
            debug=False,
            provider="cpu",
        )
        if not cfg.validate():
            raise RuntimeError(f"Invalid speaker embedding model config: {model_path}")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def extract(self, pcm16: bytes) -> np.ndarray | None:
        if not pcm16:
            return None
        samples = _pcm16_to_float32(pcm16)
        if samples.size < int(self.sample_rate * 0.25):
            return None
        stream = self._extractor.create_stream()
        stream.accept_waveform(self.sample_rate, samples.tolist())
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        emb = self._extractor.compute(stream)
        return _l2_normalize(np.asarray(emb, dtype=np.float32))


# ---------------------------------------------------------------------------
# Voice Utterance Payload & VoiceDaemon (Async Stream + Capture Coordinator)
# ---------------------------------------------------------------------------

@dataclass
class VoiceUtterance:
    source: str  # "hotkey" | "palette" | "wake_word" | "followup" | "energy_spike" | "continuation"
    wav_bytes: bytes
    duration_sec: float
    speech_sec: float
    rms: float
    stop_reason: str
    wake_keyword: str = ""
    voiceprint_score: float | None = None
    eot_decision: EotDecision | None = None
    speech_end_mono: float = 0.0
    commit_mono: float = 0.0
    audio_stats: dict[str, Any] = field(default_factory=dict)
    segment_id: int = 0
    onset_ts: float = 0.0


class VoiceTurnCoordinator:
    """
    Thread-safe Segment Ledger for multi-segment voice turns & async inbox backpressure.

    Solves all concurrent ASR/LLM/barge-in races deterministically:
    1) Every captured utterance gets a monotonic `segment_id` + `epoch`.
    2) If user continues speaking during a post-commit window (even while segment 1 is
       still in ASR OR already running an LLM turn), both segments join the same ordered
       batch (`_batch_ids`). Out-of-order ASR completion (`seg 2` arrives before `seg 1`)
       waits until all batch segments finish or abort, then stitches in strict chronological
       `segment_id` order with boundary-overlap deduplication.
    3) Panic / explicit interrupt bumps `epoch`, causing any stale in-flight ASR result
       from an older epoch to be cleanly dropped (`ignore_stale`).
    4) Async voice inbox while a non-interrupted turn is busy is bounded by both segment
       count (`max_inbox_segments`) and audio payload bytes (`max_inbox_audio_bytes`).
    """

    def __init__(
        self,
        *,
        max_inbox_segments: int = 6,
        max_inbox_audio_bytes: int = 4 * 1024 * 1024,
    ):
        self._lock = threading.RLock()
        self.max_inbox_segments = max(1, int(max_inbox_segments))
        self.max_inbox_audio_bytes = max(64 * 1024, int(max_inbox_audio_bytes))

        self.epoch: int = 1
        self.turn_in_flight: bool = False
        self.in_flight_gen: int = -1
        self.voice_turn_in_flight: bool = False
        self.active_voice_text: str = ""
        self.active_voice_audios: list[dict[str, str]] = []
        self.active_voice_stop_reason: str = ""

        # Segment ledger: seg_id -> {id, epoch, source, status, text, audios, stop_reason, trace}
        # status in ("CAPTURING", "ASR_PENDING", "ASR_DONE", "DROPPED")
        self._next_synth_id: int = 100_000
        self._segments: dict[int, dict[str, Any]] = {}
        self._batch_ids: list[int] = []
        self.async_inbox: list[dict[str, Any]] = []

    @property
    def continuation_pending(self) -> int:
        with self._lock:
            return sum(
                1
                for sid in self._batch_ids
                if self._segments.get(sid, {}).get("status") in ("CAPTURING", "ASR_PENDING")
                and self._segments.get(sid, {}).get("source") == "continuation"
            )

    @property
    def continuation_capturing(self) -> bool:
        with self._lock:
            return any(
                self._segments.get(sid, {}).get("status") in ("CAPTURING", "ASR_PENDING")
                and self._segments.get(sid, {}).get("source") == "continuation"
                for sid in self._batch_ids
            )

    def current_epoch(self) -> int:
        with self._lock:
            return self.epoch

    def _alloc_synth_id_locked(self) -> int:
        self._next_synth_id += 1
        return self._next_synth_id

    @staticmethod
    def _join_texts(parts: list[str]) -> str:
        clean = [p.strip() for p in parts if p and p.strip()]
        if not clean:
            return ""
        out = clean[0]
        for nxt in clean[1:]:
            # Deduplicate brief boundary overlap (2..12 chars) from pre-roll or ASR chunk overlap
            out_cmp = out.rstrip("，。、,.!?！？ ")
            max_ov = min(12, len(out_cmp), len(nxt))
            trimmed = nxt
            for k in range(max_ov, 1, -1):
                if out_cmp.endswith(nxt[:k]):
                    trimmed = nxt[k:].lstrip("，。、,. ")
                    break
            if not trimmed:
                continue
            if out and trimmed and out[-1].isascii() and trimmed[0].isascii():
                out = f"{out} {trimmed}"
            else:
                out = f"{out}，{trimmed}"
        return out

    @staticmethod
    def _audio_item_bytes(audios: list[dict[str, str]]) -> int:
        return sum(len(str(a.get("b64") or "")) for a in (audios or []))

    def _enqueue_inbox_locked(self, item: dict[str, Any]) -> tuple[int, int]:
        """Push into bounded async_inbox, dropping oldest entries if limits exceeded. Returns (count, dropped)."""
        if self._audio_item_bytes(item.get("audios") or []) > self.max_inbox_audio_bytes:
            # Even a single oversized audio payload must not violate max_inbox_audio_bytes; keep ASR text!
            item = {**item, "audios": []}
        self.async_inbox.append(item)
        dropped = 0
        while len(self.async_inbox) > self.max_inbox_segments:
            self.async_inbox.pop(0)
            dropped += 1
        while len(self.async_inbox) > 1:
            total_b = sum(self._audio_item_bytes(it.get("audios") or []) for it in self.async_inbox)
            if total_b <= self.max_inbox_audio_bytes:
                break
            self.async_inbox.pop(0)
            dropped += 1
        return len(self.async_inbox), dropped

    def mark_turn_started(
        self,
        gen: int,
        *,
        voice_origin: bool,
        text: str = "",
        audios: list[dict[str, str]] | None = None,
        stop_reason: str = "",
    ) -> None:
        with self._lock:
            self.turn_in_flight = True
            self.in_flight_gen = int(gen)
            self.voice_turn_in_flight = bool(voice_origin)
            if voice_origin:
                self.active_voice_text = (text or "").strip()
                self.active_voice_audios = list(audios or [])
                self.active_voice_stop_reason = str(stop_reason or "")
            else:
                self.active_voice_text = ""
                self.active_voice_audios = []
                self.active_voice_stop_reason = ""

    def register_capture_started(self, segment_id: int, *, source: str = "hotkey") -> dict[str, Any]:
        """Register a newly started capture segment in the ledger under the current epoch."""
        with self._lock:
            sid = int(segment_id) if int(segment_id) > 0 else self._alloc_synth_id_locked()
            if sid not in self._segments:
                self._segments[sid] = {
                    "id": sid,
                    "epoch": self.epoch,
                    "source": str(source or "hotkey"),
                    "status": "CAPTURING",
                    "text": "",
                    "audios": [],
                    "stop_reason": "",
                    "trace": None,
                }
            if sid not in self._batch_ids:
                self._batch_ids.append(sid)
            return {"segment_id": sid, "epoch": self.epoch, "batch_size": len(self._batch_ids)}

    def on_continuation_started(self, segment_id: int = 0) -> dict[str, Any]:
        """Called when user resumes speaking during post-commit continuation window."""
        with self._lock:
            interrupted_voice_turn = False
            stitched_prefix = 0
            if self.voice_turn_in_flight:
                interrupted_voice_turn = True
                if self.active_voice_stop_reason != "wake_only" and (self.active_voice_text or self.active_voice_audios):
                    # Preserve interrupted turn's already-recognized payload as the earliest segment in the batch
                    prefix_id = min(self._batch_ids) - 1 if self._batch_ids else 0
                    if prefix_id <= 0:
                        prefix_id = -1
                        while prefix_id in self._segments:
                            prefix_id -= 1
                    self._segments[prefix_id] = {
                        "id": prefix_id,
                        "epoch": self.epoch,
                        "source": "interrupted_prefix",
                        "status": "ASR_DONE",
                        "text": self.active_voice_text,
                        "audios": list(self.active_voice_audios),
                        "stop_reason": self.active_voice_stop_reason or "silence_debounce",
                        "trace": None,
                    }
                    self._batch_ids.insert(0, prefix_id)
                    stitched_prefix = 1
                self.turn_in_flight = False
                self.in_flight_gen = -1
                self.voice_turn_in_flight = False
                self.active_voice_text = ""
                self.active_voice_audios = []
                self.active_voice_stop_reason = ""

            sid = int(segment_id) if int(segment_id) > 0 else self._alloc_synth_id_locked()
            existing = self._segments.get(sid)
            if existing is None or existing.get("status") not in ("ASR_PENDING", "ASR_DONE"):
                self._segments[sid] = {
                    "id": sid,
                    "epoch": self.epoch,
                    "source": "continuation",
                    "status": "CAPTURING",
                    "text": "",
                    "audios": [],
                    "stop_reason": "",
                    "trace": None,
                }
            if sid not in self._batch_ids:
                self._batch_ids.append(sid)

            ready_cnt = sum(
                1 for x in self._batch_ids if self._segments.get(x, {}).get("status") == "ASR_DONE"
            )
            return {
                "interrupted_voice_turn": interrupted_voice_turn,
                "stitched_count": ready_cnt or stitched_prefix,
                "continuation_pending": self.continuation_pending,
                "segment_id": sid,
                "epoch": self.epoch,
            }

    def mark_segment_asr_pending(self, segment_id: int, *, source: str = "hotkey") -> int:
        """Mark a committed capture segment as awaiting ASR completion; returns current epoch."""
        with self._lock:
            sid = int(segment_id) if int(segment_id) > 0 else self._alloc_synth_id_locked()
            seg = self._segments.get(sid)
            if seg is None:
                self._segments[sid] = {
                    "id": sid,
                    "epoch": self.epoch,
                    "source": str(source or "hotkey"),
                    "status": "ASR_PENDING",
                    "text": "",
                    "audios": [],
                    "stop_reason": "",
                    "trace": None,
                }
            else:
                if seg["status"] == "CAPTURING":
                    seg["status"] = "ASR_PENDING"
            if sid not in self._batch_ids:
                self._batch_ids.append(sid)
            return self.epoch

    def _try_flush_batch_locked(self, *, daemon_capturing: bool) -> dict[str, Any]:
        """Flush `_batch_ids` in strict chronological order iff no batch segment is still pending."""
        if daemon_capturing:
            return {"action": "stitched_pending"}
        for sid in self._batch_ids:
            st = self._segments.get(sid, {}).get("status")
            if st in ("CAPTURING", "ASR_PENDING"):
                return {"action": "stitched_pending"}

        ordered_ids = sorted(self._batch_ids)
        segs = [self._segments.pop(sid) for sid in ordered_ids if sid in self._segments]
        self._batch_ids.clear()

        valid_segs = [
            s for s in segs
            if s.get("status") == "ASR_DONE" and s.get("stop_reason") != "wake_only"
        ]
        all_texts = [str(s.get("text") or "") for s in valid_segs if str(s.get("text") or "").strip()]
        all_audios: list[dict[str, str]] = []
        for s in valid_segs:
            all_audios.extend(list(s.get("audios") or []))
        had_stitched = len(valid_segs) > 1 or any(
            s.get("source") in ("continuation", "interrupted_prefix") for s in valid_segs
        )
        last_seg = valid_segs[-1] if valid_segs else (segs[-1] if segs else {})

        merged_text = self._join_texts(all_texts)
        if not merged_text and not all_audios:
            return {"action": "ignore_empty"}

        if self.turn_in_flight:
            cnt, dropped = self._enqueue_inbox_locked({
                "text": merged_text,
                "audios": all_audios,
                "trace": last_seg.get("trace"),
                "source": str(last_seg.get("source") or "hotkey"),
                "stop_reason": str(last_seg.get("stop_reason") or "silence_debounce"),
            })
            return {
                "action": "queued_async",
                "inbox_count": cnt,
                "dropped_oldest": dropped,
            }

        return {
            "action": "submit_now",
            "text": merged_text,
            "audios": all_audios,
            "trace": last_seg.get("trace"),
            "source": str(last_seg.get("source") or "hotkey"),
            "stop_reason": str(last_seg.get("stop_reason") or "silence_debounce"),
            "stitched": had_stitched,
            "segment_ids": [s["id"] for s in valid_segs],
        }

    def on_voice_result(
        self,
        *,
        text: str,
        audios: list[dict[str, str]],
        stop_reason: str,
        source: str,
        voice_trace: dict[str, Any] | None,
        daemon_capturing: bool,
        segment_id: int = 0,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        """
        Reconcile a completed ASR segment into the Segment Ledger.
        Guarantees strict chronological stitching even under arbitrary out-of-order ASR arrival!
        """
        with self._lock:
            if epoch is not None and int(epoch) != self.epoch:
                return {"action": "ignore_stale", "reason": "epoch_mismatch"}

            t = (text or "").strip()
            aud = list(audios or [])
            sid = int(segment_id)

            if sid <= 0:
                # Backward-compatible path for callers without explicit segment_id:
                # - continuation binds to oldest pending continuation segment
                # - non-continuation arriving while continuation is already pending chronologically precedes it
                matched = 0
                if source == "continuation":
                    for cand in self._batch_ids:
                        s = self._segments.get(cand)
                        if s and s["source"] == "continuation" and s["status"] in ("CAPTURING", "ASR_PENDING"):
                            matched = cand
                            break
                elif self._batch_ids:
                    cand_pre = min(self._batch_ids) - 1
                    while cand_pre in self._segments:
                        cand_pre -= 1
                    matched = cand_pre
                sid = matched if matched != 0 else self._alloc_synth_id_locked()

            seg = self._segments.get(sid)
            if seg is None:
                seg = {
                    "id": sid,
                    "epoch": self.epoch,
                    "source": str(source or "hotkey"),
                    "status": "ASR_DONE",
                    "text": t,
                    "audios": aud,
                    "stop_reason": str(stop_reason or ""),
                    "trace": voice_trace,
                }
                self._segments[sid] = seg
                if sid not in self._batch_ids:
                    self._batch_ids.append(sid)
            else:
                if seg.get("status") == "DROPPED":
                    return {"action": "ignore_stale", "reason": "segment_dropped"}
                seg["status"] = "ASR_DONE"
                seg["text"] = t
                seg["audios"] = aud
                seg["stop_reason"] = str(stop_reason or "")
                seg["trace"] = voice_trace

            return self._try_flush_batch_locked(daemon_capturing=daemon_capturing)

    def on_segment_aborted(
        self,
        segment_id: int = 0,
        *,
        epoch: int | None = None,
        daemon_capturing: bool = False,
    ) -> dict[str, Any] | None:
        """Mark a cancelled/empty segment as DROPPED and flush any remaining completed segments."""
        with self._lock:
            if epoch is not None and int(epoch) != self.epoch:
                return None
            sid = int(segment_id)
            if sid <= 0:
                # Fallback: pick newest CAPTURING continuation segment
                for cand in reversed(self._batch_ids):
                    s = self._segments.get(cand)
                    if s and s["status"] == "CAPTURING":
                        sid = cand
                        break
            if sid <= 0 or sid not in self._segments:
                return None
            self._segments[sid]["status"] = "DROPPED"
            res = self._try_flush_batch_locked(daemon_capturing=daemon_capturing)
            if res.get("action") in ("submit_now", "queued_async"):
                return res
            return None

    def on_continuation_capture_aborted(self, segment_id: int = 0) -> dict[str, Any] | None:
        """Backward-compatible wrapper around `on_segment_aborted`."""
        return self.on_segment_aborted(segment_id=segment_id, daemon_capturing=False)

    def on_turn_finished(self, gen: int, *, daemon_capturing: bool) -> dict[str, Any] | None:
        """Mark current turn done and pop any accumulated async voice inbox into one merged turn."""
        with self._lock:
            if int(gen) != self.in_flight_gen:
                return None
            self.turn_in_flight = False
            self.in_flight_gen = -1
            self.voice_turn_in_flight = False
            self.active_voice_text = ""
            self.active_voice_audios = []
            self.active_voice_stop_reason = ""

            has_pending = any(
                self._segments.get(sid, {}).get("status") in ("CAPTURING", "ASR_PENDING")
                for sid in self._batch_ids
            )
            if not self.async_inbox or has_pending or daemon_capturing:
                return None
            items = list(self.async_inbox)
            self.async_inbox.clear()
            merged_text = self._join_texts([str(it.get("text") or "") for it in items])
            merged_audios: list[dict[str, str]] = []
            for it in items:
                merged_audios.extend(list(it.get("audios") or []))
            last_trace = items[-1].get("trace")
            if not merged_text and not merged_audios:
                return None
            return {
                "text": merged_text,
                "audios": merged_audios,
                "trace": last_trace,
                "count": len(items),
            }

    def reset_all(self) -> int:
        """Clear all state and bump epoch so any stale in-flight ASR callbacks are safely ignored."""
        with self._lock:
            self.epoch += 1
            self.turn_in_flight = False
            self.in_flight_gen = -1
            self.voice_turn_in_flight = False
            self.active_voice_text = ""
            self.active_voice_audios = []
            self.active_voice_stop_reason = ""
            self._segments.clear()
            self._batch_ids.clear()
            self.async_inbox.clear()
            return self.epoch


class VoiceDaemon:
    """
    Unified real-time microphone stream + Audio Attention Engine + PTT/Toggle/Wake coordinator.

    Design invariants:
    - If NO continuous audio block (`audio_wake_word` / `audio_energy_spike`) is enabled,
      the microphone is NEVER held open in background (0% idle CPU).
    - When continuous audio blocks ARE enabled, one clean `winmm` stream feeds a pre-roll
      ring + KWS + active capture buffer (no competing `waveInOpen` handles).
    - Supports hybrid Hold-to-Talk + Tap-to-Toggle + Wake-word + Async utterance merge.
    """

    SAMPLE_RATE = 16000
    CHANNELS = 1
    CHUNK_SEC = 0.10  # 100ms chunks -> crisp PTT release & KWS latency

    def __init__(
        self,
        root: Path,
        cfg: dict[str, Any],
        *,
        on_utterance: Callable[[VoiceUtterance], None] | None = None,
        on_state_changed: Callable[[str, str], None] | None = None,
        on_wake_rejected: Callable[[str, str], None] | None = None,
        on_interrupt: Callable[[str, str], None] | None = None,
        on_continuation_started: Callable[..., None] | None = None,
        on_capture_started: Callable[[int, str], None] | None = None,
        on_capture_aborted: Callable[[int, str], None] | None = None,
        kws_backend: Any = None,
        speaker_backend: Any = None,
        silero_vad_backend: Any = None,
        smart_turn_backend: Any = None,
        winmm_override: Any = None,
    ):
        self.root = root
        self.cfg = cfg
        self.on_utterance = on_utterance
        self.on_state_changed = on_state_changed
        self.on_wake_rejected = on_wake_rejected
        self.on_interrupt = on_interrupt
        self.on_continuation_started = on_continuation_started
        self.on_capture_started = on_capture_started
        self.on_capture_aborted = on_capture_aborted
        self._kws_override = kws_backend
        self._speaker_override = speaker_backend
        self._silero_vad_override = silero_vad_backend
        self._smart_turn_override = smart_turn_backend
        self._winmm_override = winmm_override

        self._lock = threading.RLock()
        self._base_blocks: list[AudioAttentionBlock] = []
        self._overlay_blocks: list[AudioAttentionBlock] = []
        self._kws: Any = None
        self._kws_error: str = ""
        self._speaker: Any = None
        self._speaker_error: str = ""
        self._silero_vad: SileroVadOnnx | Any = None
        self._silero_vad_error: str = ""
        self._silero_vad_path: Path | None = None
        self._smart_turn: SmartTurnV3Onnx | Any = None
        self._smart_turn_error: str = ""
        self._smart_turn_path: Path | None = None
        self._voiceprint: VoiceprintStore = VoiceprintStore(root / "state" / "voiceprint.json")
        self._eot = StatisticalEotPredictor(root / "state" / "voice_eot_stats.jsonl", log_enabled=True)
        self._vad = AdaptiveVadTracker()
        self._capture_last_vad_prob: float | None = None
        self._capture_last_eot_prob: float | None = None
        self._capture_last_eot_ms: float = 0.0
        self._last_smart_turn_check_silence: float = -1.0
        self._tts_speaking: bool = False
        self._tts_mute_until: float = 0.0

        # Continuous/on-demand winmm thread management
        self._running = False
        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None
        self._active_input_device_id: int = WAVE_MAPPER
        self._active_input_device_name: str = "default"
        self._active_input_pref: str = ""
        self._leaked_refs: list[Any] = []

        # Pre-roll ring (~1.8s of timestamped 16kHz PCM16 for voiceprint & clean onset slicing)
        self._preroll: list[tuple[float, bytes]] = []
        self._preroll_max_chunks = 18

        # Active capture state (monotonic segment_id for strict Segment Ledger ordering)
        self._next_segment_id: int = 0
        self._capture_segment_id: int = 0
        self._capture_onset_ts: float = 0.0
        self._capturing: bool = False
        self._capture_source: str = ""
        self._capture_mode: str = "toggle"  # "hold" | "toggle" | "wake"
        self._capture_chunks: list[bytes] = []
        self._capture_recent_rms: list[float] = []
        self._capture_all_rms: list[float] = []
        self._capture_speech_sec: float = 0.0
        self._capture_trailing_silence_sec: float = 0.0
        self._capture_total_sec: float = 0.0
        self._capture_wake_keyword: str = ""
        self._capture_vp_score: float | None = None
        self._capture_stop_now: bool = False
        self._capture_cancel_now: bool = False

        # Async utterance merge & barge-in / post-commit continuation tracking
        self._last_attention_ts: float = 0.0
        self._last_commit_ts: float = 0.0
        self._last_commit_source: str = ""
        self._last_commit_reason: str = ""
        self._continuation_until: float = 0.0
        self._continuation_commit_ts: float = 0.0
        self._continuation_onset_chunks: int = 0
        self._continuation_chain_count: int = 0
        self._pending_merge_timer: threading.Timer | None = None
        self._pending_merge_utt: VoiceUtterance | None = None
        self._enrolling: bool = False
        self._enroll_event = threading.Event()
        self._enroll_chunks: list[bytes] = []
        self._enroll_max_sec: float = 4.0

        self.apply_config(cfg)

    def _voice_cfg(self) -> dict[str, Any]:
        return self.cfg.get("voice") or {}

    def _asr_cfg(self) -> dict[str, Any]:
        return self.cfg.get("asr") or {}

    def _winmm(self) -> Any:
        if self._winmm_override is not None:
            return self._winmm_override
        return _get_winmm()

    def apply_config(self, cfg: dict[str, Any]) -> None:
        with self._lock:
            self.cfg = cfg
            vc = self._voice_cfg()
            vp_rel = str(vc.get("voiceprint_file") or "state/voiceprint.json")
            vp_path = Path(vp_rel) if Path(vp_rel).is_absolute() else (self.root / vp_rel)
            if vp_path != self._voiceprint.path:
                self._voiceprint = VoiceprintStore(vp_path)
            self._eot.log_enabled = bool(vc.get("eot_stats_log", True))

            raw_blocks = vc.get("attention_blocks")
            if isinstance(raw_blocks, list) and raw_blocks:
                built: list[AudioAttentionBlock] = []
                for spec in raw_blocks:
                    if isinstance(spec, dict):
                        try:
                            built.append(build_audio_attention_block(spec))
                        except Exception:
                            continue
                self._base_blocks = built or make_audio_attention_preset("wake_default")
            else:
                self._base_blocks = make_audio_attention_preset("wake_default")

            self._sync_backends_locked()
            new_pref = self._configured_input_pref()
            dev_changed = new_pref != self._active_input_pref
            self._active_input_pref = new_pref
            if dev_changed:
                self._reset_vad_full_locked()
            if self._running:
                if dev_changed and self._stream_thread is not None and self._stream_thread.is_alive():
                    self._stop_stream_locked()
                self._sync_stream_lifecycle_locked()

    def _effective_blocks_locked(self) -> list[AudioAttentionBlock]:
        """Return active base + dynamic overlay blocks (overlay entries come after base)."""
        return [*self._base_blocks, *self._overlay_blocks]

    def _prune_expired_locked(self, now: float) -> bool:
        """Drop expired or consumed overlay/base blocks; returns True if KWS phrase set may have changed."""
        changed = False
        kept_base: list[AudioAttentionBlock] = []
        for b in self._base_blocks:
            if b.expired(now) or (b.once and not b.active):
                changed = True
            else:
                kept_base.append(b)
        self._base_blocks = kept_base

        kept_ov: list[AudioAttentionBlock] = []
        for b in self._overlay_blocks:
            if b.expired(now) or (b.once and not b.active):
                changed = True
            else:
                kept_ov.append(b)
        self._overlay_blocks = kept_ov
        if changed:
            self._sync_backends_locked()
            new_pref = self._configured_input_pref()
            dev_changed = new_pref != self._active_input_pref
            self._active_input_pref = new_pref
            if dev_changed:
                self._reset_vad_full_locked()
            if self._running:
                if dev_changed and self._stream_thread is not None and self._stream_thread.is_alive():
                    self._stop_stream_locked()
                self._sync_stream_lifecycle_locked()
        return changed

    def _collect_kws_entries_locked(self) -> list[tuple[str, float, float, AudioWakeWordBlock]]:
        """Merge active wake/interrupt/stop keyword blocks across base + dynamic overlays."""
        # Priority on duplicate phrase: overlay > base, and interrupt > stop > wake
        act_prio = {"wake": 0, "stop": 1, "interrupt": 2}
        chosen: dict[str, tuple[int, int, str, float, float, AudioWakeWordBlock]] = {}
        for layer_idx, blks in ((0, self._base_blocks), (1, self._overlay_blocks)):
            for b in blks:
                if not isinstance(b, AudioWakeWordBlock) or not b.enabled or not b.active:
                    continue
                for p in b.phrases:
                    ps = p.strip()
                    if not ps:
                        continue
                    key = (act_prio.get(b.action, 0), layer_idx)
                    prev = chosen.get(ps)
                    if prev is None or key >= (prev[0], prev[1]):
                        chosen[ps] = (key[0], key[1], ps, b.boost_score, b.threshold, b)
        return [(v[2], v[3], v[4], v[5]) for v in chosen.values()]

    def _sync_backends_locked(self) -> None:
        vc = self._voice_cfg()
        kws_entries = self._collect_kws_entries_locked()
        vp_blk = self._get_voiceprint_block_locked()

        # Sync KWS backend across ALL active wake/interrupt/stop blocks
        if kws_entries:
            specs = [(p, b_sc, th) for p, b_sc, th, _blk in kws_entries]
            phrases = [p for p, _, _, _ in kws_entries]
            if self._kws_override is not None:
                self._kws = self._kws_override
                self._kws_error = ""
                if hasattr(self._kws, "configure_specs"):
                    self._kws.configure_specs(specs)
                elif hasattr(self._kws, "configure"):
                    self._kws.configure(
                        phrases,
                        boost_score=specs[0][1],
                        threshold=specs[0][2],
                    )
            else:
                mdir = _discover_kws_model_dir(self.root, str(vc.get("kws_model_dir") or ""))
                if mdir is None:
                    self._kws = None
                    self._kws_error = "KWS model not found under state/models/kws/"
                else:
                    try:
                        if not isinstance(self._kws, SherpaKwsBackend) or self._kws.model_dir != mdir:
                            self._kws = SherpaKwsBackend(self.root, mdir, sample_rate=self.SAMPLE_RATE)
                        self._kws.configure_specs(specs)
                        self._kws_error = ""
                    except Exception as e:
                        self._kws = None
                        self._kws_error = str(e)
        else:
            self._kws = None
            self._kws_error = ""

        # Sync Speaker Embedding backend (needed if voiceprint gate enabled OR user is enrolling/testing)
        if self._speaker_override is not None:
            self._speaker = self._speaker_override
            self._speaker_error = ""
        elif vp_blk is not None and (vp_blk.enabled or self._voiceprint.is_enrolled):
            self._ensure_speaker_backend_locked()

        # Sync pluggable neural VAD (Silero VAD ONNX)
        nvad_mode = str(vc.get("neural_vad", "auto") or "auto").strip().lower()
        if nvad_mode == "off":
            self._silero_vad = None
            self._silero_vad_error = ""
            self._silero_vad_path = None
        elif self._silero_vad_override is not None:
            self._silero_vad = self._silero_vad_override
            self._silero_vad_error = ""
        else:
            vpath = discover_silero_vad_path(self.root, str(vc.get("vad_model_path") or ""))
            if vpath is None:
                self._silero_vad = None
                self._silero_vad_path = None
                self._silero_vad_error = "Silero VAD ONNX not found under state/models/vad/" if nvad_mode == "silero" else ""
            elif self._silero_vad is None or self._silero_vad_path != vpath:
                inst, err = load_silero_vad(self.root, str(vpath))
                self._silero_vad = inst
                self._silero_vad_path = vpath if inst is not None else None
                self._silero_vad_error = err

        # Sync pluggable neural EOT (Pipecat Smart Turn v3 ONNX)
        neot_mode = str(vc.get("neural_eot", "auto") or "auto").strip().lower()
        if neot_mode == "off":
            self._smart_turn = None
            self._smart_turn_error = ""
            self._smart_turn_path = None
        elif self._smart_turn_override is not None:
            self._smart_turn = self._smart_turn_override
            self._smart_turn_error = ""
        else:
            epath = discover_smart_turn_path(self.root, str(vc.get("eot_model_path") or ""))
            if epath is None:
                self._smart_turn = None
                self._smart_turn_path = None
                self._smart_turn_error = "Smart Turn v3 ONNX not found under state/models/eot/" if neot_mode == "smart_turn" else ""
            elif self._smart_turn is None or self._smart_turn_path != epath:
                inst, err = load_smart_turn_v3(self.root, str(epath))
                self._smart_turn = inst
                self._smart_turn_path = epath if inst is not None else None
                self._smart_turn_error = err

    def _reset_vad_full_locked(self) -> None:
        self._vad.reset()
        if self._silero_vad is not None and hasattr(self._silero_vad, "reset"):
            try:
                self._silero_vad.reset()
            except Exception:
                pass

    def _reset_vad_utterance_locked(self) -> None:
        self._vad.reset_utterance()
        self._capture_last_vad_prob = None
        self._capture_last_eot_prob = None
        self._capture_last_eot_ms = 0.0
        self._last_smart_turn_check_silence = -1.0
        if self._silero_vad is not None and hasattr(self._silero_vad, "reset"):
            try:
                self._silero_vad.reset()
            except Exception:
                pass

    def _ensure_speaker_backend_locked(self) -> Any:
        if self._speaker_override is not None:
            self._speaker = self._speaker_override
            self._speaker_error = ""
            return self._speaker
        if self._speaker is not None:
            return self._speaker
        vc = self._voice_cfg()
        mpath = _discover_speaker_model_path(self.root, str(vc.get("voiceprint_model_path") or ""))
        if mpath is None:
            self._speaker_error = "Speaker model (.onnx) not found under state/models/speaker/"
            return None
        try:
            self._speaker = SherpaSpeakerBackend(mpath, sample_rate=self.SAMPLE_RATE)
            self._speaker_error = ""
            return self._speaker
        except Exception as e:
            self._speaker_error = str(e)
            return None

    def _get_wake_block_locked(self) -> AudioWakeWordBlock | None:
        for b in self._base_blocks:
            if isinstance(b, AudioWakeWordBlock) and b.action == "wake":
                return b
        for b in self._overlay_blocks:
            if isinstance(b, AudioWakeWordBlock) and b.action == "wake" and b.enabled and b.active:
                return b
        return None

    def _get_voiceprint_block_locked(self) -> AudioVoiceprintGateBlock | None:
        # Latest active overlay voiceprint gate overrides base if present
        for b in reversed(self._overlay_blocks):
            if isinstance(b, AudioVoiceprintGateBlock) and b.active:
                return b
        for b in self._base_blocks:
            if isinstance(b, AudioVoiceprintGateBlock):
                return b
        return None

    def _get_eot_block_locked(self) -> AudioEndOfTurnBlock:
        # Latest enabled overlay EOT overrides base EOT dynamically
        for b in reversed(self._overlay_blocks):
            if isinstance(b, AudioEndOfTurnBlock) and b.enabled and b.active:
                return b
        for b in self._base_blocks:
            if isinstance(b, AudioEndOfTurnBlock) and b.enabled and b.active:
                return b
        return AudioEndOfTurnBlock()

    def _get_boost_block_locked(self) -> AudioAttentionBoostBlock | None:
        # Prefer active overlay boost (e.g. one-shot followup after asking a question), else base
        for b in reversed(self._overlay_blocks):
            if isinstance(b, AudioAttentionBoostBlock) and b.enabled and b.active:
                return b
        for b in self._base_blocks:
            if isinstance(b, AudioAttentionBoostBlock) and b.enabled and b.active:
                return b
        return None

    def _get_active_suppress_locked(self, now: float) -> tuple[bool, bool, str]:
        """Return (suppressed, allow_interrupt, reason) across suppress blocks and TTS echo guard."""
        if self._tts_speaking or now < self._tts_mute_until:
            return True, True, "tts_echo_guard"
        suppressed = False
        allow_interrupt = True
        reasons: list[str] = []
        for b in self._effective_blocks_locked():
            if isinstance(b, AudioSuppressBlock) and b.enabled and b.active:
                suppressed = True
                if not b.allow_interrupt:
                    allow_interrupt = False
                reasons.append(b.reason or b.name)
        return suppressed, allow_interrupt, ",".join(reasons)

    def _continuation_window_sec_locked(self) -> float:
        return max(0.0, min(15.0, float(self._voice_cfg().get("continuation_window_sec", 4.5) or 0.0)))

    def _needs_continuous_stream_locked(self, now: float | None = None) -> bool:
        if not bool(self._voice_cfg().get("enabled", True)):
            return False
        if self._capturing or self._enrolling:
            return True
        ts = time.monotonic() if now is None else float(now)
        if self._continuation_until > 0.0 and ts < self._continuation_until:
            return True
        for b in self._effective_blocks_locked():
            if not b.enabled or not b.active:
                continue
            if isinstance(b, AudioWakeWordBlock) and b.phrases and self._kws is not None:
                return True
            if isinstance(b, AudioEnergySpikeBlock):
                return True
            if isinstance(b, AudioAttentionBoostBlock) and b.allow_followup_without_wake:
                return True
        return False

    def start(self) -> None:
        with self._lock:
            self._running = True
            self._sync_stream_lifecycle_locked()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._capturing = False
            self._enrolling = False
            self._continuation_until = 0.0
            self._continuation_onset_chunks = 0
            self._cancel_merge_timer_locked()
            self._stop_stream_locked()

    def _sync_stream_lifecycle_locked(self, now: float | None = None) -> None:
        if self._needs_continuous_stream_locked(now=now):
            self._ensure_stream_running_locked()
        else:
            self._stop_stream_locked()

    def _ensure_stream_running_locked(self) -> None:
        if self._stream_thread is not None and self._stream_thread.is_alive():
            return
        if self._winmm_override is None and os.name != "nt":
            return
        if self._winmm() is None:
            return
        self._stream_stop.clear()
        self._stream_thread = threading.Thread(
            target=self._winmm_stream_loop,
            name="skyboard-voice-stream",
            daemon=True,
        )
        self._stream_thread.start()

    def _stop_stream_locked(self) -> None:
        self._stream_stop.set()
        t = self._stream_thread
        if t is not None and t is not threading.current_thread() and t.is_alive():
            # Let thread unwind gracefully; do not block UI thread long
            t.join(timeout=0.45)
        if t is None or not t.is_alive():
            self._stream_thread = None

    def _emit_state(self, state: str, detail: str = "") -> None:
        cb = self.on_state_changed
        if cb is not None:
            try:
                cb(state, detail)
            except Exception:
                pass

    # --- Public control API (hotkey / palette mic button / slash commands) ---

    def is_capturing(self) -> bool:
        with self._lock:
            return self._capturing

    def capture_mode(self) -> str:
        with self._lock:
            return self._capture_mode if self._capturing else ""

    def _alloc_segment_id_locked(self) -> int:
        self._next_segment_id += 1
        return self._next_segment_id

    def _emit_capture_started(self, segment_id: int, source: str) -> None:
        cb = self.on_capture_started
        if cb is not None and segment_id > 0:
            try:
                cb(segment_id, source)
            except Exception:
                pass

    def _emit_capture_aborted(self, segment_id: int, reason: str) -> None:
        cb = self.on_capture_aborted
        if cb is not None and segment_id > 0:
            try:
                cb(segment_id, reason)
            except Exception:
                pass

    def _emit_continuation_started(self, gap_sec: float, segment_id: int) -> None:
        cb = self.on_continuation_started
        if cb is None:
            return
        try:
            cb(gap_sec, segment_id)
        except TypeError:
            try:
                cb(gap_sec)
            except Exception:
                pass
        except Exception:
            pass

    def start_capture(self, *, source: str = "hotkey", mode: str = "toggle") -> bool:
        """Start capturing a voice utterance (from hotkey or palette mic button)."""
        seg_id = 0
        retired_merge_seg = 0
        with self._lock:
            if not bool(self._voice_cfg().get("enabled", True)):
                return False
            if self._enrolling:
                return False

            now = time.monotonic()
            # Track barge-in if user starts speaking shortly after an automatic EOT commit
            if self._last_commit_ts > 0 and (now - self._last_commit_ts) <= 2.5 and not self._capturing:
                self._eot.record_barge_in(now - self._last_commit_ts, trigger_source=source)

            # Cancel pending merge timer and preserve previously buffered audio for seamless continuation
            merge_prefix: list[bytes] = []
            if self._pending_merge_utt is not None:
                self._cancel_merge_timer_locked()
                retired_merge_seg = int(self._pending_merge_utt.segment_id or 0)
                # Extract raw PCM frames from previous wav to stitch cleanly
                try:
                    with wave.open(io.BytesIO(self._pending_merge_utt.wav_bytes), "rb") as wf:
                        merge_prefix = [wf.readframes(wf.getnframes())]
                except Exception:
                    merge_prefix = []
                self._pending_merge_utt = None

            if self._capturing:
                # Already capturing: allow upgrading hold->toggle or vice-versa
                self._capture_mode = mode
                return True

            seg_id = self._alloc_segment_id_locked()
            self._capture_segment_id = seg_id
            self._capture_onset_ts = now
            self._capturing = True
            self._continuation_until = 0.0
            self._continuation_onset_chunks = 0
            self._continuation_chain_count = 0
            self._capture_source = source
            self._capture_mode = mode
            self._capture_chunks = merge_prefix + [b for _t, b in self._preroll[-3:]]  # ~300ms pre-roll if stream active
            self._capture_recent_rms = []
            self._capture_all_rms = []
            self._reset_vad_utterance_locked()
            self._capture_speech_sec = 0.0
            self._capture_trailing_silence_sec = 0.0
            self._capture_total_sec = 0.0
            self._capture_wake_keyword = ""
            self._capture_vp_score = None
            self._capture_stop_now = False
            self._capture_cancel_now = False
            self._ensure_stream_running_locked()

        if retired_merge_seg > 0:
            self._emit_capture_aborted(retired_merge_seg, "merged_into_next")
        self._emit_capture_started(seg_id, source)
        self._emit_state("listening_hold" if mode == "hold" else "listening_toggle", source)
        return True

    def switch_capture_to_hold(self) -> None:
        with self._lock:
            if self._capturing:
                self._capture_mode = "hold"
                src = self._capture_source
            else:
                return
        self._emit_state("listening_hold", src)

    def stop_capture(self, *, reason: str = "manual_stop") -> bool:
        """Finish current capture and emit utterance (e.g. hold released or second toggle press)."""
        utt: VoiceUtterance | None = None
        aborted_seg = 0
        with self._lock:
            if not self._capturing:
                return False
            cur_seg = self._capture_segment_id
            utt = self._finalize_capture_locked(reason=reason, decision=None)
            if utt is None:
                aborted_seg = cur_seg
            self._sync_stream_lifecycle_locked()
        if utt is not None:
            self._dispatch_utterance(utt)
        else:
            if aborted_seg > 0:
                self._emit_capture_aborted(aborted_seg, "empty")
            self._emit_state("idle", "empty")
        return True

    def cancel_capture(self) -> None:
        aborted_seg = 0
        with self._lock:
            self._cancel_merge_timer_locked()
            self._pending_merge_utt = None
            self._continuation_until = 0.0
            self._continuation_onset_chunks = 0
            self._continuation_chain_count = 0
            if not self._capturing:
                self._sync_stream_lifecycle_locked()
                return
            aborted_seg = self._capture_segment_id
            self._capture_segment_id = 0
            self._capturing = False
            self._capture_chunks = []
            self._capture_cancel_now = True
            self._sync_stream_lifecycle_locked()
        if aborted_seg > 0:
            self._emit_capture_aborted(aborted_seg, "cancelled")
        self._emit_state("idle", "cancelled")

    def clear_continuation_window(self) -> None:
        with self._lock:
            self._continuation_until = 0.0
            self._continuation_onset_chunks = 0
            self._continuation_chain_count = 0
            self._sync_stream_lifecycle_locked()

    def note_reply_finished(self) -> None:
        with self._lock:
            self._last_attention_ts = time.monotonic()

    def set_tts_speaking(self, speaking: bool, *, cooldown_sec: float = 0.6) -> None:
        """Inform VoiceDaemon when Skyboard itself is speaking via TTS to prevent self-echo triggers."""
        now = time.monotonic()
        with self._lock:
            self._tts_speaking = bool(speaking)
            if not speaking:
                cd = max(0.0, float(cooldown_sec))
                if cd <= 0.0:
                    self._tts_mute_until = 0.0
                else:
                    self._tts_mute_until = max(self._tts_mute_until, now + cd)

    def set_wake_enabled(self, enabled: bool) -> list[dict[str, Any]]:
        with self._lock:
            blk = None
            for b in self._base_blocks:
                if isinstance(b, AudioWakeWordBlock) and b.action == "wake":
                    blk = b
                    break
            if blk is None:
                blk = AudioWakeWordBlock(phrases=["哈基米"], enabled=enabled)
                self._base_blocks.insert(0, blk)
            else:
                blk.enabled = bool(enabled)
            self._sync_backends_locked()
            new_pref = self._configured_input_pref()
            dev_changed = new_pref != self._active_input_pref
            self._active_input_pref = new_pref
            if dev_changed:
                self._reset_vad_full_locked()
            if self._running:
                if dev_changed and self._stream_thread is not None and self._stream_thread.is_alive():
                    self._stop_stream_locked()
                self._sync_stream_lifecycle_locked()
            return [b.to_spec() for b in self._base_blocks]

    def set_attention_blocks(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        built = [build_audio_attention_block(s) for s in specs if isinstance(s, dict)]
        with self._lock:
            self._base_blocks = built
            self._sync_backends_locked()
            new_pref = self._configured_input_pref()
            dev_changed = new_pref != self._active_input_pref
            self._active_input_pref = new_pref
            if dev_changed:
                self._reset_vad_full_locked()
            if self._running:
                if dev_changed and self._stream_thread is not None and self._stream_thread.is_alive():
                    self._stop_stream_locked()
                self._sync_stream_lifecycle_locked()
            return [b.to_spec() for b in self._base_blocks]

    def manage_blocks(
        self,
        *,
        preset: str = "",
        add: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        clear_overlays: bool = False,
        clear_base: bool = False,
        layer: str = "overlay",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Manage Base (default) and Dynamic Overlay audio attention blocks cleanly at runtime."""
        ts = time.monotonic() if now is None else float(now)
        target_layer = "base" if str(layer or "overlay").strip().lower() == "base" else "overlay"
        with self._lock:
            self._prune_expired_locked(ts)
            if preset:
                self._base_blocks = make_audio_attention_preset(preset)
            if clear_base:
                self._base_blocks = []
            if clear_overlays:
                self._overlay_blocks = []
            if remove:
                rm_set = {str(x).strip() for x in remove if str(x).strip()}
                if target_layer == "base":
                    self._base_blocks = [b for b in self._base_blocks if b.name not in rm_set]
                else:
                    self._overlay_blocks = [b for b in self._overlay_blocks if b.name not in rm_set]
            added_names: list[str] = []
            if add:
                target_list = self._base_blocks if target_layer == "base" else self._overlay_blocks
                for spec in add:
                    if not isinstance(spec, dict):
                        continue
                    blk = build_audio_attention_block(spec)
                    if blk.ttl_s is not None:
                        blk._armed_at = ts
                    # Replace same-name block within the same layer so repeated agent updates stay clean
                    target_list[:] = [b for b in target_list if b.name != blk.name]
                    target_list.append(blk)
                    added_names.append(blk.name)
            self._sync_backends_locked()
            new_pref = self._configured_input_pref()
            dev_changed = new_pref != self._active_input_pref
            self._active_input_pref = new_pref
            if dev_changed:
                self._reset_vad_full_locked()
            if self._running:
                if dev_changed and self._stream_thread is not None and self._stream_thread.is_alive():
                    self._stop_stream_locked()
                self._sync_stream_lifecycle_locked()
            st = self.status(now=ts)
            st["added"] = added_names
            st["layer"] = target_layer
            return st

    def export_block_specs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [b.to_spec() for b in self._base_blocks]

    def export_overlay_specs(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            return [b.describe(now) for b in self._overlay_blocks]

    def status(self, *, now: float | None = None) -> dict[str, Any]:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune_expired_locked(ts)
            wake_blk = self._get_wake_block_locked()
            vp_blk = self._get_voiceprint_block_locked()
            eot_blk = self._get_eot_block_locked()
            boost_blk = self._get_boost_block_locked()
            kws_entries = self._collect_kws_entries_locked()
            suppressed, allow_int, sup_reason = self._get_active_suppress_locked(ts)
            wake_phrases = [p for p, _, _, b in kws_entries if b.action == "wake"]
            interrupt_phrases = [p for p, _, _, b in kws_entries if b.action == "interrupt"]
            stop_phrases = [p for p, _, _, b in kws_entries if b.action == "stop"]
            return {
                "enabled": bool(self._voice_cfg().get("enabled", True)),
                "stream_running": bool(self._stream_thread and self._stream_thread.is_alive()),
                "input_device": self._configured_input_pref() or "default",
                "active_input_device_id": self._active_input_device_id,
                "active_input_device_name": self._active_input_device_name,
                "capturing": self._capturing,
                "capture_mode": self._capture_mode if self._capturing else "",
                "kws_ready": self._kws is not None,
                "kws_error": self._kws_error,
                "wake_enabled": bool(wake_phrases and self._kws is not None),
                "wake_phrases": wake_phrases,
                "interrupt_phrases": interrupt_phrases,
                "stop_phrases": stop_phrases,
                "suppressed": suppressed,
                "suppress_allow_interrupt": allow_int,
                "suppress_reason": sup_reason,
                "followup_enabled": bool(boost_blk and boost_blk.allow_followup_without_wake),
                "speaker_ready": self._speaker is not None or (
                    _discover_speaker_model_path(self.root, str(self._voice_cfg().get("voiceprint_model_path") or "")) is not None
                ),
                "speaker_error": self._speaker_error,
                "voiceprint_gate_enabled": bool(vp_blk and vp_blk.enabled),
                "voiceprint_threshold": vp_blk.threshold if vp_blk else 0.58,
                "voiceprint": self._voiceprint.status(),
                "silence_debounce_sec": eot_blk.silence_debounce_sec,
                "dynamic_vad": eot_blk.dynamic_vad,
                "vad_backend": (
                    "silero_onnx"
                    if self._silero_vad is not None
                    else ("adaptive_rms" if eot_blk.dynamic_vad else "static_rms")
                ),
                "eot_backend": "smart_turn_v3_onnx" if self._smart_turn is not None else "statistical",
                "vad_model_error": self._silero_vad_error,
                "eot_model_error": self._smart_turn_error,
                "noise_floor_rms": round(self._vad.noise_floor, 5),
                "effective_vad_threshold": round(self._vad.last_threshold, 5),
                "continuation_window_sec": self._continuation_window_sec_locked(),
                "continuation_watching": bool(self._continuation_until > 0.0 and ts < self._continuation_until),
                "eot_block": eot_blk.describe(ts),
                "eot_stats": self._eot.summary(),
                "blocks": [b.describe(ts) for b in self._base_blocks],
                "overlay_blocks": [b.describe(ts) for b in self._overlay_blocks],
            }

    # --- iPad-style Voiceprint Enrollment & Live Verification ---

    def _capture_short_clip_sync(self, max_sec: float = 4.0) -> tuple[bytes, float, float]:
        """Record one spoken utterance synchronously for voiceprint enrollment/testing."""
        with self._lock:
            if self._capturing:
                raise RuntimeError("Voice capture already in progress")
            self._enrolling = True
            self._enroll_chunks = []
            self._enroll_max_sec = max(1.5, min(8.0, float(max_sec)))
            self._enroll_event.clear()
            self._ensure_stream_running_locked()
        try:
            self._enroll_event.wait(timeout=self._enroll_max_sec + 2.5)
            with self._lock:
                pcm = b"".join(self._enroll_chunks)
                self._enroll_chunks = []
        finally:
            with self._lock:
                self._enrolling = False
                self._sync_stream_lifecycle_locked()
        dur = len(pcm) / float(self.SAMPLE_RATE * self.CHANNELS * 2) if pcm else 0.0
        rms = _pcm16_rms(pcm) if pcm else 0.0
        return pcm, dur, rms

    def enroll_voiceprint_from_pcm(self, pcm16: bytes, *, label: str = "") -> dict[str, Any]:
        dur = len(pcm16) / float(self.SAMPLE_RATE * self.CHANNELS * 2) if pcm16 else 0.0
        rms = _pcm16_rms(pcm16) if pcm16 else 0.0
        if dur < 0.35 or rms < 0.005:
            return {
                "ok": False,
                "error": "未检测到清晰人声，请靠近麦克风清晰说出唤醒词",
                "duration_sec": round(dur, 2),
                "rms": round(rms, 4),
            }
        with self._lock:
            sp = self._ensure_speaker_backend_locked()
            sp_err = self._speaker_error
        if sp is None:
            return {"ok": False, "error": sp_err or "声纹模型未就绪"}
        emb = sp.extract(pcm16)
        if emb is None:
            return {"ok": False, "error": "音频过短，无法提取声纹特征"}
        res = self._voiceprint.add_sample(emb, duration_sec=dur, rms=rms, label=label)
        # Auto-enable voiceprint gate once recommended samples are enrolled
        if res["ready"]:
            with self._lock:
                vp_blk = self._get_voiceprint_block_locked()
                if vp_blk is not None:
                    vp_blk.enabled = True
        return {
            "ok": True,
            **res,
            "duration_sec": round(dur, 2),
            "rms": round(rms, 4),
            "blocks": self.export_block_specs(),
        }

    def enroll_voiceprint_live(self, *, max_sec: float = 4.0, label: str = "") -> dict[str, Any]:
        try:
            pcm, _dur, _rms = self._capture_short_clip_sync(max_sec=max_sec)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        return self.enroll_voiceprint_from_pcm(pcm, label=label)

    def test_voiceprint_from_pcm(self, pcm16: bytes) -> dict[str, Any]:
        dur = len(pcm16) / float(self.SAMPLE_RATE * self.CHANNELS * 2) if pcm16 else 0.0
        rms = _pcm16_rms(pcm16) if pcm16 else 0.0
        if not self._voiceprint.is_enrolled:
            return {"ok": False, "error": "尚未录入声纹，请先完成 3 遍录入"}
        if dur < 0.30 or rms < 0.004:
            return {"ok": False, "error": "未检测到清晰人声"}
        with self._lock:
            sp = self._ensure_speaker_backend_locked()
            sp_err = self._speaker_error
            vp_blk = self._get_voiceprint_block_locked()
            thresh = vp_blk.threshold if vp_blk else 0.58
        if sp is None:
            return {"ok": False, "error": sp_err or "声纹模型未就绪"}
        emb = sp.extract(pcm16)
        if emb is None:
            return {"ok": False, "error": "声纹提取失败"}
        score = self._voiceprint.score(emb)
        passed = bool(score is not None and score >= thresh)
        return {
            "ok": True,
            "score": round(float(score or 0.0), 3),
            "threshold": thresh,
            "passed": passed,
            "duration_sec": round(dur, 2),
            "rms": round(rms, 4),
        }

    def test_voiceprint_live(self, *, max_sec: float = 4.0) -> dict[str, Any]:
        try:
            pcm, _dur, _rms = self._capture_short_clip_sync(max_sec=max_sec)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        return self.test_voiceprint_from_pcm(pcm)

    def clear_voiceprint(self) -> dict[str, Any]:
        self._voiceprint.clear()
        with self._lock:
            vp_blk = self._get_voiceprint_block_locked()
            if vp_blk is not None:
                vp_blk.enabled = False
            blocks = [b.to_spec() for b in self._base_blocks]
        return {"ok": True, "voiceprint": self._voiceprint.status(), "blocks": blocks}

    # --- Core chunk processor (pure Python -> 100% unit-testable on Linux!) ---

    def process_pcm_chunk(self, pcm16: bytes, *, now: float | None = None) -> dict[str, Any]:
        """Feed one 16kHz mono PCM16 chunk through the audio attention blocks & capture FSM."""
        if not pcm16:
            return {"state": "noop"}
        ts = time.monotonic() if now is None else float(now)
        samples = np.frombuffer(pcm16, dtype="<i2")
        if samples.size == 0:
            return {"state": "noop"}
        dur = samples.size / float(self.SAMPLE_RATE * self.CHANNELS)
        f32 = samples.astype(np.float32) / 32768.0
        rms = float(math.sqrt(float(np.mean(f32 * f32))))
        peak = float(np.max(np.abs(f32)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(f32))))) if f32.size > 1 else 0.0
        chunk = AudioChunkInfo(ts=ts, pcm16=pcm16, sample_rate=self.SAMPLE_RATE, rms=rms, peak=peak, zcr=zcr, duration_sec=dur)

        utterance_to_emit: VoiceUtterance | None = None
        rejected_notice: tuple[str, str] | None = None
        interrupt_notice: tuple[str, str] | None = None
        continuation_notice: tuple[float, int] | None = None
        capture_started_notice: tuple[int, str] | None = None
        capture_aborted_notice: tuple[int, str] | None = None
        sync_lifecycle_after = False
        state_event: tuple[str, str] | None = None
        result_tag = "idle"

        # Pre-compute neural VAD outside `self._lock` so ONNX inference never blocks UI/control threads
        pre_silero_prob: float | None = None
        with self._lock:
            silero_ref = self._silero_vad if (
                not self._enrolling
                and (self._capturing or (self._continuation_until > 0.0 and ts < self._continuation_until))
            ) else None
        if silero_ref is not None:
            try:
                pre_silero_prob = float(silero_ref.process_pcm16(pcm16))
            except Exception:
                pre_silero_prob = None

        smart_turn_job: tuple[Any, bytes, int, float, float] | None = None
        pending_eot_eval: tuple[AudioEndOfTurnBlock, float, float] | None = None

        with self._lock:
            # 1. Enrollment mode takes exclusive priority over KWS/capture
            if self._enrolling:
                eot_blk = self._get_eot_block_locked()
                self._enroll_chunks.append(pcm16)
                tot = sum(len(c) for c in self._enroll_chunks) / float(self.SAMPLE_RATE * 2)
                # Detect speech then 0.65s trailing silence, or max_sec
                if tot >= self._enroll_max_sec:
                    self._enroll_event.set()
                else:
                    # Simple inline VAD for snappy enrollment stop
                    speech_chunks = [c for c in self._enroll_chunks if _pcm16_rms(c) >= eot_blk.vad_threshold]
                    if len(speech_chunks) >= 3:
                        tail = self._enroll_chunks[-6:]
                        if len(tail) >= 6 and all(_pcm16_rms(c) < eot_blk.vad_threshold for c in tail):
                            self._enroll_event.set()
                return {"state": "enrolling", "rms": rms}

            # Prune expired dynamic overlays before evaluating audio attention blocks
            self._prune_expired_locked(ts)

            # Maintain timestamped pre-roll ring
            self._preroll.append((ts, pcm16))
            if len(self._preroll) > self._preroll_max_chunks:
                self._preroll = self._preroll[-self._preroll_max_chunks :]

            # Compute audio attention sensitivity multiplier
            sensitivity = 1.0
            boost_blk = self._get_boost_block_locked()
            if boost_blk is not None:
                sensitivity = boost_blk.multiplier(ts, self._last_attention_ts)

            # Helper to match KWS keyword back to its owning AudioWakeWordBlock
            kws_entries = self._collect_kws_entries_locked()
            phrase_to_block: dict[str, AudioWakeWordBlock] = {p: blk for p, _, _, blk in kws_entries}
            has_interrupt_or_stop = any(blk.action in ("interrupt", "stop") for _, _, _, blk in kws_entries)

            def _check_vp_for_block(target_blk: AudioWakeWordBlock) -> tuple[bool, float | None, str]:
                vp_blk = self._get_voiceprint_block_locked()
                if target_blk.require_voiceprint is False:
                    return True, None, "vp_skipped_by_block"
                if vp_blk is None or not vp_blk.enabled:
                    if target_blk.require_voiceprint is True and self._voiceprint.is_enrolled:
                        pass
                    else:
                        return True, None, "gate_disabled"
                wake_pcm = b"".join(b for _t, b in self._preroll[-14:])
                vp_score_local: float | None = None
                sp = self._ensure_speaker_backend_locked()
                if sp is not None and self._voiceprint.is_enrolled:
                    # Release self._lock during speaker embedding extraction so UI/control calls never stall
                    self._lock.release()
                    try:
                        emb = sp.extract(wake_pcm)
                    except Exception:
                        emb = None
                    finally:
                        self._lock.acquire()
                    if emb is not None:
                        try:
                            vp_score_local = self._voiceprint.score(emb)
                        except Exception:
                            vp_score_local = None
                if vp_blk is not None and vp_blk.enabled:
                    ok_vp, reason_vp = vp_blk.evaluate_score(
                        vp_score_local,
                        has_enrolled=self._voiceprint.is_enrolled,
                        sensitivity=sensitivity,
                    )
                    return ok_vp, vp_score_local, reason_vp
                return True, vp_score_local, "gate_disabled"

            # 2. Active utterance capture mode
            if self._capturing:
                eot_blk = self._get_eot_block_locked()
                rms_is_sp, eff_vad_thr, _floor_now = self._vad.update_and_classify(
                    rms,
                    dynamic=eot_blk.dynamic_vad,
                    fallback_threshold=eot_blk.vad_threshold,
                    snr_ratio=eot_blk.vad_snr_ratio,
                )
                is_sp = rms_is_sp
                if self._silero_vad is not None and pre_silero_prob is not None:
                    self._capture_last_vad_prob = pre_silero_prob
                    # Hysteresis: 0.45 to enter speech, 0.35 to stay in speech
                    sp_thr = 0.35 if (self._capture_speech_sec > 0.0 and self._capture_trailing_silence_sec == 0.0) else 0.45
                    is_sp = pre_silero_prob >= sp_thr
                self._capture_chunks.append(pcm16)
                self._capture_recent_rms.append(rms)
                self._capture_all_rms.append(rms)
                if len(self._capture_recent_rms) > 12:
                    self._capture_recent_rms = self._capture_recent_rms[-12:]
                self._capture_total_sec += dur
                if is_sp:
                    self._capture_speech_sec += dur
                    self._capture_trailing_silence_sec = 0.0
                    self._last_smart_turn_check_silence = -1.0
                    self._capture_last_eot_prob = None
                elif self._capture_speech_sec > 0.0:
                    self._capture_trailing_silence_sec += dur

                # Check dynamic interrupt/stop keywords while capturing (skipped in explicit PTT hold mode:
                # while the user is actively holding the voice key, release is the sole stop boundary)
                kws_hit_cap = ""
                if self._capture_mode != "hold" and has_interrupt_or_stop and self._kws is not None:
                    try:
                        kws_hit_cap = str(self._kws.feed(pcm16) or "").strip()
                    except Exception:
                        kws_hit_cap = ""
                hit_blk_cap = phrase_to_block.get(kws_hit_cap) if kws_hit_cap else None
                if hit_blk_cap is not None and hit_blk_cap.can_fire(ts):
                    if hit_blk_cap.action == "interrupt":
                        ok_vp, vp_sc, vp_rsn = _check_vp_for_block(hit_blk_cap)
                        if ok_vp:
                            hit_blk_cap.record_fire(ts, kws_hit_cap, {"voiceprint_score": vp_sc, "vp_reason": vp_rsn})
                            if self._capture_segment_id > 0:
                                capture_aborted_notice = (self._capture_segment_id, "interrupted")
                                self._capture_segment_id = 0
                            self._capturing = False
                            self._capture_chunks = []
                            self._capture_all_rms = []
                            self._capture_cancel_now = True
                            if self._kws is not None and hasattr(self._kws, "reset"):
                                self._kws.reset()
                            interrupt_notice = (kws_hit_cap, hit_blk_cap.name)
                            state_event = ("idle", f"interrupted:{kws_hit_cap}")
                            result_tag = "interrupted"
                            self._prune_expired_locked(ts)
                        else:
                            rejected_notice = (kws_hit_cap, vp_rsn)
                    elif hit_blk_cap.action == "stop" and self._capture_speech_sec >= eot_blk.min_speech_sec:
                        hit_blk_cap.record_fire(ts, kws_hit_cap)
                        if eot_blk.once:
                            eot_blk.active = False
                        cur_seg = self._capture_segment_id
                        utterance_to_emit = self._finalize_capture_locked(
                            reason=f"stop_phrase:{kws_hit_cap}",
                            decision=None,
                            now=ts,
                        )
                        if utterance_to_emit is None and cur_seg > 0:
                            capture_aborted_notice = (cur_seg, "empty")
                        result_tag = "committed"
                        self._prune_expired_locked(ts)

                if result_tag == "idle":
                    max_rec = float(self._voice_cfg().get("max_record_sec", 30.0) or 30.0)
                    eff_max_rec = eot_blk.max_record_sec if eot_blk.max_record_sec is not None else max_rec
                    if self._capture_mode == "hold":
                        if self._capture_total_sec >= eff_max_rec:
                            if eot_blk.once:
                                eot_blk.active = False
                            cur_seg = self._capture_segment_id
                            utterance_to_emit = self._finalize_capture_locked(
                                reason="max_duration",
                                decision=None,
                                now=ts,
                            )
                            if utterance_to_emit is None and cur_seg > 0:
                                capture_aborted_notice = (cur_seg, "empty")
                            result_tag = "committed"
                        else:
                            result_tag = "capturing_hold"
                    else:
                        # Optional neural semantic EOT (Smart Turn v3) — defer inference OUTSIDE `self._lock`!
                        if (
                            self._smart_turn is not None
                            and self._capture_speech_sec >= eot_blk.min_speech_sec
                            and self._capture_trailing_silence_sec >= 0.25
                            and (
                                self._last_smart_turn_check_silence < 0.0
                                or (self._capture_trailing_silence_sec - self._last_smart_turn_check_silence) >= 0.18
                            )
                        ):
                            smart_turn_job = (
                                self._smart_turn,
                                b"".join(self._capture_chunks[-80:]),
                                self._capture_segment_id,
                                self._capture_trailing_silence_sec,
                                eff_max_rec,
                            )
                            pending_eot_eval = (eot_blk, eff_max_rec, eff_vad_thr)
                        else:
                            dec = self._eot.evaluate(
                                speech_sec=self._capture_speech_sec,
                                trailing_silence_sec=self._capture_trailing_silence_sec,
                                total_sec=self._capture_total_sec,
                                recent_rms=self._capture_recent_rms,
                                block=eot_blk,
                                max_record_sec=eff_max_rec,
                                is_wake_source=(self._capture_source == "wake_word"),
                                eff_vad_threshold=eff_vad_thr,
                                smart_turn_prob=self._capture_last_eot_prob,
                            )
                            if dec.should_commit:
                                if eot_blk.once:
                                    eot_blk.active = False
                                cur_seg = self._capture_segment_id
                                utterance_to_emit = self._finalize_capture_locked(
                                    reason=dec.reason,
                                    decision=dec,
                                    now=ts,
                                )
                                if utterance_to_emit is None:
                                    if cur_seg > 0:
                                        capture_aborted_notice = (cur_seg, dec.reason or "empty")
                                    if dec.reason == "no_speech_timeout":
                                        state_event = ("idle", "empty")
                                result_tag = "committed" if utterance_to_emit is not None else "no_speech_timeout"
                                self._prune_expired_locked(ts)
                            else:
                                result_tag = "capturing_vad"

            else:
                # 3. Idle continuous monitoring: keep dynamic noise floor calibrated continuously!
                eot_idle = self._get_eot_block_locked()
                _idle_sp, eff_idle_thr, _idle_floor = self._vad.update_and_classify(
                    rms,
                    dynamic=eot_idle.dynamic_vad,
                    fallback_threshold=eot_idle.vad_threshold,
                    snr_ratio=eot_idle.vad_snr_ratio,
                )
                if self._continuation_until > 0.0 and ts >= self._continuation_until:
                    self._continuation_until = 0.0
                    self._continuation_onset_chunks = 0
                    self._continuation_chain_count = 0
                    sync_lifecycle_after = True

                suppressed, allow_interrupt, _sup_reason = self._get_active_suppress_locked(ts)
                if suppressed:
                    self._continuation_onset_chunks = 0
                kws_hit = ""
                if kws_entries and self._kws is not None and (not suppressed or allow_interrupt):
                    try:
                        kws_hit = str(self._kws.feed(pcm16) or "").strip()
                    except Exception:
                        kws_hit = ""

                hit_blk = phrase_to_block.get(kws_hit) if kws_hit else None
                if hit_blk is not None and hit_blk.can_fire(ts):
                    if hit_blk.action == "interrupt" and (not suppressed or allow_interrupt):
                        ok_vp, vp_sc, vp_rsn = _check_vp_for_block(hit_blk)
                        if ok_vp:
                            hit_blk.record_fire(ts, kws_hit, {"voiceprint_score": vp_sc, "vp_reason": vp_rsn})
                            interrupt_notice = (kws_hit, hit_blk.name)
                            result_tag = "interrupted"
                            self._prune_expired_locked(ts)
                        else:
                            rejected_notice = (kws_hit, vp_rsn)
                            result_tag = "wake_rejected"
                    elif hit_blk.action == "wake" and not suppressed:
                        ok_vp, vp_sc, vp_rsn = _check_vp_for_block(hit_blk)
                        if ok_vp:
                            hit_blk.record_fire(ts, kws_hit, {"voiceprint_score": vp_sc, "vp_reason": vp_rsn})
                            seg_id = self._alloc_segment_id_locked()
                            self._capture_segment_id = seg_id
                            self._capture_onset_ts = ts
                            self._capturing = True
                            self._continuation_until = 0.0
                            self._continuation_onset_chunks = 0
                            self._continuation_chain_count = 0
                            self._capture_source = "wake_word"
                            self._capture_mode = "wake"
                            self._capture_chunks = []
                            self._capture_recent_rms = []
                            self._capture_all_rms = []
                            self._reset_vad_utterance_locked()
                            self._capture_speech_sec = 0.0
                            self._capture_trailing_silence_sec = 0.0
                            self._capture_total_sec = 0.0
                            self._capture_wake_keyword = kws_hit
                            self._capture_vp_score = vp_sc
                            capture_started_notice = (seg_id, "wake_word")
                            state_event = ("listening_wake", kws_hit)
                            result_tag = "wake_triggered"
                            self._prune_expired_locked(ts)
                        else:
                            rejected_notice = (kws_hit, vp_rsn)
                            result_tag = "wake_rejected"
                    elif suppressed:
                        result_tag = "suppressed"

                elif not suppressed and self._continuation_until > 0.0 and ts < self._continuation_until:
                    # Guard continuation against faint ambient murmur / ASR hallucinations:
                    # require clearly audible speech energy AND (when Silero is active) high speech prob
                    # for 3 consecutive chunks (300ms), and cap auto-continuation chain length.
                    cont_thr = max(eff_idle_thr * 1.60, 0.006)
                    cont_hit = rms >= cont_thr
                    if self._silero_vad is not None and pre_silero_prob is not None:
                        cont_hit = pre_silero_prob >= 0.68 and rms >= max(eff_idle_thr * 1.45, 0.0055)
                    if cont_hit:
                        self._continuation_onset_chunks += 1
                        if self._continuation_onset_chunks >= 3:
                            gap_sec = max(0.0, ts - self._continuation_commit_ts)
                            commit_ts = self._continuation_commit_ts
                            self._continuation_until = 0.0
                            self._continuation_onset_chunks = 0
                            self._continuation_chain_count += 1
                            if self._last_commit_reason == "silence_debounce":
                                self._eot.record_barge_in(gap_sec, trigger_source="continuation")
                            seg_id = self._alloc_segment_id_locked()
                            self._capture_segment_id = seg_id
                            self._capture_onset_ts = ts
                            self._capturing = True
                            self._capture_source = "continuation"
                            self._capture_mode = "wake"
                            # Strictly exclude audio from prior segment (chunk_ts <= commit_ts); keep <= 3 chunks (300ms)
                            fresh_preroll = [b for t_c, b in self._preroll[-3:] if t_c > commit_ts]
                            if not fresh_preroll:
                                fresh_preroll = [pcm16]
                            self._capture_chunks = fresh_preroll
                            self._capture_recent_rms = [rms]
                            self._capture_all_rms = [rms]
                            self._reset_vad_utterance_locked()
                            # Do NOT inflate speech_sec from pre-roll silence; count only the confirmed onset chunk
                            self._capture_speech_sec = dur
                            self._capture_trailing_silence_sec = 0.0
                            self._capture_total_sec = dur
                            self._capture_wake_keyword = ""
                            self._capture_vp_score = None
                            continuation_notice = (gap_sec, seg_id)
                            state_event = ("listening_continuation", f"{gap_sec:.1f}s")
                            result_tag = "continuation_triggered"
                    else:
                        self._continuation_onset_chunks = 0

                elif not suppressed and boost_blk is not None and boost_blk.in_followup_window(ts, self._last_attention_ts):
                    followup_hit = rms >= max(eff_idle_thr * 1.25, 0.0045)
                    if self._silero_vad is not None and pre_silero_prob is not None:
                        followup_hit = pre_silero_prob >= 0.60 and rms >= max(eff_idle_thr * 1.20, 0.004)
                    if followup_hit:
                        if boost_blk.once:
                            boost_blk.active = False
                        seg_id = self._alloc_segment_id_locked()
                        self._capture_segment_id = seg_id
                        self._capture_onset_ts = ts
                        self._capturing = True
                        self._capture_source = "followup"
                        self._capture_mode = "wake"
                        self._capture_chunks = [b for _t, b in self._preroll[-3:]]
                        self._capture_recent_rms = [rms]
                        self._capture_all_rms = [rms]
                        self._reset_vad_utterance_locked()
                        self._capture_speech_sec = dur
                        self._capture_trailing_silence_sec = 0.0
                        self._capture_total_sec = dur
                        self._capture_wake_keyword = ""
                        self._capture_vp_score = None
                        capture_started_notice = (seg_id, "followup")
                        state_event = ("listening_followup", "followup_boost")
                        result_tag = "followup_triggered"
                        self._prune_expired_locked(ts)

                elif not suppressed:
                    for b in self._effective_blocks_locked():
                        if isinstance(b, AudioEnergySpikeBlock):
                            trig = b.check(chunk, sensitivity=sensitivity)
                            if trig is not None:
                                seg_id = self._alloc_segment_id_locked()
                                self._capture_segment_id = seg_id
                                self._capture_onset_ts = ts
                                self._capturing = True
                                self._capture_source = "energy_spike"
                                self._capture_mode = "wake"
                                self._capture_chunks = [b_pcm for _t, b_pcm in self._preroll[-3:]]
                                self._capture_recent_rms = [rms]
                                self._capture_all_rms = [rms]
                                self._reset_vad_utterance_locked()
                                self._capture_speech_sec = dur
                                self._capture_trailing_silence_sec = 0.0
                                self._capture_total_sec = dur
                                self._capture_wake_keyword = ""
                                self._capture_vp_score = None
                                capture_started_notice = (seg_id, "energy_spike")
                                state_event = ("listening_wake", b.name)
                                result_tag = "energy_triggered"
                                self._prune_expired_locked(ts)
                                break

        # Run deferred Smart Turn v3 inference completely OUTSIDE `self._lock`, then re-acquire & evaluate
        if smart_turn_job is not None and pending_eot_eval is not None:
            st_ref, win_pcm, cap_seg_id, cap_sil_sec, _ = smart_turn_job
            eot_blk_p, eff_max_rec_p, eff_vad_thr_p = pending_eot_eval
            st_res: tuple[float, float] | None = None
            try:
                p_st, st_ms = st_ref.predict_pcm16(win_pcm)
                st_res = (float(p_st), float(st_ms))
            except Exception:
                st_res = None
            with self._lock:
                if self._capturing and self._capture_segment_id == cap_seg_id:
                    if st_res is not None:
                        self._capture_last_eot_prob = st_res[0]
                        self._capture_last_eot_ms = st_res[1]
                        self._last_smart_turn_check_silence = cap_sil_sec
                    dec = self._eot.evaluate(
                        speech_sec=self._capture_speech_sec,
                        trailing_silence_sec=self._capture_trailing_silence_sec,
                        total_sec=self._capture_total_sec,
                        recent_rms=self._capture_recent_rms,
                        block=eot_blk_p,
                        max_record_sec=eff_max_rec_p,
                        is_wake_source=(self._capture_source == "wake_word"),
                        eff_vad_threshold=eff_vad_thr_p,
                        smart_turn_prob=self._capture_last_eot_prob,
                    )
                    if dec.should_commit:
                        if eot_blk_p.once:
                            eot_blk_p.active = False
                        cur_seg = self._capture_segment_id
                        utterance_to_emit = self._finalize_capture_locked(
                            reason=dec.reason,
                            decision=dec,
                            now=ts,
                        )
                        if utterance_to_emit is None:
                            if cur_seg > 0:
                                capture_aborted_notice = (cur_seg, dec.reason or "empty")
                            if dec.reason == "no_speech_timeout":
                                state_event = ("idle", "empty")
                        result_tag = "committed" if utterance_to_emit is not None else "no_speech_timeout"
                        self._prune_expired_locked(ts)
                    else:
                        result_tag = "capturing_vad"

        if capture_started_notice is not None:
            self._emit_capture_started(capture_started_notice[0], capture_started_notice[1])
        if continuation_notice is not None:
            self._emit_continuation_started(continuation_notice[0], continuation_notice[1])
        if capture_aborted_notice is not None:
            self._emit_capture_aborted(capture_aborted_notice[0], capture_aborted_notice[1])
        if state_event is not None:
            self._emit_state(state_event[0], state_event[1])
        if interrupt_notice is not None and self.on_interrupt is not None:
            try:
                self.on_interrupt(interrupt_notice[0], interrupt_notice[1])
            except Exception:
                pass
        if rejected_notice is not None and self.on_wake_rejected is not None:
            try:
                self.on_wake_rejected(rejected_notice[0], rejected_notice[1])
            except Exception:
                pass
        if utterance_to_emit is not None:
            self._dispatch_utterance(utterance_to_emit)
            with self._lock:
                self._sync_stream_lifecycle_locked(now=ts)
        elif sync_lifecycle_after:
            with self._lock:
                self._sync_stream_lifecycle_locked(now=ts)

        return {"state": result_tag, "rms": round(rms, 4)}

    def _finalize_capture_locked(
        self,
        *,
        reason: str,
        decision: EotDecision | None,
        now: float | None = None,
    ) -> VoiceUtterance | None:
        self._capturing = False
        seg_id = self._capture_segment_id
        onset_ts = self._capture_onset_ts
        self._capture_segment_id = 0
        self._capture_onset_ts = 0.0
        pcm = b"".join(self._capture_chunks)
        src = self._capture_source
        speech_s = self._capture_speech_sec
        trailing_s = self._capture_trailing_silence_sec
        all_rms = list(self._capture_all_rms)
        wake_kw = self._capture_wake_keyword
        vp_score = self._capture_vp_score
        eot_blk = self._get_eot_block_locked()
        self._capture_chunks = []
        self._capture_recent_rms = []
        self._capture_all_rms = []
        self._capture_speech_sec = 0.0
        self._capture_trailing_silence_sec = 0.0
        self._capture_total_sec = 0.0
        self._capture_wake_keyword = ""
        self._capture_vp_score = None
        last_vad_prob = self._capture_last_vad_prob
        last_eot_prob = self._capture_last_eot_prob
        last_eot_ms = self._capture_last_eot_ms
        self._reset_vad_utterance_locked()
        if self._kws is not None and hasattr(self._kws, "reset"):
            self._kws.reset()

        commit_mono = time.monotonic()
        ts = commit_mono if now is None else float(now)
        speech_end_mono = max(0.0, commit_mono - (trailing_s if reason == "silence_debounce" else 0.0))

        def _arm_continuation_if_eligible() -> None:
            cw = self._continuation_window_sec_locked()
            if (
                cw > 0.05
                and src != "palette"
                and reason in ("silence_debounce", "wake_only", "max_duration")
                and self._continuation_chain_count < 2
            ):
                self._continuation_commit_ts = ts
                self._continuation_until = ts + cw
                self._continuation_onset_chunks = 0
            else:
                self._continuation_until = 0.0
                self._continuation_onset_chunks = 0

        def _quantiles(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"rms_p10": 0.0, "rms_p50": 0.0, "rms_p90": 0.0, "rms_max": 0.0}
            s = sorted(vals)
            n = len(s)
            return {
                "rms_p10": round(s[min(n - 1, int(n * 0.10))], 5),
                "rms_p50": round(s[min(n - 1, int(n * 0.50))], 5),
                "rms_p90": round(s[min(n - 1, int(n * 0.90))], 5),
                "rms_max": round(s[-1], 5),
            }

        audio_stats = {
            "device": self._active_input_device_name or self._configured_input_pref() or "default",
            "dynamic_vad": bool(eot_blk.dynamic_vad),
            "vad_backend": (
                "silero_onnx"
                if self._silero_vad is not None
                else ("adaptive_rms" if eot_blk.dynamic_vad else "static_rms")
            ),
            "eot_backend": "smart_turn_v3_onnx" if self._smart_turn is not None else "statistical",
            "noise_floor_rms": round(self._vad.noise_floor, 5),
            "effective_vad_threshold": round(self._vad.last_threshold, 5),
            "trailing_silence_sec": round(trailing_s, 3),
            "effective_debounce_sec": round(decision.effective_debounce_sec, 3) if decision is not None else 0.0,
            **_quantiles(all_rms),
        }
        if last_vad_prob is not None:
            audio_stats["last_vad_prob"] = round(float(last_vad_prob), 4)
        if last_eot_prob is not None:
            audio_stats["smart_turn_prob"] = round(float(last_eot_prob), 4)
            audio_stats["smart_turn_infer_ms"] = round(float(last_eot_ms), 2)

        dur = len(pcm) / float(self.SAMPLE_RATE * self.CHANNELS * 2) if pcm else 0.0
        rms = _pcm16_rms(pcm) if pcm else 0.0

        # Bare wake-word ("哈基米" followed by silence): emit a valid wake_only utterance instead of dropping!
        if reason == "wake_only" and wake_kw:
            self._last_commit_ts = ts
            self._last_commit_source = src
            self._last_commit_reason = "wake_only"
            _arm_continuation_if_eligible()
            return VoiceUtterance(
                source=src,
                wav_bytes=b"",
                duration_sec=round(dur, 3),
                speech_sec=round(speech_s, 3),
                rms=round(rms, 4),
                stop_reason="wake_only",
                wake_keyword=wake_kw,
                voiceprint_score=vp_score,
                eot_decision=decision,
                speech_end_mono=commit_mono,
                commit_mono=commit_mono,
                audio_stats=audio_stats,
                segment_id=seg_id,
                onset_ts=onset_ts,
            )

        if not pcm or reason == "no_speech_timeout":
            self._continuation_until = 0.0
            self._continuation_onset_chunks = 0
            return None
        min_rms_floor = max(0.0018, self._vad.noise_floor * 1.4) if eot_blk.dynamic_vad else 0.004
        if reason == "hold_release":
            # Explicit push-to-talk hold: blindly send everything recorded until release
            # (never reject soft speech on VAD/RMS gate; only drop <0.15s or dead digital zero).
            if dur < 0.15 or rms < 1e-6:
                self._continuation_until = 0.0
                self._continuation_onset_chunks = 0
                return None
        elif dur < 0.15 or (speech_s <= 0.0 and rms < min_rms_floor):
            self._continuation_until = 0.0
            self._continuation_onset_chunks = 0
            return None
        wav_bytes = _pcm16_to_wav_bytes(pcm, sample_rate=self.SAMPLE_RATE, channels=self.CHANNELS)
        self._last_commit_ts = ts
        self._last_commit_source = src
        self._last_commit_reason = reason
        _arm_continuation_if_eligible()
        return VoiceUtterance(
            source=src,
            wav_bytes=wav_bytes,
            duration_sec=round(dur, 3),
            speech_sec=round(speech_s, 3),
            rms=round(rms, 4),
            stop_reason=reason,
            wake_keyword=wake_kw,
            voiceprint_score=vp_score,
            eot_decision=decision,
            speech_end_mono=speech_end_mono,
            commit_mono=commit_mono,
            audio_stats=audio_stats,
            segment_id=seg_id,
            onset_ts=onset_ts,
        )

    def _cancel_merge_timer_locked(self) -> None:
        t = self._pending_merge_timer
        self._pending_merge_timer = None
        if t is not None:
            try:
                t.cancel()
            except Exception:
                pass

    def _dispatch_utterance(self, utt: VoiceUtterance) -> None:
        # Optional brief merge window on VAD commits so user can immediately continue speaking
        merge_sec = float(self._voice_cfg().get("utterance_merge_sec", 0.0) or 0.0)
        if utt.stop_reason == "silence_debounce" and merge_sec > 0.05 and utt.source != "palette":
            with self._lock:
                self._cancel_merge_timer_locked()
                self._pending_merge_utt = utt
                tmr = threading.Timer(merge_sec, self._flush_pending_merge)
                tmr.daemon = True
                self._pending_merge_timer = tmr
                tmr.start()
            self._emit_state("debouncing", f"{merge_sec:.1f}s")
            return
        self._emit_utterance_now(utt)

    def _flush_pending_merge(self) -> None:
        with self._lock:
            utt = self._pending_merge_utt
            self._pending_merge_utt = None
            self._pending_merge_timer = None
        if utt is not None:
            self._emit_utterance_now(utt)

    def _emit_utterance_now(self, utt: VoiceUtterance) -> None:
        self._emit_state("transcribing", utt.source)
        cb = self.on_utterance
        if cb is not None:
            threading.Thread(
                target=self._safe_emit_cb,
                args=(cb, utt),
                name="skyboard-voice-dispatch",
                daemon=True,
            ).start()

    def _safe_emit_cb(self, cb: Callable[[VoiceUtterance], None], utt: VoiceUtterance) -> None:
        try:
            cb(utt)
        except Exception as e:
            print(f"[VoiceDaemon] on_utterance error: {e}", flush=True)
        finally:
            if not self.is_capturing():
                self._emit_state("idle", "done")

    def log_eot_commit(self, utt: VoiceUtterance, text_len: int) -> None:
        if utt.eot_decision is not None:
            self._eot.record_commit(utt.eot_decision, trigger_source=utt.source, text_len=text_len)

    # --- Real Windows winmm continuous capture loop (safe buffer ownership) ---

    def _configured_input_pref(self) -> str:
        """Prefer voice.input_device if explicitly set, else fall back to asr.default_input_device."""
        v_req = str(self._voice_cfg().get("input_device") or "").strip()
        if v_req:
            return "" if v_req.lower() == "default" else v_req
        a_req = str(self._asr_cfg().get("default_input_device") or "").strip()
        return "" if a_req.lower() == "default" else a_req

    def _resolve_winmm_device(self) -> tuple[int, str]:
        req = self._configured_input_pref()
        if not req:
            return WAVE_MAPPER, "default"
        winmm = self._winmm()
        if winmm is None:
            return (int(req), f"device[{req}]") if req.isdigit() else (WAVE_MAPPER, "default")
        from skyboard.drivers.media import _WAVEINCAPSW

        count = int(winmm.waveInGetNumDevs())
        if req.isdigit():
            idx = int(req)
            if 0 <= idx < count:
                caps = _WAVEINCAPSW()
                if int(winmm.waveInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps))) == 0:
                    return idx, str(caps.szPname).strip()
            return idx, f"device[{idx}]"
        low = req.lower()
        for i in range(count):
            caps = _WAVEINCAPSW()
            if int(winmm.waveInGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps))) == 0:
                name = str(caps.szPname).strip()
                if low in name.lower():
                    return i, name
        return WAVE_MAPPER, "default"

    def _resolve_winmm_device_id(self) -> int:
        return self._resolve_winmm_device()[0]

    def reload_input_device(self) -> dict[str, Any]:
        """Reopen the continuous capture stream if running so a new input device takes effect immediately."""
        with self._lock:
            self._active_input_pref = self._configured_input_pref()
            dev_id, dev_name = self._resolve_winmm_device()
            self._active_input_device_id = dev_id
            self._active_input_device_name = dev_name
            self._vad.reset()
            if self._running:
                if self._stream_thread is not None and self._stream_thread.is_alive():
                    self._stop_stream_locked()
                self._sync_stream_lifecycle_locked()
            return {
                "input_device": self._active_input_pref or "default",
                "active_input_device_id": self._active_input_device_id,
                "active_input_device_name": self._active_input_device_name,
                "stream_running": bool(self._stream_thread and self._stream_thread.is_alive()),
            }

    def _winmm_stream_loop(self) -> None:
        winmm = self._winmm()
        if winmm is None:
            return
        sr = self.SAMPLE_RATE
        ch = self.CHANNELS
        dev_id, dev_name = self._resolve_winmm_device()
        with self._lock:
            self._active_input_device_id = dev_id
            self._active_input_device_name = dev_name
            self._vad.reset()

        fmt = _WAVEFORMATEX(
            wFormatTag=WAVE_FORMAT_PCM,
            nChannels=ch,
            nSamplesPerSec=sr,
            nAvgBytesPerSec=sr * ch * 2,
            nBlockAlign=ch * 2,
            wBitsPerSample=16,
            cbSize=0,
        )
        h_in = ctypes.c_void_p()
        rc = int(winmm.waveInOpen(ctypes.byref(h_in), ctypes.c_uint32(dev_id), ctypes.byref(fmt), 0, 0, 0))
        if rc != 0:
            print(f"[VoiceStream] waveInOpen failed rc={rc} dev={dev_id}", flush=True)
            return

        chunk_frames = max(160, int(sr * self.CHUNK_SEC))
        chunk_bytes = chunk_frames * ch * 2
        n_bufs = 6
        bufs: list[Any] = []
        hdrs: list[_WAVEHDR] = []
        prepared = [False] * n_bufs
        queued = [False] * n_bufs
        started = False
        try:
            bufs = [ctypes.create_string_buffer(chunk_bytes) for _ in range(n_bufs)]
            hdrs = [
                _WAVEHDR(
                    lpData=ctypes.cast(b, ctypes.c_void_p),
                    dwBufferLength=chunk_bytes,
                    dwBytesRecorded=0,
                    dwUser=0,
                    dwFlags=0,
                    dwLoops=0,
                    lpNext=None,
                    reserved=0,
                )
                for b in bufs
            ]
            init_ok = True
            for i in range(n_bufs):
                if int(winmm.waveInPrepareHeader(h_in, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))) != 0:
                    init_ok = False
                    break
                prepared[i] = True
                if int(winmm.waveInAddBuffer(h_in, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))) != 0:
                    init_ok = False
                    break
                queued[i] = True

            if init_ok and int(winmm.waveInStart(h_in)) == 0:
                started = True

            next_idx = 0
            while started and not self._stream_stop.is_set():
                hdr = hdrs[next_idx]
                if hdr.dwFlags & WHDR_DONE:
                    queued[next_idx] = False
                    n_rec = int(hdr.dwBytesRecorded)
                    if n_rec > 0:
                        raw = ctypes.string_at(hdr.lpData, min(n_rec, chunk_bytes))
                        try:
                            self.process_pcm_chunk(raw)
                        except Exception as e:
                            print(f"[VoiceStream] chunk error: {e}", flush=True)
                    if not self._stream_stop.is_set():
                        hdr.dwBytesRecorded = 0
                        hdr.dwFlags &= ~WHDR_DONE
                        if int(winmm.waveInAddBuffer(h_in, ctypes.byref(hdr), ctypes.sizeof(hdr))) != 0:
                            break
                        queued[next_idx] = True
                    next_idx = (next_idx + 1) % n_bufs
                else:
                    time.sleep(0.012)
        finally:
            if started or any(queued):
                winmm.waveInReset(h_in)
                t_end = time.monotonic() + 0.5
                while time.monotonic() < t_end:
                    for i in range(len(hdrs)):
                        if queued[i] and bool(hdrs[i].dwFlags & WHDR_DONE):
                            queued[i] = False
                    if not any(queued):
                        break
                    time.sleep(0.01)
            still_in_driver = False
            for i in range(len(hdrs)):
                if not prepared[i]:
                    continue
                if queued[i] and not bool(hdrs[i].dwFlags & WHDR_DONE):
                    still_in_driver = True
                    if len(self._leaked_refs) < 32:
                        self._leaked_refs.append((h_in, hdrs[i], bufs[i]))
                    continue
                if int(winmm.waveInUnprepareHeader(h_in, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))) != 0:
                    still_in_driver = True
                    if len(self._leaked_refs) < 32:
                        self._leaked_refs.append((h_in, hdrs[i], bufs[i]))
                else:
                    prepared[i] = False
            if not still_in_driver:
                if int(winmm.waveInClose(h_in)) != 0 and len(self._leaked_refs) < 32:
                    self._leaked_refs.append((h_in, hdrs, bufs))
