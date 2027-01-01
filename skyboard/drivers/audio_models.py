# -*- coding: utf-8 -*-
"""
Pluggable neural small-model audio gates for Skyboard Voice Engine (CPU ONNX).

Two zero-torch, pure-NumPy + ONNXRuntime small models (~2-8 MB each, ~1-35 ms CPU):
  1. `SileroVadOnnx`  — Streaming frame-level speech detector (Silero VAD v5 / v4 ONNX).
     Replaces raw RMS energy thresholds with true speech-vs-noise probability while
     preserving the mandatory 64-sample rolling context required by Silero VAD v5.
  2. `SmartTurnV3Onnx` — Semantic / prosodic end-of-turn (EOT) classifier
     (Pipecat `smart-turn-v3.2-cpu.onnx`, int8 Whisper-tiny encoder + linear head).
     Uses a pure-NumPy Whisper-compatible 80-bin Slaney log-Mel spectrogram (left-padded
     to 8 seconds / 800 frames) with zero `torch` or `transformers` dependency.

Both models degrade cleanly when `onnxruntime` or `.onnx` weights are not installed,
allowing Skyboard to fall back seamlessly to `AdaptiveVadTracker` and `StatisticalEotPredictor`.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def _search_model_file(
    root: Path,
    configured: str,
    rel_dirs: tuple[str, ...],
    patterns: tuple[str, ...],
) -> Path | None:
    raw = str(configured or "").strip()
    if raw:
        p = Path(raw)
        if not p.is_absolute():
            p = root / p
        if p.is_file():
            return p
        if p.is_dir():
            for pat in patterns:
                hits = sorted(p.glob(pat))
                if hits:
                    return hits[0]
    for rel in rel_dirs:
        d = root / rel
        if not d.is_dir():
            continue
        for pat in patterns:
            hits = sorted(d.glob(pat))
            if hits:
                return hits[0]
    return None


def discover_silero_vad_path(root: Path, configured: str = "") -> Path | None:
    return _search_model_file(
        root,
        configured,
        ("state/models/vad", "models/vad", "state/models", "models"),
        ("silero_vad*.onnx", "*silero*vad*.onnx"),
    )


def discover_smart_turn_path(root: Path, configured: str = "") -> Path | None:
    return _search_model_file(
        root,
        configured,
        ("state/models/eot", "models/eot", "state/models", "models"),
        ("smart-turn-v3*.onnx", "smart_turn_v3*.onnx", "*smart*turn*.onnx"),
    )


def _create_cpu_session(model_path: Path, *, threads: int = 1) -> Any:
    import onnxruntime as ort  # type: ignore

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


# ---------------------------------------------------------------------------
# 1. Silero VAD ONNX (supports v5 rolling 64-sample context & v4 h/c states)
# ---------------------------------------------------------------------------

class SileroVadOnnx:
    """Streaming Silero VAD ONNX runner (16 kHz mono, 512-sample / 32 ms frames)."""

    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 512
    V5_CONTEXT_SAMPLES = 64

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        session: Any | None = None,
        sample_rate: int = 16000,
    ):
        self.sample_rate = int(sample_rate)
        if self.sample_rate not in (8000, 16000):
            raise ValueError(f"SileroVadOnnx supports 8000 or 16000 Hz, got {self.sample_rate}")
        self.frame_samples = 512 if self.sample_rate == 16000 else 256
        self.context_samples = 64 if self.sample_rate == 16000 else 32
        self.model_path = Path(model_path) if model_path is not None else None
        self._session = session if session is not None else _create_cpu_session(Path(model_path), threads=1)
        self._lock = threading.RLock()

        # Inspect input tensor names & shapes to distinguish Silero v5 vs v4 cleanly
        in_metas = list(self._session.get_inputs())
        self._input_names = [m.name for m in in_metas]
        in_by_name = {m.name: m for m in in_metas}
        self._audio_name = "input" if "input" in in_by_name else in_metas[0].name
        self._sr_name = "sr" if "sr" in in_by_name else None
        self._sr_rank = len(getattr(in_by_name[self._sr_name], "shape", []) or []) if self._sr_name else 0

        if "state" in in_by_name:
            self.version = "v5"
            st_shape = getattr(in_by_name["state"], "shape", None) or [2, 1, 128]
            self._state_shape = tuple(
                int(d) if isinstance(d, int) and d > 0 else (2 if i == 0 else (1 if i == 1 else 128))
                for i, d in enumerate(st_shape)
            )
            self._h_shape = ()
        elif "h" in in_by_name and "c" in in_by_name:
            self.version = "v4"
            h_shape = getattr(in_by_name["h"], "shape", None) or [2, 1, 64]
            self._h_shape = tuple(
                int(d) if isinstance(d, int) and d > 0 else (2 if i == 0 else (1 if i == 1 else 64))
                for i, d in enumerate(h_shape)
            )
            self._state_shape = ()
        else:
            self.version = "v5"
            self._state_shape = (2, 1, 128)
            self._h_shape = ()

        self._state: np.ndarray | None = None
        self._h: np.ndarray | None = None
        self._c: np.ndarray | None = None
        self._context: np.ndarray = np.zeros((1, self.context_samples), dtype=np.float32)
        self._pending: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.last_prob: float = 0.0
        self.last_infer_ms: float = 0.0
        self.reset()

    def reset(self) -> None:
        with self._lock:
            if self.version == "v5":
                self._state = np.zeros(self._state_shape, dtype=np.float32)
                self._context = np.zeros((1, self.context_samples), dtype=np.float32)
            else:
                self._h = np.zeros(self._h_shape, dtype=np.float32)
                self._c = np.zeros(self._h_shape, dtype=np.float32)
            self._pending = np.zeros((0,), dtype=np.float32)
            self.last_prob = 0.0

    def _run_frame_locked(self, frame512: np.ndarray) -> float:
        x = frame512.reshape(1, -1).astype(np.float32, copy=False)
        if self.version == "v5":
            win = np.concatenate((self._context, x), axis=1)
            feeds: dict[str, Any] = {
                self._audio_name: win,
                "state": self._state,
            }
            if self._sr_name is not None:
                feeds[self._sr_name] = (
                    np.array([self.sample_rate], dtype=np.int64)
                    if self._sr_rank == 1
                    else np.array(self.sample_rate, dtype=np.int64)
                )
            outs = self._session.run(None, feeds)
            prob = float(np.asarray(outs[0], dtype=np.float32).reshape(-1)[0])
            if len(outs) >= 2:
                self._state = np.asarray(outs[1], dtype=np.float32)
            self._context = win[:, -self.context_samples :]
        else:
            feeds = {
                self._audio_name: x,
                "h": self._h,
                "c": self._c,
            }
            if self._sr_name is not None:
                feeds[self._sr_name] = (
                    np.array([self.sample_rate], dtype=np.int64)
                    if self._sr_rank == 1
                    else np.array(self.sample_rate, dtype=np.int64)
                )
            outs = self._session.run(None, feeds)
            prob = float(np.asarray(outs[0], dtype=np.float32).reshape(-1)[0])
            if len(outs) >= 3:
                self._h = np.asarray(outs[1], dtype=np.float32)
                self._c = np.asarray(outs[2], dtype=np.float32)
        if not math.isfinite(prob):
            return 0.0
        return max(0.0, min(1.0, prob))

    def process_pcm16(self, pcm16: bytes) -> float:
        """Feed arbitrary-length int16 PCM chunk; returns max speech prob over frames in chunk."""
        if not pcm16:
            return self.last_prob
        samples = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return self.last_prob
        t0 = time.perf_counter()
        with self._lock:
            buf = np.concatenate((self._pending, samples)) if self._pending.size else samples
            n_frames = buf.size // self.frame_samples
            if n_frames <= 0:
                self._pending = buf
                return self.last_prob
            max_p = 0.0
            offset = 0
            for _ in range(n_frames):
                frame = buf[offset : offset + self.frame_samples]
                offset += self.frame_samples
                p = self._run_frame_locked(frame)
                if p > max_p:
                    max_p = p
            self._pending = buf[offset:]
            self.last_prob = max_p
            self.last_infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return max_p


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Whisper-compatible 80-bin Log-Mel + Pipecat Smart Turn v3 ONNX
# ---------------------------------------------------------------------------

_MEL_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_HANN_CACHE: dict[int, np.ndarray] = {}


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    """Slaney Mel scale (exact formula used by librosa / WhisperFeatureExtractor)."""
    f = np.asarray(freq, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    mels = (f - f_min) / f_sp
    mask = f >= min_log_hz
    if np.any(mask):
        mels = np.where(mask, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = f_min + f_sp * mels
    mask = mels >= min_log_mel
    if np.any(mask):
        freqs = np.where(mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def _whisper_mel_filterbank(sample_rate: int = 16000, n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
    key = (int(sample_rate), int(n_fft), int(n_mels))
    cached = _MEL_CACHE.get(key)
    if cached is not None:
        return cached
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    m_min = float(_hz_to_mel_slaney(0.0))
    m_max = float(_hz_to_mel_slaney(sample_rate / 2.0))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = np.diff(f_pts)
    slopes = f_pts[None, :] - all_freqs[:, None]  # (n_freqs, n_mels + 2)
    down_slopes = (-slopes[:, :-2]) / np.maximum(f_diff[:-1][None, :], 1e-12)
    up_slopes = slopes[:, 2:] / np.maximum(f_diff[1:][None, :], 1e-12)
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))  # (n_freqs, n_mels)
    # Slaney area normalization
    enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
    fb *= enorm[None, :]
    fb_t = fb.T.astype(np.float32)  # (n_mels, n_freqs)
    _MEL_CACHE[key] = fb_t
    return fb_t


def _periodic_hann(n_fft: int) -> np.ndarray:
    w = _HANN_CACHE.get(n_fft)
    if w is None:
        w = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)).astype(np.float32)
        _HANN_CACHE[n_fft] = w
    return w


def whisper_log_mel_80(
    audio_f32: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_seconds: int = 8,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
    do_normalize: bool = True,
) -> np.ndarray:
    """
    Pure-NumPy Whisper-compatible 80-bin log-Mel spectrogram for Pipecat Smart Turn v3.

    Keeps the last `n_seconds` of audio or LEFT-pads with zeros so the utterance ending
    always aligns to the right edge of the `[1, 80, 800]` feature tensor, then applies
    exact HuggingFace `WhisperFeatureExtractor(do_normalize=True)` zero-mean unit-variance
    normalization so EOT decisions stay invariant to microphone gain.
    """
    target_samples = int(sample_rate) * int(n_seconds)
    target_frames = target_samples // int(hop_length)
    wav = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if wav.size > target_samples:
        wav = wav[-target_samples:]
    elif wav.size < target_samples:
        pad = np.zeros(target_samples - wav.size, dtype=np.float32)
        wav = np.concatenate((pad, wav))
    if do_normalize and wav.size > 0:
        mean = float(np.mean(wav))
        var = float(np.var(wav))
        wav = ((wav - mean) / math.sqrt(var + 1e-7)).astype(np.float32, copy=False)

    # Center reflect-pad like torch.stft(center=True, pad_mode="reflect")
    half = n_fft // 2
    padded = np.pad(wav, (half, half), mode="reflect")
    n_frames_raw = 1 + (padded.size - n_fft) // hop_length
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames_raw, n_fft),
        strides=strides,
    )
    windowed = frames * _periodic_hann(n_fft)[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    magnitudes = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    # Whisper drops the final frame so 128000 samples -> exactly 800 frames
    magnitudes = magnitudes[:target_frames, :].T  # (n_freqs, target_frames)

    mel_fb = _whisper_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel_spec = mel_fb @ magnitudes
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    max_val = float(np.max(log_spec)) if log_spec.size else -10.0
    log_spec = np.maximum(log_spec, max_val - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    if log_spec.shape[1] < target_frames:
        pad_f = np.full((n_mels, target_frames - log_spec.shape[1]), -1.5, dtype=np.float32)
        log_spec = np.concatenate((pad_f, log_spec), axis=1)
    elif log_spec.shape[1] > target_frames:
        log_spec = log_spec[:, -target_frames:]
    return np.ascontiguousarray(log_spec[None, :, :], dtype=np.float32)


class SmartTurnV3Onnx:
    """Pipecat Smart Turn v3 ONNX runner (CPU int8 Whisper-tiny turn-completion classifier)."""

    SAMPLE_RATE = 16000

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        session: Any | None = None,
        threads: int = 2,
    ):
        self.model_path = Path(model_path) if model_path is not None else None
        self._session = session if session is not None else _create_cpu_session(Path(model_path), threads=threads)
        self._lock = threading.RLock()

        in0 = self._session.get_inputs()[0]
        self._input_name = in0.name
        shape = list(getattr(in0, "shape", None) or [1, 80, 800])
        self.n_mels = int(shape[1]) if len(shape) >= 2 and isinstance(shape[1], int) and shape[1] > 0 else 80
        self.n_frames = int(shape[2]) if len(shape) >= 3 and isinstance(shape[2], int) and shape[2] > 0 else 800
        self.n_seconds = max(1, int(round(self.n_frames / 100.0)))
        self.last_prob: float | None = None
        self.last_infer_ms: float = 0.0

    def predict_pcm16(self, pcm16: bytes) -> tuple[float, float]:
        """Predict turn-completion probability in [0.0, 1.0] plus inference latency (ms)."""
        if not pcm16:
            return 0.0, 0.0
        wav = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        return self.predict_float32(wav)

    def predict_float32(self, audio_f32: np.ndarray) -> tuple[float, float]:
        t0 = time.perf_counter()
        feats = whisper_log_mel_80(
            audio_f32,
            sample_rate=self.SAMPLE_RATE,
            n_seconds=self.n_seconds,
            n_mels=self.n_mels,
        )
        with self._lock:
            outs = self._session.run(None, {self._input_name: feats})
        raw = float(np.asarray(outs[0], dtype=np.float32).reshape(-1)[0])
        if not math.isfinite(raw):
            prob = 0.5
        elif 0.0 <= raw <= 1.0:
            prob = raw
        else:
            # Defensive sigmoid if a custom export outputs logits instead of probabilities
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw))))
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_prob = prob
        self.last_infer_ms = ms
        return prob, ms


def load_silero_vad(root: Path, configured_path: str = "") -> tuple[SileroVadOnnx | None, str]:
    path = discover_silero_vad_path(root, configured_path)
    if path is None:
        return None, "silero_vad_model_not_found"
    try:
        return SileroVadOnnx(path), ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def load_smart_turn_v3(root: Path, configured_path: str = "") -> tuple[SmartTurnV3Onnx | None, str]:
    path = discover_smart_turn_path(root, configured_path)
    if path is None:
        return None, "smart_turn_v3_model_not_found"
    try:
        return SmartTurnV3Onnx(path), ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
