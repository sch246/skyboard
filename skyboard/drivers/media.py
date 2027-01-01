# -*- coding: utf-8 -*-
"""
On-Demand Media Drivers for Skyboard:
  - CameraDriver: zero-resident USB/UVC camera capture via OpenCV (open -> grab -> release).
  - AudioOutputDriver: zero-dependency Windows multi-device WAV playback via winmm.dll
    (supports selecting real speakers, headphones, or Voicemeeter virtual mic inputs + PCM volume).
  - AudioInputDriver: zero-dependency Windows multi-device microphone WAV capture via winmm.dll
    waveIn* (with RMS VAD trailing-silence auto-stop and clean on-demand release).
  - TtsDriver: multi-backend TTS synthesis (GPT-SoVITS v2 HTTP API, HachiMic Qwen3-TTS local API,
    OpenAI-compatible audio/speech, and built-in Windows SAPI fallback).
  - AsrDriver: multi-backend speech-to-text (HachiMic SenseVoice local API, OpenAI-compatible
    multipart audio/transcriptions).
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from skyboard.config import resolve_env_secret

WAVE_MAPPER = 0xFFFFFFFF
WAVE_FORMAT_PCM = 1
WHDR_DONE = 0x00000001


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


class _WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", ctypes.c_uint32),
        ("dwBytesRecorded", ctypes.c_uint32),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", ctypes.c_uint32),
        ("dwLoops", ctypes.c_uint32),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


class _WAVEOUTCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", ctypes.c_uint16),
        ("wPid", ctypes.c_uint16),
        ("vDriverVersion", ctypes.c_uint32),
        ("szPname", ctypes.c_wchar * 32),
        ("dwFormats", ctypes.c_uint32),
        ("wChannels", ctypes.c_uint16),
        ("wReserved1", ctypes.c_uint16),
        ("dwSupport", ctypes.c_uint32),
    ]


class _WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", ctypes.c_uint16),
        ("wPid", ctypes.c_uint16),
        ("vDriverVersion", ctypes.c_uint32),
        ("szPname", ctypes.c_wchar * 32),
        ("dwFormats", ctypes.c_uint32),
        ("wChannels", ctypes.c_uint16),
        ("wReserved1", ctypes.c_uint16),
    ]


def _loopback_opener() -> urllib.request.OpenerDirector:
    """HTTP opener that bypasses environment proxies (critical for local loopback APIs)."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def encode_pcm16_wav(pcm: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw 16-bit little-endian PCM bytes in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(max(1, int(channels)))
        wf.setsampwidth(2)
        wf.setframerate(max(8000, int(sample_rate)))
        wf.writeframes(pcm)
    return buf.getvalue()


def pcm16_rms(pcm: bytes) -> float:
    """Compute normalized RMS amplitude in [0.0, 1.0] for 16-bit signed PCM bytes."""
    n = len(pcm) // 2
    if n <= 0:
        return 0.0
    arr = np.frombuffer(pcm[: n * 2], dtype="<i2").astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(arr * arr)))


def generate_test_tone_wav(
    *,
    duration_sec: float = 0.45,
    sample_rate: int = 24000,
    amplitude: float = 0.25,
) -> bytes:
    """Generate a gentle two-note chime WAV (zero external deps) for interactive speaker testing."""
    sr = max(8000, min(48000, int(sample_rate)))
    dur = max(0.15, min(2.0, float(duration_sec)))
    amp = max(0.05, min(0.8, float(amplitude)))
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    mid = dur * 0.48
    # Gentle C5 -> G5 soft chime with smooth fade in/out envelope
    freq = np.where(t < mid, 523.25, 783.99)
    wave_f = np.sin(2.0 * np.pi * freq * t)
    env = np.minimum(1.0, np.minimum(t / 0.03, (dur - t) / 0.08))
    pcm = np.clip(np.rint(wave_f * env * amp * 32767.0), -32768, 32767).astype("<i2").tobytes()
    return encode_pcm16_wav(pcm, sample_rate=sr, channels=1)


class AdaptiveVadTracker:
    """
    Self-calibrating ambient noise-floor & dynamic VAD threshold tracker.

    Tracks ambient RMS using asymmetric exponential smoothing + a 20th-percentile
    rolling window so the threshold adapts across drastically different microphones
    (e.g., quiet Blue Snowball at 0.0016 floor vs. noisy laptop mics at 0.010 floor),
    without requiring manual threshold tuning.
    """

    def __init__(
        self,
        *,
        window_chunks: int = 60,
        min_abs_threshold: float = 0.0032,
        abs_margin: float = 0.0012,
        sustain_ratio: float = 0.78,
    ):
        self.min_abs_threshold = float(min_abs_threshold)
        self.abs_margin = float(abs_margin)
        self.sustain_ratio = float(sustain_ratio)
        self._window: deque[float] = deque(maxlen=max(10, int(window_chunks)))
        self._noise_floor: float | None = None
        self._in_speech: bool = False
        self._last_eff_threshold: float = 0.005

    def reset(self) -> None:
        self._window.clear()
        self._noise_floor = None
        self._in_speech = False

    def reset_utterance(self) -> None:
        self._in_speech = False

    @property
    def noise_floor(self) -> float:
        return float(self._noise_floor) if self._noise_floor is not None else 0.0

    @property
    def last_threshold(self) -> float:
        return float(self._last_eff_threshold)

    def update_and_classify(
        self,
        rms: float,
        *,
        dynamic: bool = True,
        fallback_threshold: float = 0.012,
        snr_ratio: float = 2.4,
    ) -> tuple[bool, float, float]:
        r = max(0.0, float(rms))
        if self._noise_floor is None:
            # Conservative cold-start cap (<= 0.005) so starting mid-word won't inflate noise floor
            self._noise_floor = min(max(r, 1e-5), 0.005)
        self._window.append(r)

        floor = float(self._noise_floor)
        if not dynamic:
            thr = max(0.001, float(fallback_threshold))
            self._last_eff_threshold = thr
            is_sp = r >= thr
            self._update_floor(r, is_sp)
            return is_sp, thr, float(self._noise_floor)

        onset_thr = max(self.min_abs_threshold, floor * max(1.3, float(snr_ratio)) + self.abs_margin)
        sustain_thr = max(self.min_abs_threshold * 0.8, onset_thr * self.sustain_ratio)
        thr = sustain_thr if self._in_speech else onset_thr
        is_sp = r >= thr
        self._in_speech = is_sp
        self._last_eff_threshold = onset_thr
        self._update_floor(r, is_sp)
        return is_sp, onset_thr, float(self._noise_floor)

    def _update_floor(self, r: float, is_speech: bool) -> None:
        floor = float(self._noise_floor if self._noise_floor is not None else r)
        if r < floor:
            floor = floor * 0.75 + r * 0.25
        elif not is_speech:
            floor = floor * 0.94 + r * 0.06
        else:
            floor = floor * 0.996 + min(r, floor * 2.0) * 0.004

        if len(self._window) >= 15:
            arr = sorted(self._window)
            n = len(arr)
            p10 = arr[max(0, int(n * 0.10))]
            p20 = arr[max(0, int(n * 0.20))]
            p90 = arr[min(n - 1, int(n * 0.90))]
            if p20 < floor:
                floor = floor * 0.70 + p20 * 0.30
            elif not is_speech and p20 > floor * 1.35:
                floor = floor * 0.88 + p20 * 0.12
            elif n >= 20 and p90 <= max(p10, 1e-5) * 1.45 and p20 > floor * 1.35:
                # Stationary loud ambient noise (e.g. fan/AC): flat RMS envelope over >=2s
                floor = floor * 0.72 + p20 * 0.28
        self._noise_floor = max(1e-5, min(0.25, floor))


class VadChunkCollector:
    """
    Incremental Voice Activity Detector over fixed-duration PCM16 chunks.
    Shares `AdaptiveVadTracker` with `VoiceDaemon` by default (`dynamic_vad=True`)
    so direct `listen()` and continuous voice capture share the same dynamic VAD contract.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        max_sec: float = 8.0,
        vad_silence_sec: float = 0.0,
        vad_threshold: float = 0.012,
        min_speech_sec: float = 0.30,
        dynamic_vad: bool = True,
        vad_snr_ratio: float = 2.4,
    ):
        self.sample_rate = max(8000, int(sample_rate))
        self.channels = max(1, int(channels))
        self.max_sec = max(0.4, min(60.0, float(max_sec)))
        self.vad_silence_sec = max(0.0, float(vad_silence_sec))
        self.vad_threshold = max(0.0005, float(vad_threshold))
        self.min_speech_sec = max(0.05, float(min_speech_sec))
        self.dynamic_vad = bool(dynamic_vad)
        self.vad_snr_ratio = max(1.4, min(6.0, float(vad_snr_ratio)))
        self._tracker = AdaptiveVadTracker()

        self.chunks: list[bytes] = []
        self.total_samples: int = 0
        self.total_sec: float = 0.0
        self.speech_sec: float = 0.0
        self.trailing_silence_sec: float = 0.0
        self.peak_rms: float = 0.0
        self.speech_detected: bool = False
        self.stop_reason: str = ""

    @property
    def noise_floor_rms(self) -> float:
        return self._tracker.noise_floor

    @property
    def effective_threshold(self) -> float:
        return self._tracker.last_threshold

    def feed(self, pcm_chunk: bytes) -> bool:
        """Feed one PCM16 chunk. Returns True when capture should stop."""
        if not pcm_chunk:
            return False
        n_frames = len(pcm_chunk) // (2 * self.channels)
        if n_frames <= 0:
            return False
        trimmed = pcm_chunk[: n_frames * 2 * self.channels]
        chunk_sec = n_frames / float(self.sample_rate)
        rms = pcm16_rms(trimmed)

        self.chunks.append(trimmed)
        self.total_samples += n_frames * self.channels
        self.total_sec += chunk_sec
        if rms > self.peak_rms:
            self.peak_rms = rms

        is_speech, _thr, _fl = self._tracker.update_and_classify(
            rms,
            dynamic=self.dynamic_vad,
            fallback_threshold=self.vad_threshold,
            snr_ratio=self.vad_snr_ratio,
        )
        if is_speech:
            self.speech_sec += chunk_sec
            self.trailing_silence_sec = 0.0
            if self.speech_sec >= self.min_speech_sec:
                self.speech_detected = True
        else:
            if self.speech_detected:
                self.trailing_silence_sec += chunk_sec

        if self.vad_silence_sec > 0.0 and self.speech_detected and self.trailing_silence_sec >= self.vad_silence_sec:
            self.stop_reason = "vad_silence"
            return True
        if self.total_sec >= self.max_sec:
            self.stop_reason = "max_sec"
            return True
        return False

    def finalize_wav(self) -> bytes:
        return encode_pcm16_wav(b"".join(self.chunks), sample_rate=self.sample_rate, channels=self.channels)


_WINMM_LOCK = threading.Lock()
_WINMM_CACHE: Any = None


def _get_winmm():
    global _WINMM_CACHE
    if os.name != "nt" or not hasattr(ctypes, "windll"):
        return None
    if _WINMM_CACHE is not None:
        return _WINMM_CACHE
    with _WINMM_LOCK:
        if _WINMM_CACHE is not None:
            return _WINMM_CACHE
        winmm = ctypes.windll.winmm
        winmm.waveOutGetNumDevs.argtypes = []
        winmm.waveOutGetNumDevs.restype = ctypes.c_uint32

        winmm.waveOutGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(_WAVEOUTCAPSW), ctypes.c_uint32]
        winmm.waveOutGetDevCapsW.restype = ctypes.c_uint32

        winmm.waveOutOpen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.POINTER(_WAVEFORMATEX),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
        ]
        winmm.waveOutOpen.restype = ctypes.c_uint32

        winmm.waveOutPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
        winmm.waveOutPrepareHeader.restype = ctypes.c_uint32

        winmm.waveOutWrite.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
        winmm.waveOutWrite.restype = ctypes.c_uint32

        winmm.waveOutUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
        winmm.waveOutUnprepareHeader.restype = ctypes.c_uint32

        winmm.waveOutReset.argtypes = [ctypes.c_void_p]
        winmm.waveOutReset.restype = ctypes.c_uint32

        winmm.waveOutClose.argtypes = [ctypes.c_void_p]
        winmm.waveOutClose.restype = ctypes.c_uint32

        winmm.waveInGetNumDevs.argtypes = []
        winmm.waveInGetNumDevs.restype = ctypes.c_uint32

        winmm.waveInGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(_WAVEINCAPSW), ctypes.c_uint32]
        winmm.waveInGetDevCapsW.restype = ctypes.c_uint32

        winmm.waveInOpen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.POINTER(_WAVEFORMATEX),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
        ]
        winmm.waveInOpen.restype = ctypes.c_uint32

        winmm.waveInPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
        winmm.waveInPrepareHeader.restype = ctypes.c_uint32

        winmm.waveInAddBuffer.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
        winmm.waveInAddBuffer.restype = ctypes.c_uint32

        winmm.waveInStart.argtypes = [ctypes.c_void_p]
        winmm.waveInStart.restype = ctypes.c_uint32

        winmm.waveInStop.argtypes = [ctypes.c_void_p]
        winmm.waveInStop.restype = ctypes.c_uint32

        winmm.waveInReset.argtypes = [ctypes.c_void_p]
        winmm.waveInReset.restype = ctypes.c_uint32

        winmm.waveInUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32]
        winmm.waveInUnprepareHeader.restype = ctypes.c_uint32

        winmm.waveInClose.argtypes = [ctypes.c_void_p]
        winmm.waveInClose.restype = ctypes.c_uint32
        _WINMM_CACHE = winmm
        return _WINMM_CACHE


def parse_and_scale_wav(wav_bytes: bytes, volume: float = 1.0) -> tuple[bytes, int, int, int, float]:
    """
    Parse a PCM WAV byte stream and apply software volume scaling in [0.0, 2.0].
    Returns (pcm_bytes, nchannels, sampwidth, framerate, duration_sec).
    """
    vol = max(0.0, min(2.0, float(volume)))
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        comptype = wf.getcomptype()
        if comptype != "NONE":
            raise ValueError(f"Unsupported WAV compression: {comptype} (only uncompressed PCM supported)")
        nch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        sr = int(wf.getframerate())
        nframes = int(wf.getnframes())
        pcm = wf.readframes(nframes)
    if nch <= 0 or sr <= 0 or sw not in (1, 2, 3, 4):
        raise ValueError(f"Invalid WAV format: ch={nch} width={sw} sr={sr}")
    dur = nframes / float(sr) if sr > 0 else 0.0
    if abs(vol - 1.0) < 1e-3 or not pcm:
        return pcm, nch, sw, sr, dur

    if sw == 2:
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) * vol
        pcm = np.clip(np.rint(arr), -32768, 32767).astype("<i2").tobytes()
    elif sw == 1:
        arr = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) * vol + 128.0
        pcm = np.clip(np.rint(arr), 0, 255).astype(np.uint8).tobytes()
    elif sw == 4:
        arr = np.frombuffer(pcm, dtype="<i4").astype(np.float64) * vol
        pcm = np.clip(np.rint(arr), -2147483648, 2147483647).astype("<i4").tobytes()
    elif sw == 3:
        raw = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3)
        vals = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        scaled = np.clip(np.rint(vals.astype(np.float64) * vol), -0x800000, 0x7FFFFF).astype(np.int32)
        out = np.empty_like(raw)
        out[:, 0] = scaled & 0xFF
        out[:, 1] = (scaled >> 8) & 0xFF
        out[:, 2] = (scaled >> 16) & 0xFF
        pcm = out.tobytes()
    return pcm, nch, sw, sr, dur


class CameraDriver:
    """On-demand UVC/USB camera snapshot driver (never holds camera handle open between shots)."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or {}
        self._lock = threading.Lock()

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg or {}

    def _pnp_camera_names(self) -> list[str]:
        if os.name != "nt":
            return []
        try:
            cp = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-PnpDevice -Class Camera,Image -Status OK -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FriendlyName",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                encoding="utf-8",
                errors="replace",
            )
            if cp.returncode == 0:
                return [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
        except Exception:
            pass
        return []

    def list_cameras(self, max_index: int = 5) -> dict[str, Any]:
        max_n = max(1, min(10, int(max_index)))
        names = self._pnp_camera_names()
        found: list[dict[str, Any]] = []
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        with self._lock:
            misses = 0
            for idx in range(max_n):
                cap = None
                try:
                    cap = cv2.VideoCapture(idx, backend)
                    if cap is not None and cap.isOpened():
                        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                        found.append(
                            {
                                "index": idx,
                                "name": names[idx] if idx < len(names) else f"Camera #{idx}",
                                "width": w,
                                "height": h,
                            }
                        )
                        misses = 0
                    else:
                        misses += 1
                        if idx >= 1 and misses >= 2:
                            break
                except Exception:
                    misses += 1
                finally:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
        return {"ok": True, "count": len(found), "cameras": found, "pnp_names": names}

    def capture_frame(
        self,
        *,
        index: int | None = None,
        width: int | None = None,
        height: int | None = None,
        warmup_frames: int = 2,
        quality: int = 82,
        max_size: int = 1280,
    ) -> dict[str, Any]:
        cam_cfg = (self.cfg.get("media") or {}) if isinstance(self.cfg, dict) else {}
        idx = int(cam_cfg.get("camera_index", 0)) if index is None else int(index)
        req_w = int(cam_cfg.get("camera_width", 1280)) if width is None else int(width)
        req_h = int(cam_cfg.get("camera_height", 720)) if height is None else int(height)
        warm = max(1, min(8, int(warmup_frames)))
        q = max(30, min(95, int(quality)))
        cap_max = max(320, min(2560, int(max_size)))

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        with self._lock:
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap is None or not cap.isOpened():
                    return {"ok": False, "error": f"Failed to open camera index {idx}"}
                if req_w > 0:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                if req_h > 0:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
                frame = None
                for _ in range(warm):
                    ok, f = cap.read()
                    if ok and f is not None and f.size > 0:
                        frame = f
                if frame is None:
                    return {"ok": False, "error": f"Camera index {idx} opened but returned no frame"}
            except Exception as e:
                return {"ok": False, "error": f"Camera capture error: {e}"}
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        fh, fw = frame.shape[:2]
        if max(fw, fh) > cap_max:
            scale = cap_max / float(max(fw, fh))
            frame = cv2.resize(frame, (max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))), interpolation=cv2.INTER_AREA)
            fh, fw = frame.shape[:2]

        ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return {"ok": False, "error": "JPEG encode failed for camera frame"}
        jpg = enc.tobytes()
        b64 = base64.b64encode(jpg).decode("ascii")
        return {
            "ok": True,
            "index": idx,
            "width": int(fw),
            "height": int(fh),
            "bytes": len(jpg),
            "image_b64": b64,
        }


class AudioOutputDriver:
    """Zero-dependency Windows multi-device WAV playback driver (winmm.dll waveOut)."""

    def __init__(self, *, player_hook: Callable[[bytes, int, int, int, str, float, bool], dict[str, Any]] | None = None):
        self._lock = threading.Lock()
        self._gen: int = 0
        self._cancel_evt: threading.Event | None = None
        self._play_thread: threading.Thread | None = None
        self._player_hook = player_hook

    def list_output_devices(self) -> list[dict[str, Any]]:
        winmm = _get_winmm()
        if winmm is None:
            return []
        count = int(winmm.waveOutGetNumDevs())
        devices: list[dict[str, Any]] = []
        for i in range(count):
            caps = _WAVEOUTCAPSW()
            rc = int(winmm.waveOutGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps)))
            if rc == 0:
                devices.append(
                    {
                        "id": i,
                        "name": str(caps.szPname).strip(),
                        "channels": int(caps.wChannels),
                    }
                )
        return devices

    def _resolve_device_id(self, device: str) -> tuple[int, str]:
        req = (device or "").strip()
        if not req or req.lower() == "default":
            return WAVE_MAPPER, "default"
        devices = self.list_output_devices()
        if req.isdigit():
            idx = int(req)
            for d in devices:
                if d["id"] == idx:
                    return idx, d["name"]
            raise ValueError(f"Audio output device index {idx} not found (available: {len(devices)})")
        low = req.lower()
        for d in devices:
            if low in d["name"].lower():
                return int(d["id"]), d["name"]
        avail = ", ".join(f"[{d['id']}] {d['name']}" for d in devices[:12])
        raise ValueError(f"Audio output device '{req}' not found. Available: {avail or '(none)'}")

    def stop(self) -> dict[str, Any]:
        # Only signal cancel_evt — the playback thread owns h_out and calls
        # waveOutReset/UnprepareHeader/Close itself, eliminating cross-thread UAF.
        with self._lock:
            self._gen += 1
            ev = self._cancel_evt
            th = self._play_thread
        if ev is not None:
            ev.set()
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)
        return {"ok": True, "stopped": True}

    def _play_pcm_winmm(
        self,
        pcm: bytes,
        nch: int,
        sw: int,
        sr: int,
        dev_id: int,
        my_gen: int,
        cancel_evt: threading.Event,
    ) -> None:
        winmm = _get_winmm()
        if winmm is None:
            raise RuntimeError("Windows winmm audio output is unavailable on this platform")
        if not pcm:
            return
        with self._lock:
            if my_gen != self._gen or cancel_evt.is_set():
                return

        fmt = _WAVEFORMATEX(
            wFormatTag=WAVE_FORMAT_PCM,
            nChannels=nch,
            nSamplesPerSec=sr,
            nAvgBytesPerSec=sr * nch * sw,
            nBlockAlign=nch * sw,
            wBitsPerSample=sw * 8,
            cbSize=0,
        )
        h_out = ctypes.c_void_p()
        rc = int(winmm.waveOutOpen(ctypes.byref(h_out), ctypes.c_uint32(dev_id), ctypes.byref(fmt), 0, 0, 0))
        if rc != 0:
            raise RuntimeError(f"waveOutOpen failed with code {rc} (device={dev_id})")

        buf = ctypes.create_string_buffer(pcm)
        hdr = _WAVEHDR(
            lpData=ctypes.cast(buf, ctypes.c_void_p),
            dwBufferLength=len(pcm),
            dwBytesRecorded=0,
            dwUser=0,
            dwFlags=0,
            dwLoops=0,
            lpNext=None,
            reserved=0,
        )
        prepared = False
        written = False
        try:
            with self._lock:
                if my_gen != self._gen or cancel_evt.is_set():
                    return
            rc = int(winmm.waveOutPrepareHeader(h_out, ctypes.byref(hdr), ctypes.sizeof(hdr)))
            if rc != 0:
                raise RuntimeError(f"waveOutPrepareHeader failed with code {rc}")
            prepared = True
            rc = int(winmm.waveOutWrite(h_out, ctypes.byref(hdr), ctypes.sizeof(hdr)))
            if rc != 0:
                raise RuntimeError(f"waveOutWrite failed with code {rc}")
            written = True
            while not (hdr.dwFlags & WHDR_DONE):
                if cancel_evt.is_set():
                    winmm.waveOutReset(h_out)
                    break
                time.sleep(0.015)
        finally:
            if prepared:
                if written and not (hdr.dwFlags & WHDR_DONE):
                    try:
                        winmm.waveOutReset(h_out)
                        t_end = time.monotonic() + 0.3
                        while not (hdr.dwFlags & WHDR_DONE) and time.monotonic() < t_end:
                            time.sleep(0.01)
                    except Exception:
                        pass
                try:
                    winmm.waveOutUnprepareHeader(h_out, ctypes.byref(hdr), ctypes.sizeof(hdr))
                except Exception:
                    pass
            try:
                winmm.waveOutClose(h_out)
            except Exception:
                pass

    def play_wav_bytes(
        self,
        wav_bytes: bytes,
        *,
        device: str = "",
        volume: float = 1.0,
        wait: bool = False,
    ) -> dict[str, Any]:
        pcm, nch, sw, sr, dur = parse_and_scale_wav(wav_bytes, volume=volume)
        if self._player_hook is not None:
            return self._player_hook(pcm, nch, sw, sr, device or "default", float(volume), bool(wait))

        if os.name != "nt":
            return {
                "ok": False,
                "error": "Speaker playback via winmm is supported on Windows hosts",
                "duration_sec": round(dur, 3),
                "sample_rate": sr,
                "channels": nch,
            }

        dev_id, dev_name = self._resolve_device_id(device)
        if not pcm:
            return {
                "ok": True,
                "played": False,
                "device": dev_name,
                "volume": round(max(0.0, min(2.0, float(volume))), 3),
                "duration_sec": 0.0,
                "sample_rate": sr,
                "channels": nch,
            }

        # Atomically cancel previous playback and register this generation before releasing lock.
        with self._lock:
            self._gen += 1
            my_gen = self._gen
            prev_ev = self._cancel_evt
            prev_th = self._play_thread
            cancel_evt = threading.Event()
            self._cancel_evt = cancel_evt
            if prev_ev is not None:
                prev_ev.set()

        if prev_th is not None and prev_th.is_alive() and prev_th is not threading.current_thread():
            prev_th.join(timeout=1.5)

        if wait:
            with self._lock:
                if my_gen == self._gen:
                    self._play_thread = threading.current_thread()
            try:
                self._play_pcm_winmm(pcm, nch, sw, sr, dev_id, my_gen, cancel_evt)
            finally:
                with self._lock:
                    if self._play_thread is threading.current_thread():
                        self._play_thread = None
            return {
                "ok": True,
                "played": True,
                "completed": not cancel_evt.is_set(),
                "device": dev_name,
                "volume": round(max(0.0, min(2.0, float(volume))), 3),
                "duration_sec": round(dur, 3),
                "sample_rate": sr,
                "channels": nch,
            }

        def _bg():
            try:
                self._play_pcm_winmm(pcm, nch, sw, sr, dev_id, my_gen, cancel_evt)
            except Exception as e:
                print(f"[AudioOutput] async playback error: {e}", flush=True)

        th = threading.Thread(target=_bg, daemon=True, name="skyboard-audio-play")
        with self._lock:
            if my_gen != self._gen:
                return {
                    "ok": True,
                    "played": False,
                    "superseded": True,
                    "device": dev_name,
                    "duration_sec": round(dur, 3),
                }
            self._play_thread = th
        th.start()
        return {
            "ok": True,
            "played": True,
            "async": True,
            "device": dev_name,
            "volume": round(max(0.0, min(2.0, float(volume))), 3),
            "duration_sec": round(dur, 3),
            "sample_rate": sr,
            "channels": nch,
        }

    def play_wav_file(
        self,
        path: str,
        *,
        device: str = "",
        volume: float = 1.0,
        wait: bool = False,
    ) -> dict[str, Any]:
        p = Path(os.path.expandvars(path)).expanduser()
        if not p.is_file():
            return {"ok": False, "error": f"Audio file not found: {p}"}
        return self.play_wav_bytes(p.read_bytes(), device=device, volume=volume, wait=wait)


class AudioInputDriver:
    """Zero-dependency Windows multi-device microphone WAV capture via winmm.dll waveIn*."""

    def __init__(
        self,
        *,
        record_hook: Callable[..., dict[str, Any]] | None = None,
        winmm_override: Any = None,
    ):
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._leaked_refs: list[Any] = []
        self._record_hook = record_hook
        self._winmm_override = winmm_override

    def _winmm(self) -> Any:
        if self._winmm_override is not None:
            return self._winmm_override
        return _get_winmm()

    def list_input_devices(self) -> list[dict[str, Any]]:
        winmm = self._winmm()
        if winmm is None:
            return []
        count = int(winmm.waveInGetNumDevs())
        devices: list[dict[str, Any]] = []
        for i in range(count):
            caps = _WAVEINCAPSW()
            rc = int(winmm.waveInGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps)))
            if rc == 0:
                devices.append(
                    {
                        "id": i,
                        "name": str(caps.szPname).strip(),
                        "channels": int(caps.wChannels),
                    }
                )
        return devices

    def _resolve_device_id(self, device: str) -> tuple[int, str]:
        req = (device or "").strip()
        if not req or req.lower() == "default":
            return WAVE_MAPPER, "default"
        devices = self.list_input_devices()
        if req.isdigit():
            idx = int(req)
            for d in devices:
                if d["id"] == idx:
                    return idx, d["name"]
            raise ValueError(f"Audio input device index {idx} not found (available: {len(devices)})")
        low = req.lower()
        for d in devices:
            if low in d["name"].lower():
                return int(d["id"]), d["name"]
        avail = ", ".join(f"[{d['id']}] {d['name']}" for d in devices[:12])
        raise ValueError(f"Audio input device '{req}' not found. Available: {avail or '(none)'}")

    def stop(self) -> dict[str, Any]:
        with self._state_lock:
            ev = self._active_cancel
        if ev is not None:
            ev.set()
        return {"ok": True, "stopped": ev is not None}

    def record_wav(
        self,
        *,
        device: str = "",
        max_sec: float = 8.0,
        sample_rate: int = 16000,
        channels: int = 1,
        vad_silence_sec: float = 1.2,
        vad_threshold: float | None = None,
        dynamic_vad: bool | None = None,
        min_speech_sec: float = 0.30,
    ) -> dict[str, Any]:
        eff_vad_thr = 0.012 if vad_threshold is None else float(vad_threshold)
        eff_dynamic = (vad_threshold is None or abs(eff_vad_thr - 0.012) < 1e-9) if dynamic_vad is None else bool(dynamic_vad)
        if self._record_hook is not None:
            return self._record_hook(
                device=device or "default",
                max_sec=max_sec,
                sample_rate=sample_rate,
                channels=channels,
                vad_silence_sec=vad_silence_sec,
                vad_threshold=eff_vad_thr,
                min_speech_sec=min_speech_sec,
            )

        winmm = self._winmm()
        if self._winmm_override is None and os.name != "nt":
            return {"ok": False, "error": "Microphone capture via winmm is supported on Windows hosts"}
        if winmm is None:
            return {"ok": False, "error": "winmm unavailable"}

        sr = max(8000, min(48000, int(sample_rate)))
        ch = 1 if int(channels) <= 1 else 2
        dur_cap = max(0.5, min(60.0, float(max_sec)))
        dev_id, dev_name = self._resolve_device_id(device)

        if not self._lock.acquire(blocking=False):
            return {"ok": False, "busy": True, "error": "Microphone capture already in progress"}

        cancel_evt = threading.Event()
        with self._state_lock:
            self._active_cancel = cancel_evt

        try:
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
                return {"ok": False, "error": f"waveInOpen failed with code {rc} (device={dev_name})"}

            chunk_frames = max(160, int(sr * 0.20))
            chunk_bytes = chunk_frames * ch * 2
            n_bufs = 4
            bufs: list[Any] = []
            hdrs: list[_WAVEHDR] = []
            prepared: list[bool] = [False] * n_bufs
            queued: list[bool] = [False] * n_bufs
            collector = VadChunkCollector(
                sample_rate=sr,
                channels=ch,
                max_sec=dur_cap,
                vad_silence_sec=vad_silence_sec,
                vad_threshold=eff_vad_thr,
                dynamic_vad=eff_dynamic,
                min_speech_sec=min_speech_sec,
            )
            started = False
            capture_err = ""
            cleanup_warnings: list[str] = []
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
                for i in range(n_bufs):
                    rc = int(winmm.waveInPrepareHeader(h_in, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i])))
                    if rc != 0:
                        capture_err = f"waveInPrepareHeader[{i}] failed with code {rc}"
                        break
                    prepared[i] = True
                    rc = int(winmm.waveInAddBuffer(h_in, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i])))
                    if rc != 0:
                        capture_err = f"waveInAddBuffer[{i}] failed with code {rc}"
                        break
                    queued[i] = True

                if not capture_err:
                    rc = int(winmm.waveInStart(h_in))
                    if rc != 0:
                        capture_err = f"waveInStart failed with code {rc}"
                    else:
                        started = True

                if started:
                    deadline = time.monotonic() + dur_cap + 2.0
                    next_idx = 0
                    should_stop = False
                    while not should_stop:
                        if cancel_evt.is_set():
                            collector.stop_reason = "cancelled"
                            break
                        if time.monotonic() >= deadline:
                            collector.stop_reason = "capture_timeout"
                            break
                        hdr = hdrs[next_idx]
                        if hdr.dwFlags & WHDR_DONE:
                            queued[next_idx] = False
                            n_rec = int(hdr.dwBytesRecorded)
                            if n_rec > 0:
                                chunk = ctypes.string_at(hdr.lpData, min(n_rec, chunk_bytes))
                                should_stop = collector.feed(chunk)
                            if not should_stop and not cancel_evt.is_set():
                                hdr.dwBytesRecorded = 0
                                hdr.dwFlags &= ~WHDR_DONE
                                rc = int(winmm.waveInAddBuffer(h_in, ctypes.byref(hdr), ctypes.sizeof(hdr)))
                                if rc != 0:
                                    capture_err = f"waveInAddBuffer requeue failed with code {rc}"
                                    collector.stop_reason = "requeue_error"
                                    break
                                queued[next_idx] = True
                            next_idx = (next_idx + 1) % n_bufs
                        else:
                            time.sleep(0.015)
            finally:
                # Always reset if ANY buffer was queued or device started, so driver returns buffers before Unprepare/Close.
                if started or any(queued):
                    rc_rst = int(winmm.waveInReset(h_in))
                    if rc_rst != 0:
                        cleanup_warnings.append(f"waveInReset={rc_rst}")
                    t_end = time.monotonic() + 0.50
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
                        # Driver did not return this buffer; pin memory to avoid UAF.
                        still_in_driver = True
                        cleanup_warnings.append(f"buffer[{i}]_still_queued")
                        if len(self._leaked_refs) < 32:
                            self._leaked_refs.append((h_in, hdrs[i], bufs[i]))
                        continue
                    rc_unp = int(winmm.waveInUnprepareHeader(h_in, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i])))
                    if rc_unp != 0:
                        still_in_driver = True
                        cleanup_warnings.append(f"waveInUnprepareHeader[{i}]={rc_unp}")
                        if len(self._leaked_refs) < 32:
                            self._leaked_refs.append((h_in, hdrs[i], bufs[i]))
                    else:
                        prepared[i] = False

                if not still_in_driver:
                    rc_cls = int(winmm.waveInClose(h_in))
                    if rc_cls != 0:
                        cleanup_warnings.append(f"waveInClose={rc_cls}")
                        if len(self._leaked_refs) < 32:
                            self._leaked_refs.append((h_in, hdrs, bufs))

            if capture_err and collector.total_samples <= 0:
                out_err: dict[str, Any] = {
                    "ok": False,
                    "error": capture_err,
                    "stop_reason": collector.stop_reason or "capture_error",
                    "device": dev_name,
                }
                if cleanup_warnings:
                    out_err["cleanup_warnings"] = cleanup_warnings
                return out_err

            if collector.total_samples <= 0:
                reason = collector.stop_reason or "no_audio"
                out_empty: dict[str, Any] = {
                    "ok": False,
                    "error": f"No audio samples captured (stop_reason={reason}, device={dev_name})",
                    "stop_reason": reason,
                    "device": dev_name,
                }
                if cleanup_warnings:
                    out_empty["cleanup_warnings"] = cleanup_warnings
                return out_empty

            wav_bytes = collector.finalize_wav()
            stop_reason = collector.stop_reason or "completed"
            partial = bool(capture_err) or stop_reason in ("requeue_error", "capture_timeout")
            res: dict[str, Any] = {
                "ok": True,
                "wav_bytes": wav_bytes,
                "device": dev_name,
                "sample_rate": sr,
                "channels": ch,
                "duration_sec": round(collector.total_sec, 3),
                "speech_detected": collector.speech_detected,
                "peak_rms": round(collector.peak_rms, 4),
                "stop_reason": stop_reason,
                "bytes": len(wav_bytes),
            }
            if partial:
                res["partial"] = True
            if capture_err:
                res["warning"] = capture_err
            if cleanup_warnings:
                res["cleanup_warnings"] = cleanup_warnings
            return res
        finally:
            with self._state_lock:
                if self._active_cancel is cancel_evt:
                    self._active_cancel = None
            self._lock.release()

    def probe_devices(
        self,
        *,
        devices: list[str] | None = None,
        query: str = "",
        duration_sec: float = 0.6,
        sample_rate: int = 16000,
        max_devices: int = 8,
    ) -> dict[str, Any]:
        """
        Sample brief RMS amplitude across candidate input devices so an agent can
        interactively identify which mic / Voicemeeter channel carries live voice.
        """
        dur = max(0.3, min(2.0, float(duration_sec)))
        cap_n = max(1, min(16, int(max_devices)))
        all_devs = self.list_input_devices()
        targets: list[str] = []
        if devices:
            for item in devices:
                s = str(item or "").strip()
                if s:
                    targets.append(s)
        else:
            q = (query or "").strip().lower()
            for d in all_devs:
                if q and q not in d["name"].lower() and q != str(d["id"]):
                    continue
                targets.append(str(d["id"]))
        if not targets:
            targets = ["default"]
        targets = targets[:cap_n]

        results: list[dict[str, Any]] = []
        for req in targets:
            try:
                rec = self.record_wav(
                    device=req,
                    max_sec=dur,
                    sample_rate=sample_rate,
                    vad_silence_sec=0.0,
                    vad_threshold=0.008,
                )
            except Exception as e:
                results.append({"requested": req, "ok": False, "error": str(e), "peak_rms": 0.0, "has_signal": False})
                continue
            if rec.get("ok"):
                pk = float(rec.get("peak_rms") or 0.0)
                results.append(
                    {
                        "requested": req,
                        "ok": True,
                        "device": str(rec.get("device") or req),
                        "duration_sec": float(rec.get("duration_sec") or 0.0),
                        "peak_rms": round(pk, 4),
                        "has_signal": pk >= 0.008,
                    }
                )
            else:
                results.append(
                    {
                        "requested": req,
                        "ok": False,
                        "device": str(rec.get("device") or req),
                        "error": str(rec.get("error") or "probe failed"),
                        "peak_rms": 0.0,
                        "has_signal": False,
                    }
                )
        results.sort(key=lambda r: float(r.get("peak_rms") or 0.0), reverse=True)
        best = next((r for r in results if r.get("ok") and r.get("has_signal")), None)
        return {
            "ok": True,
            "probed": len(results),
            "duration_sec": dur,
            "best_device": best.get("device") if best else "",
            "results": results,
        }


class _TtsCancelled(Exception):
    """Internal sentinel raised when an in-flight TTS synthesis is cancelled."""


def split_tts_sentences(
    text: str,
    *,
    first_max_chars: int = 24,
    max_chars: int = 44,
) -> list[str]:
    """
    Split TTS text into natural spoken chunks for low-latency streaming playback.
    - First chunk is kept short (<= first_max_chars, splitting on clause comma if needed)
      so first-audio latency drops from ~10-15s to ~1.0-1.5s on local neural TTS.
    - Subsequent chunks target <= max_chars along sentence/clause boundaries.
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    first_cap = max(10, int(first_max_chars))
    body_cap = max(first_cap, int(max_chars))
    if len(clean) <= first_cap:
        return [clean]

    # 1. Split on strong sentence punctuation while keeping punctuation attached
    raw_parts = re.split(r"(?<=[。！？!?；;\n])", clean)
    sentences = [p.strip() for p in raw_parts if p and p.strip()]
    if not sentences:
        return [clean]

    def _split_long(seg: str, cap: int) -> list[str]:
        if len(seg) <= cap:
            return [seg]
        out: list[str] = []
        rem = seg.strip()
        while len(rem) > cap:
            # Prefer clause punctuation within [8 .. cap]
            cut = -1
            for m in re.finditer(r"[，、,：:—\-]", rem[: cap + 1]):
                if m.end() >= 8:
                    cut = m.end()
            if cut < 0:
                # Try whitespace boundary for English text
                sp = rem.rfind(" ", 8, cap + 1)
                if sp >= 8:
                    cut = sp + 1
            if cut < 0:
                # Check slightly ahead (+10 chars) for a natural comma before hard-cutting
                ahead = re.search(r"[，、,：:。！？!?；;]", rem[cap : cap + 10])
                if ahead:
                    cut = cap + ahead.end()
                else:
                    cut = cap
            head = rem[:cut].strip()
            if head:
                out.append(head)
            rem = rem[cut:].strip()
        if rem:
            out.append(rem)
        return out

    chunks: list[str] = []
    for s in sentences:
        cap = first_cap if not chunks else body_cap
        pieces = _split_long(s, cap)
        for pc in pieces:
            # Merge tiny trailing fragments (<= 4 chars) into previous chunk if it stays bounded
            if chunks and len(pc) <= 4 and (len(chunks[-1]) + len(pc)) <= (first_cap + 6 if len(chunks) == 1 else body_cap + 8):
                chunks[-1] = chunks[-1] + pc
            else:
                chunks.append(pc)
    return [c for c in chunks if c]


class TtsDriver:
    """
    Multi-backend TTS synthesis & speaker playback driver.
    Backends:
      - `gpt_sovits_v2`: POST {server_url}/tts (local GPT-SoVITS api_v2.py, returns WAV)
      - `hachimic`: POST {hachimic_url}/api/render + /api/job + /api/audio/{id} (cancelable)
      - `openai_compat`: POST {server_url}/v1/audio/speech (OpenAI/CosyVoice/Kokoro WAV)
      - `sapi`: Windows built-in System.Speech.Synthesis (zero-dependency offline fallback)
    """

    def __init__(self, root: Path, cfg: dict[str, Any], audio: AudioOutputDriver):
        self.root = root
        self.cfg = cfg
        self.audio = audio
        self._lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._stream_gen: int = 0
        self._stream_cancel: threading.Event | None = None
        self._stream_thread: threading.Thread | None = None
        self.on_tts_metric: Callable[[dict[str, Any]], None] | None = None
        self.on_playback_state: Callable[[bool, float], None] | None = None

    def cancel(self) -> dict[str, Any]:
        """Cancel any active streaming synthesis & immediately stop speaker playback."""
        with self._stream_lock:
            self._stream_gen += 1
            ev = self._stream_cancel
            self._stream_cancel = None
        if ev is not None:
            ev.set()
        res = self.audio.stop()
        cb = self.on_playback_state
        if cb is not None:
            try:
                cb(False, 0.0)
            except Exception:
                pass
        return {**res, "tts_cancelled": True}

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def _tts_cfg(self) -> dict[str, Any]:
        return dict((self.cfg.get("tts") or {}) if isinstance(self.cfg, dict) else {})

    def _synth_gpt_sovits_v2(
        self,
        text: str,
        *,
        tcfg: dict[str, Any],
        ref_audio_path: str = "",
        prompt_text: str = "",
        speed: float | None = None,
        text_lang: str = "",
        prompt_lang: str = "",
    ) -> bytes:
        url = str(tcfg.get("server_url") or "http://127.0.0.1:19881").rstrip("/")
        raw_ref = ref_audio_path or str(tcfg.get("ref_audio_path") or "").strip()
        if not raw_ref:
            raise ValueError("gpt_sovits_v2 requires tts.ref_audio_path (or ref_audio_path arg)")
        ref_path = str(Path(os.path.expandvars(raw_ref)).expanduser())
        p_text = prompt_text if prompt_text else str(tcfg.get("prompt_text") or "").strip()
        if not p_text:
            # Convenience: auto-read sibling .txt if present
            txt_sib = Path(ref_path).with_suffix(".txt")
            if txt_sib.is_file():
                p_text = txt_sib.read_text(encoding="utf-8", errors="replace").strip()

        payload = {
            "text": text,
            "text_lang": text_lang or str(tcfg.get("text_lang") or "zh"),
            "ref_audio_path": ref_path,
            "prompt_text": p_text,
            "prompt_lang": prompt_lang or str(tcfg.get("prompt_lang") or "zh"),
            "text_split_method": str(tcfg.get("text_split_method") or "cut5"),
            "batch_size": 1,
            "speed_factor": float(tcfg.get("speed_factor", 1.0) if speed is None else speed),
            "sample_steps": int(tcfg.get("sample_steps", 32)),
            "media_type": "wav",
            "streaming_mode": False,
        }
        timeout = float(tcfg.get("timeout_sec", 90.0))
        req = urllib.request.Request(
            f"{url}/tts",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"gpt_sovits_v2 HTTP {e.code}: {body}") from e

    def _synth_openai_compat(
        self,
        text: str,
        *,
        tcfg: dict[str, Any],
        voice: str = "",
        speed: float | None = None,
    ) -> bytes:
        base = str(tcfg.get("openai_base_url") or tcfg.get("server_url") or "").rstrip("/")
        if not base:
            raise ValueError("openai_compat TTS requires tts.openai_base_url or tts.server_url")
        if base.endswith("/audio/speech"):
            endpoint = base
        elif base.endswith("/v1"):
            endpoint = f"{base}/audio/speech"
        else:
            endpoint = f"{base}/v1/audio/speech"
        key_env = str(tcfg.get("openai_api_key_env") or "").strip()
        api_key = resolve_env_secret(key_env, self.root) if key_env else ""
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": str(tcfg.get("openai_model") or "tts-1"),
            "input": text,
            "voice": voice or str(tcfg.get("openai_voice") or "alloy"),
            "response_format": "wav",
            "speed": float(tcfg.get("speed_factor", 1.0) if speed is None else speed),
        }
        timeout = float(tcfg.get("timeout_sec", 60.0))
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"openai_compat TTS HTTP {e.code}: {body}") from e

    def _synth_hachimic(
        self,
        text: str,
        *,
        tcfg: dict[str, Any],
        voice: str = "",
        speed: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        if cancel_event is not None and cancel_event.is_set():
            raise _TtsCancelled()
        base = str(tcfg.get("hachimic_url") or "http://127.0.0.1:8794").rstrip("/")
        eff_voice = (voice or str(tcfg.get("hachimic_voice") or "kimi")).strip() or "kimi"
        timeout = float(tcfg.get("timeout_sec", 90.0))
        opener = _loopback_opener()
        headers = {"X-Voice-Studio": "1", "Content-Type": "application/json"}

        payload: dict[str, Any] = {"text": text, "voice": eff_voice, "temporary": True}
        eff_speed = tcfg.get("speed_factor") if speed is None else speed
        if eff_speed is not None and abs(float(eff_speed) - 1.0) > 1e-3:
            payload["speed"] = float(eff_speed)

        req = urllib.request.Request(
            f"{base}/api/render",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with opener.open(req, timeout=min(timeout, 20.0)) as resp:
                job = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"hachimic render HTTP {e.code}: {body}") from e

        job_id = str(job.get("id") or "")
        if not job_id:
            raise RuntimeError(f"hachimic render returned no job id: {job}")

        def _cancel_remote_job() -> None:
            try:
                creq = urllib.request.Request(
                    f"{base}/api/cancel",
                    data=json.dumps({"id": job_id}).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                opener.open(creq, timeout=2.5).close()
            except Exception:
                pass

        deadline = time.monotonic() + timeout
        audio_id = ""
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                _cancel_remote_job()
                raise _TtsCancelled()
            jreq = urllib.request.Request(
                f"{base}/api/job",
                data=json.dumps({"id": job_id}).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with opener.open(jreq, timeout=15.0) as jresp:
                state = json.loads(jresp.read().decode("utf-8", errors="replace"))
            st = str(state.get("state") or "")
            if st == "done":
                res = state.get("result") or {}
                audio_id = str(res.get("id") or "")
                break
            if st in ("failed", "cancelled"):
                if cancel_event is not None and cancel_event.is_set():
                    raise _TtsCancelled()
                raise RuntimeError(f"hachimic render {st}: {state.get('error') or 'unknown'}")
            if cancel_event is not None:
                if cancel_event.wait(0.12):
                    _cancel_remote_job()
                    raise _TtsCancelled()
            else:
                time.sleep(0.12)

        if not audio_id:
            _cancel_remote_job()
            if cancel_event is not None and cancel_event.is_set():
                raise _TtsCancelled()
            raise TimeoutError(f"hachimic render timed out after {timeout:.0f}s")

        if cancel_event is not None and cancel_event.is_set():
            raise _TtsCancelled()
        areq = urllib.request.Request(
            f"{base}/api/audio/{audio_id}",
            headers={"X-Voice-Studio": "1"},
            method="GET",
        )
        with opener.open(areq, timeout=20.0) as aresp:
            return aresp.read()

    def _synth_sapi(self, text: str, *, voice: str = "", speed: float | None = None) -> bytes:
        if os.name != "nt":
            raise RuntimeError("Windows SAPI TTS is only available on Windows")
        rate = 0
        if speed is not None:
            # Map speed ~0.5..2.0 onto SAPI Rate -5..5
            rate = max(-10, min(10, int(round((float(speed) - 1.0) * 6.0))))
        with tempfile.NamedTemporaryFile(prefix="skyboard_sapi_", suffix=".wav", delete=False) as tf:
            wav_path = tf.name
        try:
            ps = (
                "Add-Type -AssemblyName System.Speech;"
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                "$v = $env:SKYBOARD_SAPI_VOICE;"
                "if ($v) { $m = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -like ('*' + $v + '*') } | Select-Object -First 1; "
                "if ($m) { $s.SelectVoice($m.VoiceInfo.Name) } };"
                "$s.Rate = [int]$env:SKYBOARD_SAPI_RATE;"
                "$s.SetOutputToWaveFile($env:SKYBOARD_SAPI_OUT);"
                "$s.Speak($env:SKYBOARD_SAPI_TEXT);"
                "$s.Dispose();"
            )
            env = os.environ.copy()
            env["SKYBOARD_SAPI_TEXT"] = text
            env["SKYBOARD_SAPI_VOICE"] = voice
            env["SKYBOARD_SAPI_RATE"] = str(rate)
            env["SKYBOARD_SAPI_OUT"] = wav_path
            cp = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=30.0,
                env=env,
                encoding="utf-8",
                errors="replace",
            )
            if cp.returncode != 0:
                raise RuntimeError(f"SAPI failed (rc={cp.returncode}): {cp.stderr.strip()[:240]}")
            return Path(wav_path).read_bytes()
        finally:
            try:
                os.unlink(wav_path)
            except Exception:
                pass

    def synthesize(
        self,
        text: str,
        *,
        backend: str = "",
        voice: str = "",
        ref_audio_path: str = "",
        prompt_text: str = "",
        speed: float | None = None,
        text_lang: str = "",
        prompt_lang: str = "",
        cancel_event: threading.Event | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        if cancel_event is not None and cancel_event.is_set():
            raise _TtsCancelled()
        clean = (text or "").strip()
        if not clean:
            raise ValueError("TTS text must not be empty")
        tcfg = self._tts_cfg()
        chosen = (backend or str(tcfg.get("backend") or "gpt_sovits_v2")).strip().lower()
        if chosen == "auto":
            if tcfg.get("ref_audio_path") or ref_audio_path:
                chosen = "gpt_sovits_v2"
            elif tcfg.get("hachimic_url"):
                chosen = "hachimic"
            else:
                chosen = "sapi"
        fallback_sapi = bool(tcfg.get("fallback_sapi", True)) and (backend == "")

        def _run_one(name: str) -> bytes:
            if name == "gpt_sovits_v2":
                return self._synth_gpt_sovits_v2(
                    clean,
                    tcfg=tcfg,
                    ref_audio_path=ref_audio_path,
                    prompt_text=prompt_text,
                    speed=speed,
                    text_lang=text_lang,
                    prompt_lang=prompt_lang,
                )
            if name == "hachimic":
                return self._synth_hachimic(
                    clean,
                    tcfg=tcfg,
                    voice=voice,
                    speed=speed,
                    cancel_event=cancel_event,
                )
            if name == "openai_compat":
                return self._synth_openai_compat(clean, tcfg=tcfg, voice=voice, speed=speed)
            if name == "sapi":
                return self._synth_sapi(clean, voice=voice, speed=speed)
            raise ValueError(f"Unknown TTS backend: '{name}' (use gpt_sovits_v2, hachimic, openai_compat, or sapi)")

        t0 = time.monotonic()
        fallback_used = False
        primary_err = ""
        try:
            wav_bytes = _run_one(chosen)
            actual_backend = chosen
        except _TtsCancelled:
            raise
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                raise _TtsCancelled() from e
            if fallback_sapi and chosen != "sapi" and os.name == "nt":
                primary_err = str(e)
                wav_bytes = self._synth_sapi(clean, voice=voice, speed=speed)
                actual_backend = "sapi"
                fallback_used = True
            else:
                raise
        dt_ms = int((time.monotonic() - t0) * 1000)
        return wav_bytes, {
            "backend": actual_backend,
            "fallback_used": fallback_used,
            "primary_error": primary_err,
            "synth_ms": dt_ms,
            "bytes": len(wav_bytes),
        }

    def speak(
        self,
        text: str,
        *,
        device: str = "",
        volume: float | None = None,
        backend: str = "",
        voice: str = "",
        ref_audio_path: str = "",
        prompt_text: str = "",
        speed: float | None = None,
        text_lang: str = "",
        prompt_lang: str = "",
        wait: bool = False,
        save_path: str = "",
        play: bool = True,
        stream_sentences: bool | None = None,
    ) -> dict[str, Any]:
        import queue as _queue

        clean = (text or "").strip()
        if not clean:
            raise ValueError("TTS text must not be empty")
        tcfg = self._tts_cfg()
        eff_dev = device if device else str(tcfg.get("default_device") or "")
        eff_vol = float(tcfg.get("default_volume", 1.0) if volume is None else volume)
        use_stream = (
            bool(tcfg.get("stream_sentences", True))
            if stream_sentences is None
            else bool(stream_sentences)
        )

        # Sentence-streaming producer/consumer pipeline for low-latency live speech:
        # - Non-blocking (`wait=False`) returns immediately so UI cards & turn flow never stall.
        # - Synthesizes chunk N+1 in parallel while chunk N plays out of the speaker.
        # - Fully cancelable via `tts.cancel()` (aborts in-flight HachiMic render & stops audio).
        if play and not save_path and use_stream:
            chunks = split_tts_sentences(clean)
            if not chunks:
                raise ValueError("TTS text must not be empty")
            with self._stream_lock:
                self._stream_gen += 1
                my_gen = self._stream_gen
                prev_ev = self._stream_cancel
                cancel_evt = threading.Event()
                self._stream_cancel = cancel_evt
            if prev_ev is not None:
                prev_ev.set()
            self.audio.stop()

            state_box: dict[str, Any] = {
                "ok": True,
                "played": False,
                "chunks_total": len(chunks),
                "chunks_played": 0,
                "first_synth_ms": 0,
                "synth_ms": 0,
                "duration_sec": 0.0,
                "backend": "",
                "device": eff_dev or "default",
                "error": None,
                "cancelled": False,
            }
            t_req_start = time.monotonic()
            q: _queue.Queue[Any] = _queue.Queue(maxsize=2)
            _SENTINEL = object()

            def _producer() -> None:
                try:
                    for idx, ch in enumerate(chunks):
                        if cancel_evt.is_set():
                            break
                        try:
                            wav_b, meta = self.synthesize(
                                ch,
                                backend=backend,
                                voice=voice,
                                ref_audio_path=ref_audio_path,
                                prompt_text=prompt_text,
                                speed=speed,
                                text_lang=text_lang,
                                prompt_lang=prompt_lang,
                                cancel_event=cancel_evt,
                            )
                        except _TtsCancelled:
                            break
                        except Exception as e:
                            q.put(("error", idx, ch, e))
                            break
                        if cancel_evt.is_set():
                            break
                        while not cancel_evt.is_set():
                            try:
                                q.put(("chunk", idx, ch, wav_b, meta), timeout=0.1)
                                break
                            except _queue.Full:
                                continue
                finally:
                    while True:
                        try:
                            q.put(_SENTINEL, timeout=0.1)
                            break
                        except _queue.Full:
                            if cancel_evt.is_set():
                                try:
                                    q.get_nowait()
                                except Exception:
                                    pass
                                continue

            def _consumer() -> None:
                cb_state = self.on_playback_state
                if cb_state is not None:
                    try:
                        cb_state(True, 0.0)
                    except Exception:
                        pass
                prod = threading.Thread(target=_producer, name=f"skyboard-tts-prod-{my_gen}", daemon=True)
                prod.start()
                try:
                    while True:
                        if cancel_evt.is_set():
                            state_box["cancelled"] = True
                            break
                        try:
                            item = q.get(timeout=0.12)
                        except _queue.Empty:
                            continue
                        if item is _SENTINEL:
                            break
                        kind = item[0]
                        if kind == "error":
                            _, _idx, _ch, err = item
                            state_box["error"] = err
                            if state_box["chunks_played"] == 0:
                                state_box["ok"] = False
                            break
                        _, idx, ch, wav_b, meta = item
                        if cancel_evt.is_set():
                            state_box["cancelled"] = True
                            break
                        t_play = time.monotonic()
                        play_res = self.audio.play_wav_bytes(wav_b, device=eff_dev, volume=eff_vol, wait=True)
                        dur_s = float(play_res.get("duration_sec") or 0.0)
                        s_ms = int(meta.get("synth_ms") or 0)
                        if state_box["chunks_played"] == 0:
                            state_box["first_synth_ms"] = s_ms
                        state_box["chunks_played"] += 1
                        state_box["synth_ms"] += s_ms
                        state_box["duration_sec"] += dur_s
                        state_box["backend"] = str(meta.get("backend") or state_box["backend"])
                        state_box["device"] = str(play_res.get("device") or state_box["device"])
                        state_box["played"] = bool(state_box["played"] or play_res.get("played", False))
                        cb_m = self.on_tts_metric
                        if cb_m is not None:
                            try:
                                cb_m({
                                    "text_len": len(ch),
                                    "backend": str(meta.get("backend") or ""),
                                    "synth_ms": s_ms,
                                    "audio_dur_sec": dur_s,
                                    "started_mono": t_req_start,
                                    "play_start_mono": t_play,
                                    "played": bool(play_res.get("played", False)),
                                    "wait": bool(wait),
                                    "streaming": True,
                                    "chunk_index": idx,
                                    "chunks_total": len(chunks),
                                })
                            except Exception:
                                pass
                finally:
                    cancel_evt.set()
                    prod.join(timeout=1.0)
                    with self._stream_lock:
                        is_current = self._stream_gen == my_gen
                        if is_current:
                            self._stream_cancel = None
                    if is_current and cb_state is not None:
                        try:
                            cb_state(False, 0.35 if state_box["played"] and not state_box["cancelled"] else 0.0)
                        except Exception:
                            pass

            th = threading.Thread(target=_consumer, name=f"skyboard-tts-stream-{my_gen}", daemon=True)
            with self._stream_lock:
                self._stream_thread = th
            th.start()

            if not wait:
                return {
                    "ok": True,
                    "streaming": True,
                    "queued": True,
                    "played": True,
                    "chunks": len(chunks),
                    "first_chunk": chunks[0],
                    "text_len": len(clean),
                    "device": eff_dev or "default",
                    "wav_path": "",
                }

            th.join()
            if state_box["error"] is not None and not state_box["played"]:
                raise state_box["error"]
            return {
                "ok": bool(state_box["ok"]),
                "streaming": True,
                "played": bool(state_box["played"]),
                "cancelled": bool(state_box["cancelled"]),
                "chunks": len(chunks),
                "chunks_played": int(state_box["chunks_played"]),
                "first_synth_ms": int(state_box["first_synth_ms"]),
                "synth_ms": int(state_box["synth_ms"]),
                "duration_sec": round(float(state_box["duration_sec"]), 3),
                "backend": str(state_box["backend"]),
                "device": str(state_box["device"]),
                "wav_path": "",
            }

        t_start = time.monotonic()
        with self._lock:
            wav_bytes, meta = self.synthesize(
                clean,
                backend=backend,
                voice=voice,
                ref_audio_path=ref_audio_path,
                prompt_text=prompt_text,
                speed=speed,
                text_lang=text_lang,
                prompt_lang=prompt_lang,
            )
        saved = ""
        if save_path:
            p = Path(os.path.expandvars(save_path)).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(wav_bytes)
            saved = str(p)

        if not play:
            _, nch, _, sr, dur = parse_and_scale_wav(wav_bytes, volume=1.0)
            return {
                "ok": True,
                **meta,
                "played": False,
                "wav_path": saved,
                "duration_sec": round(dur, 3),
                "sample_rate": sr,
                "channels": nch,
            }

        t_play_start = time.monotonic()
        play_res = self.audio.play_wav_bytes(wav_bytes, device=eff_dev, volume=eff_vol, wait=wait)
        cb = self.on_tts_metric
        if cb is not None:
            try:
                cb({
                    "text_len": len(clean),
                    "backend": str(meta.get("backend") or ""),
                    "synth_ms": int(meta.get("synth_ms") or 0),
                    "audio_dur_sec": float(play_res.get("duration_sec") or 0.0),
                    "started_mono": t_start,
                    "play_start_mono": t_play_start,
                    "played": bool(play_res.get("played", False)),
                    "wait": bool(wait),
                })
            except Exception:
                pass
        return {
            **play_res,
            **meta,
            "wav_path": saved,
        }


def _encode_multipart_wav(wav_bytes: bytes, fields: dict[str, str], filename: str = "audio.wav") -> tuple[bytes, str]:
    boundary = f"----SkyboardAsr{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for k, v in fields.items():
        if not v:
            continue
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
    )
    parts.append(wav_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class AsrDriver:
    """
    Multi-backend speech-to-text driver:
      - `hachimic`: POST {hachimic_url}/api/transcribe (SenseVoice local server, JSON base64 WAV)
      - `openai_compat`: POST {base}/v1/audio/transcriptions (Whisper / FunASR multipart WAV)
    """

    def __init__(self, root: Path, cfg: dict[str, Any]):
        self.root = root
        self.cfg = cfg

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def _asr_cfg(self) -> dict[str, Any]:
        return dict((self.cfg.get("asr") or {}) if isinstance(self.cfg, dict) else {})

    def _transcribe_hachimic(self, wav_bytes: bytes, *, acfg: dict[str, Any]) -> str:
        base = str(acfg.get("hachimic_url") or "http://127.0.0.1:8794").rstrip("/")
        timeout = float(acfg.get("timeout_sec", 45.0))
        opener = _loopback_opener()
        payload = {"wav": base64.b64encode(wav_bytes).decode("ascii")}
        req = urllib.request.Request(
            f"{base}/api/transcribe",
            data=json.dumps(payload).encode("utf-8"),
            headers={"X-Voice-Studio": "1", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"hachimic transcribe HTTP {e.code}: {body}") from e
        return str(data.get("text") or "").strip()

    def _transcribe_openai_compat(
        self,
        wav_bytes: bytes,
        *,
        acfg: dict[str, Any],
        language: str = "",
        model: str = "",
    ) -> str:
        base = str(acfg.get("openai_base_url") or "").rstrip("/")
        if not base:
            raise ValueError("openai_compat ASR requires asr.openai_base_url")
        if base.endswith("/audio/transcriptions"):
            endpoint = base
        elif base.endswith("/v1"):
            endpoint = f"{base}/audio/transcriptions"
        else:
            endpoint = f"{base}/v1/audio/transcriptions"

        key_env = str(acfg.get("openai_api_key_env") or "").strip()
        api_key = resolve_env_secret(key_env, self.root) if key_env else ""
        fields = {
            "model": model or str(acfg.get("openai_model") or "whisper-1"),
            "language": language or str(acfg.get("language") or ""),
            "response_format": "json",
        }
        body, ctype = _encode_multipart_wav(wav_bytes, fields)
        headers = {"Content-Type": ctype}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        timeout = float(acfg.get("timeout_sec", 45.0))
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"openai_compat ASR HTTP {e.code}: {err_body}") from e
        try:
            data = json.loads(raw)
            return str(data.get("text") or "").strip()
        except Exception:
            return raw.strip()

    def transcribe_wav(
        self,
        wav_bytes: bytes,
        *,
        backend: str = "",
        language: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        if not wav_bytes:
            return {"ok": False, "error": "Empty WAV bytes"}
        acfg = self._asr_cfg()
        chosen = (backend or str(acfg.get("backend") or "hachimic")).strip().lower()
        if chosen == "auto":
            chosen = "openai_compat" if (acfg.get("openai_base_url") and not acfg.get("hachimic_url")) else "hachimic"
        t0 = time.monotonic()
        if chosen == "hachimic":
            text = self._transcribe_hachimic(wav_bytes, acfg=acfg)
        elif chosen == "openai_compat":
            text = self._transcribe_openai_compat(wav_bytes, acfg=acfg, language=language, model=model)
        else:
            raise ValueError(f"Unknown ASR backend: '{chosen}' (use hachimic or openai_compat)")
        dt_ms = int((time.monotonic() - t0) * 1000)
        return {"ok": True, "text": text, "backend": chosen, "asr_ms": dt_ms, "bytes": len(wav_bytes)}

    def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        *,
        backend: str = "",
        language: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        """Non-throwing convenience wrapper around `transcribe_wav` for background voice callbacks."""
        try:
            return self.transcribe_wav(wav_bytes, backend=backend, language=language, model=model)
        except Exception as e:
            return {"ok": False, "text": "", "error": str(e)}
