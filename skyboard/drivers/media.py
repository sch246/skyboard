# -*- coding: utf-8 -*-
"""
On-Demand Media Drivers for Skyboard:
  - CameraDriver: zero-resident USB/UVC camera capture via OpenCV (open -> grab -> release).
  - AudioOutputDriver: zero-dependency Windows multi-device WAV playback via winmm.dll
    (supports selecting real speakers, headphones, or Voicemeeter virtual mic inputs + PCM volume).
  - TtsDriver: multi-backend TTS synthesis (GPT-SoVITS v2 HTTP API, OpenAI-compatible audio/speech,
    and built-in Windows SAPI fallback).
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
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


class TtsDriver:
    """
    Multi-backend TTS synthesis & speaker playback driver.
    Backends:
      - `gpt_sovits_v2`: POST {server_url}/tts (local GPT-SoVITS api_v2.py, returns WAV)
      - `openai_compat`: POST {server_url}/v1/audio/speech (OpenAI/CosyVoice/Kokoro WAV)
      - `sapi`: Windows built-in System.Speech.Synthesis (zero-dependency offline fallback)
    """

    def __init__(self, root: Path, cfg: dict[str, Any], audio: AudioOutputDriver):
        self.root = root
        self.cfg = cfg
        self.audio = audio
        self._lock = threading.Lock()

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
    ) -> tuple[bytes, dict[str, Any]]:
        clean = (text or "").strip()
        if not clean:
            raise ValueError("TTS text must not be empty")
        tcfg = self._tts_cfg()
        chosen = (backend or str(tcfg.get("backend") or "gpt_sovits_v2")).strip().lower()
        if chosen == "auto":
            chosen = "gpt_sovits_v2" if tcfg.get("ref_audio_path") or ref_audio_path else "sapi"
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
            if name == "openai_compat":
                return self._synth_openai_compat(clean, tcfg=tcfg, voice=voice, speed=speed)
            if name == "sapi":
                return self._synth_sapi(clean, voice=voice, speed=speed)
            raise ValueError(f"Unknown TTS backend: '{name}' (use gpt_sovits_v2, openai_compat, or sapi)")

        t0 = time.monotonic()
        fallback_used = False
        primary_err = ""
        try:
            wav_bytes = _run_one(chosen)
            actual_backend = chosen
        except Exception as e:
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
    ) -> dict[str, Any]:
        tcfg = self._tts_cfg()
        eff_dev = device if device else str(tcfg.get("default_device") or "")
        eff_vol = float(tcfg.get("default_volume", 1.0) if volume is None else volume)
        with self._lock:
            wav_bytes, meta = self.synthesize(
                text,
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

        play_res = self.audio.play_wav_bytes(wav_bytes, device=eff_dev, volume=eff_vol, wait=wait)
        return {
            **play_res,
            **meta,
            "wav_path": saved,
        }
