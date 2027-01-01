"""
Contract tests for Skyboard Direct Control (PeerLinkServer + DirectControlHub + SkyboardClient)
and On-Demand Media/TTS Drivers (WAV PCM scaling + GPT-SoVITS v2 / OpenAI-compat synthesis).

Guards:
- Direct tool allowlist (`off` / `desktop` / `all`), `authority='guide'` blocking writes &
  `clipboard_read(pull_from_focus=True)`, and `speak.save_path` blocked in `desktop` mode
- Real `plugins.desktop_tools.register(host)` wiring (`play_audio(volume=None)`, `draw_overlay`, `zoom_crop`)
- Media tools run lock-free relative to `_agent_lock` so `play_audio(stop=True)` interrupts active `speak(wait=True)`
- Real `DeltaBundle` / `DeltaEvent` serialization preserves `score`, `bbox`, and `extra_note` over `/api/events`
- `default_provider='none'` config validation & `NullProvider` boot without API keys
- WAV PCM 16-bit volume scaling (with int16 saturation clamping) & GPT-SoVITS v2 / OpenAI-compat HTTP roundtrips
"""

from __future__ import annotations

import base64
import copy
import ctypes
import email.parser
import email.policy
import io
import json
import socket
import tempfile
import threading
import time
import unittest
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from plugins.desktop_tools import register as register_desktop_tools
from skyboard.agent import OverlayDirective
from skyboard.config import DEFAULT_CONFIG, validate_config
from skyboard.direct_client import SkyboardClient, SkyboardDirectError
from skyboard.direct_control import DirectControlHub
from skyboard.drivers.av_ring import AVRingWatcher, DeltaBundle, DeltaEvent
from skyboard.drivers.media import (
    AsrDriver,
    AudioInputDriver,
    AudioOutputDriver,
    TtsDriver,
    VadChunkCollector,
    encode_pcm16_wav,
    parse_and_scale_wav,
)
from skyboard.peer_link import PeerLinkServer
from skyboard.plugins import PluginHost
from skyboard.providers import NullProvider, build_provider


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_pcm16_wav(samples: list[int], sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return buf.getvalue()


class _StubRuntimeCtx:
    """Minimal runtime context implementing the methods invoked by real plugins/desktop_tools."""

    def __init__(self) -> None:
        self._overlay_sink = None
        self.refreshed = 0
        self.cur_bgr = None
        self.speak_started = threading.Event()
        self.speak_unblock = threading.Event()
        self.stop_calls = 0

    def set_frame(self, bgr: Any, hwnd: int) -> None:
        self.cur_bgr = bgr

    def set_overlay_sink(self, sink) -> None:
        self._overlay_sink = sink

    def emit_overlay(self, directive: OverlayDirective) -> None:
        if self._overlay_sink:
            self._overlay_sink(directive)

    def cua_click(self, x: int, y: int, double: bool, right: bool) -> dict[str, Any]:
        return {"ok": True, "clicked": [x, y], "double": double, "right": right}

    def zoom_crop(self, box: list[int]) -> dict[str, Any]:
        return {"ok": True, "box": box, "_extra_images": [{"label": "z", "b64": "QUJD"}]}

    def clipboard_read(self, *, pull_from_focus: bool = False, **_kw: Any) -> dict[str, Any]:
        return {"ok": True, "pull_from_focus": pull_from_focus}

    def speak(self, *, text: str, wait: bool = False, **_kw: Any) -> dict[str, Any]:
        if wait:
            self.speak_started.set()
            self.speak_unblock.wait(timeout=3.0)
        return {"ok": True, "text": text, "interrupted": self.stop_calls > 0}

    def play_audio(self, *, volume: float = 1.0, stop: bool = False, **_kw: Any) -> dict[str, Any]:
        if stop:
            self.stop_calls += 1
            self.speak_unblock.set()
            return {"ok": True, "stopped": True}
        return {"ok": True, "volume": volume}

    def audio_inputs(self) -> dict[str, Any]:
        return {"ok": True, "count": 1, "devices": [{"id": 0, "name": "Blue Snowball"}], "loopback_ready": True}

    def listen(self, *, source: str = "mic", seconds: float = 6.0, stop: bool = False, **_kw: Any) -> dict[str, Any]:
        if stop:
            return {"ok": True, "stopped": True}
        return {"ok": True, "source": source, "seconds": seconds, "text": "测试听写"}


class TestDirectControlAndMedia(unittest.TestCase):
    def test_null_provider_and_config_validation(self) -> None:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["general"]["default_provider"] = "none"
        cfg["peer_link"]["direct_tools"] = "desktop"
        cfg["peer_link"]["event_routing"] = "direct"
        self.assertEqual(validate_config(cfg), [])

        prov = build_provider("none", cfg, Path("/tmp"))
        self.assertIsInstance(prov, NullProvider)
        with self.assertRaises(RuntimeError):
            prov.generate("sys", [], [])

        bad = copy.deepcopy(cfg)
        bad["peer_link"]["direct_tools"] = "root_all"
        bad["peer_link"]["event_routing"] = "bogus"
        errs = validate_config(bad)
        self.assertEqual(len(errs), 2)

    def test_peer_link_direct_tools_real_plugin_and_event_serialization(self) -> None:
        port = _free_port()
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["peer_link"].update(
            {
                "enabled": True,
                "host": "127.0.0.1",
                "port": port,
                "auth_token": "test-direct-tok",
                "auth_token_env": "",
                "direct_tools": "desktop",
                "event_routing": "direct",
            }
        )

        ctx = _StubRuntimeCtx()
        host = PluginHost(Path("/tmp"), cfg, ctx)
        register_desktop_tools(host)
        overlays: list[OverlayDirective] = []
        hooks = {"before": 0, "after": 0}

        hub = DirectControlHub(
            host=host,
            tool_ctx=ctx,
            lock=threading.Lock(),
            get_cfg=lambda: cfg,
            on_overlay=lambda d: overlays.append(d),
            on_refresh_frame=lambda: setattr(ctx, "refreshed", ctx.refreshed + 1),
            on_before_desktop_action=lambda: hooks.__setitem__("before", hooks["before"] + 1),
            on_after_action=lambda: hooks.__setitem__("after", hooks["after"] + 1),
        )

        srv = PeerLinkServer(
            Path("/tmp"),
            cfg,
            get_status=lambda: {"ok": True},
            get_history=lambda _n: {"replies": [], "inputs": []},
            get_screen=lambda: {"ok": True, "image_b64": ""},
            get_clipboard=lambda _s, _m, _q: {"ok": True},
            handle_message=lambda _b: {"ok": True},
            handle_command=lambda _c, _a: {"ok": True},
            handle_bind=lambda _b: {"ok": True},
            get_tools=hub.list_tools,
            handle_tool=hub.call_tool,
            get_events=lambda dr, lim, img, w, seq: hub.get_events(
                drain=dr, limit=lim, include_images=img, wait_sec=w, after_seq=seq
            ),
            handle_speak=lambda body: hub.call_tool("speak", dict(body or {}), {"refresh_frame": False}),
            handle_listen=lambda body: hub.call_tool("listen", dict(body or {}), {"refresh_frame": False}),
        )
        self.assertTrue(srv.start(cfg))
        try:
            cli = SkyboardClient(f"http://127.0.0.1:{port}", token="test-direct-tok")

            # 1. Auth enforced
            bad_cli = SkyboardClient(f"http://127.0.0.1:{port}", token="wrong")
            with self.assertRaises(SkyboardDirectError) as cm:
                bad_cli.tools()
            self.assertEqual(cm.exception.status, 401)

            # 2. Real desktop_tools policy: desktop allows click/draw/zoom/speak, blocks run_shell & speak.save_path
            tinfo = cli.tools()
            by_name = {t["name"]: t for t in tinfo["tools"]}
            self.assertTrue(by_name["cua_click"]["allowed"])
            self.assertTrue(by_name["speak"]["allowed"])
            self.assertFalse(by_name["run_shell"]["allowed"])

            with self.assertRaises(SkyboardDirectError) as cm2:
                cli.call("run_shell", {"command": "echo hi"})
            self.assertEqual(cm2.exception.status, 403)

            with self.assertRaises(SkyboardDirectError) as cm_save:
                cli.speak("nope", save_path="/tmp/should_not_write.wav")
            self.assertEqual(cm_save.exception.status, 403)

            with self.assertRaises(SkyboardDirectError) as cm_lsave:
                cli.listen(source="loopback", save_path="/tmp/should_not_write.wav")
            self.assertEqual(cm_lsave.exception.status, 403)

            r_in = cli.audio_inputs()
            self.assertTrue(r_in["ok"])
            self.assertEqual(r_in["result"]["devices"][0]["name"], "Blue Snowball")
            r_listen = cli.listen(source="loopback", seconds=4.0)
            self.assertTrue(r_listen["ok"])
            self.assertEqual(r_listen["result"]["text"], "测试听写")

            # 3. Click, draw, zoom, and play_audio(volume=None) all work cleanly
            r_click = cli.click(320, 640)
            self.assertTrue(r_click["ok"])
            self.assertEqual(r_click["result"]["clicked"], [320, 640])
            self.assertEqual(hooks["before"], 1)
            self.assertEqual(hooks["after"], 1)

            r_draw = cli.draw("hello direct", annotations=[{"type": "arrow", "to": [100, 200]}])
            self.assertTrue(r_draw["ok"])
            self.assertEqual(len(overlays), 1)
            self.assertEqual(overlays[0].top_toast, "hello direct")

            r_zoom = cli.call("zoom_crop", {"box": [0, 0, 100, 100]})
            self.assertEqual(ctx.refreshed, 1)
            self.assertEqual(r_zoom["images"], [{"label": "z", "b64": "QUJD"}])

            r_null_vol = cli.call("play_audio", {"volume": None, "path": "x.wav"})
            self.assertTrue(r_null_vol["ok"])
            self.assertEqual(r_null_vol["result"]["volume"], 1.0)

            # 4. Concurrent play_audio(stop=True) must NOT deadlock behind blocking speak(wait=True)
            speak_out: dict[str, Any] = {}

            def _run_blocking_speak():
                speak_out.update(cli.speak("blocking speech", wait=True))

            th = threading.Thread(target=_run_blocking_speak, daemon=True)
            th.start()
            self.assertTrue(ctx.speak_started.wait(timeout=2.0))
            t_stop0 = time.monotonic()
            stop_res = cli.call("play_audio", {"stop": True})
            self.assertTrue(stop_res["ok"])
            self.assertLess(time.monotonic() - t_stop0, 1.0)
            th.join(timeout=2.0)
            self.assertFalse(th.is_alive())
            self.assertTrue(speak_out.get("result", {}).get("interrupted"))

            # 5. guide authority blocks cua_click AND clipboard_read(pull_from_focus=True), keeps read-only working
            cfg["general"]["authority"] = "guide"
            with self.assertRaises(SkyboardDirectError) as cm3:
                cli.click(10, 10)
            self.assertEqual(cm3.exception.status, 403)
            with self.assertRaises(SkyboardDirectError) as cm_clip:
                cli.call("clipboard_read", {"pull_from_focus": True})
            self.assertEqual(cm_clip.exception.status, 403)
            self.assertTrue(cli.call("clipboard_read", {"pull_from_focus": False})["ok"])

            # 6. Long-poll /api/events with REAL DeltaBundle + DeltaEvent preserves score, bbox, extra_note
            def _fire_real_bundle():
                time.sleep(0.10)
                hub.record_event(
                    DeltaBundle(
                        trigger_reason="wait_text_appear",
                        events=[
                            DeltaEvent(
                                ts=1234.5,
                                kind="ui_change",
                                summary="matched OK",
                                score=7.25,
                                bbox=[100, 200, 300, 400],
                                window_title="Meeting",
                            )
                        ],
                        timeline_text="t0: matched OK",
                        storyboards=[{"label": "s1", "b64": "AAAA"}],
                        window_title="Meeting",
                        hwnd=42,
                        event_id="ev-real-1",
                        extra_note="block=ok_btn",
                    )
                )

            t0 = time.monotonic()
            threading.Thread(target=_fire_real_bundle, daemon=True).start()
            ev_res = cli.events(wait_sec=3.0, drain=True, include_images=False)
            self.assertLess(time.monotonic() - t0, 1.5)
            self.assertEqual(ev_res["count"], 1)
            self.assertEqual(ev_res["remaining"], 0)
            ev0 = ev_res["events"][0]
            self.assertEqual(ev0["trigger_reason"], "wait_text_appear")
            self.assertEqual(ev0["extra_note"], "block=ok_btn")
            self.assertEqual(ev0["events"][0]["score"], 7.25)
            self.assertEqual(ev0["events"][0]["bbox"], [100, 200, 300, 400])
            self.assertEqual(ev0["storyboard_count"], 1)
            self.assertNotIn("storyboards", ev0)
        finally:
            srv.stop()

    def test_wav_scaling_and_tts_backends(self) -> None:
        raw_wav = _make_pcm16_wav([1000, -2000, 20000, -30000], sr=32000)

        pcm_half, nch, sw, sr, dur = parse_and_scale_wav(raw_wav, volume=0.5)
        self.assertEqual((nch, sw, sr), (1, 2, 32000))
        self.assertGreater(dur, 0.0)
        self.assertEqual(np.frombuffer(pcm_half, dtype="<i2").tolist(), [500, -1000, 10000, -15000])

        pcm_loud, _, _, _, _ = parse_and_scale_wav(raw_wav, volume=2.0)
        self.assertEqual(np.frombuffer(pcm_loud, dtype="<i2").tolist(), [2000, -4000, 32767, -32768])

        received: list[tuple[str, dict[str, Any]]] = []

        class _TtsHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt, *_args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                received.append((self.path, body))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(raw_wav)))
                self.end_headers()
                self.wfile.write(raw_wav)

        tts_port = _free_port()
        tts_srv = HTTPServer(("127.0.0.1", tts_port), _TtsHandler)
        threading.Thread(target=tts_srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                ref_wav = Path(td) / "refer.wav"
                ref_txt = Path(td) / "refer.txt"
                out_wav = Path(td) / "spoken.wav"
                ref_wav.write_bytes(raw_wav)
                ref_txt.write_text("参考语音文本", encoding="utf-8")

                played: list[tuple[int, str, float, bool]] = []
                audio = AudioOutputDriver(
                    player_hook=lambda pcm, _c, _w, _sr, dev, vol, wait: (
                        played.append((len(pcm), dev, vol, wait)),
                        {"ok": True, "played": True, "device": dev, "volume": vol},
                    )[1]
                )
                cfg = copy.deepcopy(DEFAULT_CONFIG)
                cfg["tts"].update(
                    {
                        "backend": "gpt_sovits_v2",
                        "server_url": f"http://127.0.0.1:{tts_port}",
                        "ref_audio_path": str(ref_wav),
                        "prompt_text": "",
                        "fallback_sapi": False,
                        "default_device": "扬声器1",
                    }
                )
                tts = TtsDriver(Path(td), cfg, audio)
                res = tts.speak("你好世界", volume=0.6, wait=True, save_path=str(out_wav))
                self.assertTrue(res["ok"])
                self.assertEqual(res["backend"], "gpt_sovits_v2")
                self.assertTrue(out_wav.is_file())
                self.assertEqual(received[0][0], "/tts")
                self.assertEqual(received[0][1]["prompt_text"], "参考语音文本")
                self.assertEqual(played, [(len(pcm_half), "扬声器1", 0.6, True)])

                # OpenAI-compat TTS builds /v1/audio/speech cleanly from bare host URL
                res_oai = tts.speak("hello openai", backend="openai_compat", play=False)
                self.assertTrue(res_oai["ok"])
                self.assertEqual(received[1][0], "/v1/audio/speech")
                self.assertEqual(received[1][1]["input"], "hello openai")
                self.assertEqual(received[1][1]["response_format"], "wav")
        finally:
            tts_srv.shutdown()
            tts_srv.server_close()

    def test_loopback_ring_vad_and_hachimic_tts_asr(self) -> None:
        # 1. AVRingWatcher 30s loopback ring: distinct-amplitude FIFO eviction, wall-clock gaps, staleness, & sr cap
        av = AVRingWatcher(copy.deepcopy(DEFAULT_CONFIG))
        sr = 48000
        for i in range(35):  # push 35 x 1s chunks with distinct constant amplitudes (i+1)*200
            val = (i + 1) * 200
            chunk = np.full(sr, val, dtype="<i2").tobytes()
            av.push_loopback_pcm(chunk, sample_rate=sr, now=100.0 + i)

        # At t=134.0 (immediately after chunk #34), last 3s MUST be chunks 32, 33, 34 (values 6600, 6800, 7000)
        cap = av.get_recent_loopback_wav(seconds=3.0, target_sr=16000, now=134.0)
        self.assertTrue(cap["ok"])
        self.assertEqual(cap["sample_rate"], 16000)
        self.assertAlmostEqual(cap["duration_sec"], 3.0, delta=0.05)
        pcm, nch, sw, out_sr, dur = parse_and_scale_wav(cap["wav_bytes"], volume=1.0)
        self.assertEqual((nch, sw, out_sr), (1, 2, 16000))
        self.assertAlmostEqual(dur, 3.0, delta=0.05)
        arr = np.frombuffer(pcm, dtype="<i2")
        self.assertAlmostEqual(float(arr[4000:12000].mean()), 6600.0, delta=50.0)
        self.assertAlmostEqual(float(arr[20000:28000].mean()), 6800.0, delta=50.0)
        self.assertAlmostEqual(float(arr[36000:44000].mean()), 7000.0, delta=50.0)

        # Natural wall-clock gap: 2s after last packet, requesting 3s yields ~1s audio + ~2s trailing silence
        cap_gap = av.get_recent_loopback_wav(seconds=3.0, target_sr=16000, now=136.0)
        self.assertTrue(cap_gap["ok"])
        self.assertAlmostEqual(cap_gap["stale_sec"], 2.0, delta=0.05)
        pcm_gap, *_ = parse_and_scale_wav(cap_gap["wav_bytes"], volume=1.0)
        arr_gap = np.frombuffer(pcm_gap, dtype="<i2")
        self.assertAlmostEqual(float(arr_gap[2000:12000].mean()), 7000.0, delta=80.0)
        self.assertEqual(int(np.max(np.abs(arr_gap[-24000:]))), 0)

        # Stale rejection: 60s after last packet, requesting 3s MUST NOT return stale meeting audio
        cap_stale = av.get_recent_loopback_wav(seconds=3.0, target_sr=16000, now=194.0)
        self.assertFalse(cap_stale["ok"])
        self.assertGreaterEqual(cap_stale["stale_sec"], 60.0)

        # Sample rate budget clamp: absurd target_sr must be bounded to <= 48000 Hz
        cap_hi = av.get_recent_loopback_wav(seconds=1.0, target_sr=50_000_000, now=134.0)
        self.assertTrue(cap_hi["ok"])
        self.assertEqual(cap_hi["sample_rate"], 48000)
        self.assertLessEqual(cap_hi["bytes"], 48000 * 2 + 128)

        # 2. VadChunkCollector stops on trailing silence after speech onset
        vad = VadChunkCollector(sample_rate=16000, max_sec=10.0, vad_silence_sec=0.6, vad_threshold=0.05, min_speech_sec=0.4)
        quiet = bytes(int(16000 * 0.2) * 2)
        loud = np.full(int(16000 * 0.2), 6000, dtype="<i2").tobytes()
        self.assertFalse(vad.feed(quiet))
        self.assertFalse(vad.feed(loud))
        self.assertFalse(vad.feed(loud))  # 0.4s speech -> speech_detected
        self.assertTrue(vad.speech_detected)
        self.assertFalse(vad.feed(quiet))  # 0.2s silence
        self.assertFalse(vad.feed(quiet))  # 0.4s silence
        self.assertTrue(vad.feed(quiet))   # 0.6s silence -> stop!
        self.assertEqual(vad.stop_reason, "vad_silence")
        self.assertGreater(vad.total_samples, 0)
        vad_wav = vad.finalize_wav()
        self.assertGreater(len(vad_wav), 44)

        # 3. Strict HachiMic + OpenAI-compat ASR HTTP contract (headers + decoded payloads + multipart parsing)
        sample_wav = encode_pcm16_wav(loud, sample_rate=16000, channels=1)
        seen_routes: list[tuple[str, str]] = []
        seen_render: list[dict[str, Any]] = []
        seen_jobs: list[dict[str, Any]] = []
        seen_transcribe: list[dict[str, Any]] = []
        seen_multipart: list[tuple[str, bytes]] = []
        poll_count = [0]

        class _StudioHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt, *_args):
                return

            def _require_studio_header(self) -> bool:
                hdr = self.headers.get("X-Voice-Studio") or ""
                seen_routes.append((self.path, hdr))
                if hdr != "1":
                    self.send_response(403)
                    self.end_headers()
                    return False
                return True

            def do_GET(self):
                if not self._require_studio_header():
                    return
                if self.path == "/api/audio/aud-1":
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(sample_wav)))
                    self.end_headers()
                    self.wfile.write(sample_wav)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n)
                if self.path == "/api/render-bundled":
                    if not self._require_studio_header():
                        return
                    seen_render.append(json.loads(raw.decode("utf-8")))
                    self._json({"id": "job-1"})
                    return
                if self.path == "/api/job":
                    if not self._require_studio_header():
                        return
                    seen_jobs.append(json.loads(raw.decode("utf-8")))
                    poll_count[0] += 1
                    if poll_count[0] < 2:
                        self._json({"state": "running"})
                    else:
                        self._json({"state": "done", "result": {"id": "aud-1"}})
                    return
                if self.path == "/api/transcribe":
                    if not self._require_studio_header():
                        return
                    seen_transcribe.append(json.loads(raw.decode("utf-8")))
                    self._json({"text": "哈基麦听写成功"})
                    return
                if self.path == "/v1/audio/transcriptions":
                    seen_multipart.append((self.headers.get("Content-Type") or "", raw))
                    self._json({"text": "whisper ok"})
                    return
                self.send_response(404)
                self.end_headers()

            def _json(self, obj: dict[str, Any]):
                b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        port = _free_port()
        srv = HTTPServer(("127.0.0.1", port), _StudioHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["tts"].update({"backend": "hachimic", "hachimic_url": f"http://127.0.0.1:{port}", "fallback_sapi": False})
            cfg["asr"].update(
                {
                    "backend": "hachimic",
                    "hachimic_url": f"http://127.0.0.1:{port}",
                    "openai_base_url": f"http://127.0.0.1:{port}",
                    "openai_model": "whisper-1",
                    "language": "zh",
                }
            )
            tts = TtsDriver(Path("/tmp"), cfg, AudioOutputDriver())
            r_tts = tts.speak("你好哈基麦", voice="kimi", speed=1.15, play=False)
            self.assertTrue(r_tts["ok"])
            self.assertEqual(r_tts["backend"], "hachimic")
            self.assertEqual(poll_count[0], 2)
            self.assertEqual(seen_render[0]["text"], "你好哈基麦")
            self.assertEqual(seen_render[0]["voice"], "kimi")
            self.assertAlmostEqual(seen_render[0]["speed"], 1.15, delta=1e-3)
            self.assertEqual(seen_jobs, [{"id": "job-1"}, {"id": "job-1"}])

            asr = AsrDriver(Path("/tmp"), cfg)
            r_hm = asr.transcribe_wav(sample_wav, backend="hachimic")
            self.assertEqual(r_hm["text"], "哈基麦听写成功")
            self.assertEqual(len(seen_transcribe), 1)
            self.assertEqual(base64.b64decode(seen_transcribe[0]["wav"]), sample_wav)

            r_oai = asr.transcribe_wav(sample_wav, backend="openai_compat")
            self.assertEqual(r_oai["text"], "whisper ok")
            self.assertEqual(len(seen_multipart), 1)
            ctype, raw_mp = seen_multipart[0]
            msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(
                f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + raw_mp
            )
            parts = {p.get_param("name", header="content-disposition"): p for p in msg.iter_parts()}
            self.assertEqual(parts["file"].get_payload(decode=True), sample_wav)
            self.assertEqual(parts["model"].get_content().strip(), "whisper-1")
            self.assertEqual(parts["language"].get_content().strip(), "zh")
            self.assertEqual(
                [p for p, _ in seen_routes],
                ["/api/render-bundled", "/api/job", "/api/job", "/api/audio/aud-1", "/api/transcribe"],
            )
            self.assertTrue(all(h == "1" for _, h in seen_routes))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_wavein_partial_failure_cleanup_busy_and_zero_sample_rejection(self) -> None:
        from skyboard.drivers.media import WHDR_DONE

        class _FakeWinmm:
            def __init__(self, *, fail_add_at: int = -1, never_done: bool = False):
                self.fail_add_at = fail_add_at
                self.never_done = never_done
                self.add_calls = 0
                self.calls: list[str] = []
                self.queued_hdrs: list[Any] = []
                self.prepared_ptrs: set[int] = set()
                self.unprepared_while_queued = False

            def _hdr(self, ref):
                return ref._obj

            def waveInOpen(self, h_ref, _dev, _fmt, _cb, _inst, _flags):
                h_ref._obj.value = 0x1234
                self.calls.append("open")
                return 0

            def waveInPrepareHeader(self, _h, hdr_ref, _sz):
                hdr = self._hdr(hdr_ref)
                self.prepared_ptrs.add(ctypes.addressof(hdr))
                self.calls.append("prepare")
                return 0

            def waveInAddBuffer(self, _h, hdr_ref, _sz):
                idx = self.add_calls
                self.add_calls += 1
                self.calls.append(f"add:{idx}")
                if idx == self.fail_add_at:
                    return 7  # MMSYSERR_NOMEM
                hdr = self._hdr(hdr_ref)
                self.queued_hdrs.append(hdr)
                return 0

            def waveInStart(self, _h):
                self.calls.append("start")
                return 0

            def waveInReset(self, _h):
                self.calls.append("reset")
                for hdr in self.queued_hdrs:
                    hdr.dwFlags |= WHDR_DONE
                self.queued_hdrs.clear()
                return 0

            def waveInUnprepareHeader(self, _h, hdr_ref, _sz):
                hdr = self._hdr(hdr_ref)
                if hdr in self.queued_hdrs:
                    self.unprepared_while_queued = True
                    return 33  # WAVERR_STILLPLAYING
                self.prepared_ptrs.discard(ctypes.addressof(hdr))
                self.calls.append("unprepare")
                return 0

            def waveInClose(self, _h):
                self.calls.append("close")
                return 0

        # Case 1: waveInAddBuffer fails on buffer #2 BEFORE waveInStart -> MUST Reset before Unprepare & Close!
        fake1 = _FakeWinmm(fail_add_at=2)
        drv1 = AudioInputDriver(winmm_override=fake1)
        r1 = drv1.record_wav(max_sec=1.0)
        self.assertFalse(r1["ok"])
        self.assertIn("waveInAddBuffer[2]", r1["error"])
        self.assertFalse(fake1.unprepared_while_queued)
        self.assertIn("reset", fake1.calls)
        self.assertNotIn("start", fake1.calls)
        rst_i = fake1.calls.index("reset")
        unp_i = fake1.calls.index("unprepare")
        cls_i = fake1.calls.index("close")
        self.assertLess(rst_i, unp_i)
        self.assertLess(unp_i, cls_i)
        self.assertEqual(fake1.calls.count("unprepare"), 3)  # buffers 0, 1, 2 were prepared

        # Case 2: Concurrent call while recording returns busy immediately (does not queue behind stop)
        fake2 = _FakeWinmm(never_done=True)
        drv2 = AudioInputDriver(winmm_override=fake2)
        res_holder: dict[str, Any] = {}

        def _bg_rec():
            res_holder["first"] = drv2.record_wav(max_sec=5.0)

        th = threading.Thread(target=_bg_rec, daemon=True)
        th.start()
        t_wait = time.monotonic() + 1.0
        while "start" not in fake2.calls and time.monotonic() < t_wait:
            time.sleep(0.01)
        r_busy = drv2.record_wav(max_sec=1.0)
        self.assertFalse(r_busy["ok"])
        self.assertTrue(r_busy.get("busy"))
        st = drv2.stop()
        self.assertTrue(st["stopped"])
        th.join(timeout=2.0)
        # Cancelled with 0 samples must return ok=False (never empty WAV as success!)
        self.assertFalse(res_holder["first"]["ok"])
        self.assertEqual(res_holder["first"]["stop_reason"], "cancelled")
        self.assertIn("close", fake2.calls)


if __name__ == "__main__":
    unittest.main()
