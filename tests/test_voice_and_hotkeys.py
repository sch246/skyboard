# -*- coding: utf-8 -*-
"""Contract tests for configurable global hotkeys, audio attention blocks, voiceprint gate, EOT, and audio passthrough."""

from __future__ import annotations

import base64
import copy
import json
import math
import struct
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from skyboard.config import DEFAULT_CONFIG, dumps_toml, load_config, save_config, validate_config
from skyboard.drivers.hotkey_engine import (
    VK_LCONTROL,
    VK_LSHIFT,
    VK_RCONTROL,
    VK_RSHIFT,
    VK_SPACE,
    HotkeyStateMachine,
    hotkey_display_name,
    parse_hotkey_spec,
)
from skyboard.drivers.voice_engine import (
    AdaptiveVadTracker,
    AudioEndOfTurnBlock,
    AudioPassthroughRouter,
    AudioVoiceprintGateBlock,
    AudioWakeWordBlock,
    VoiceDaemon,
    VoiceLatencyRecorder,
    VoiceTurnCoordinator,
    VoiceUtterance,
    VoiceprintStore,
    make_audio_attention_preset,
    phrase_to_kws_line,
)
from skyboard.providers import GeminiProvider, OpenAICompatProvider, _HttpPool


def _tone_pcm16(duration_sec: float = 0.10, amp: float = 0.25, sr: int = 16000, freq: float = 440.0) -> bytes:
    n = int(sr * duration_sec)
    vals = [int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * freq * i / sr))) * 32767) for i in range(n)]
    return struct.pack(f"<{n}h", *vals)


def _silence_pcm16(duration_sec: float = 0.10, sr: int = 16000) -> bytes:
    return b"\x00\x00" * int(sr * duration_sec)


class _MockKws:
    def __init__(self):
        self.configured_phrases: list[str] = []
        self.next_hit: str = ""
        self.resets: int = 0

    def configure(self, phrases: list[str], **_kwargs):
        self.configured_phrases = list(phrases)

    def feed(self, _pcm16: bytes) -> str:
        hit = self.next_hit
        self.next_hit = ""
        return hit

    def reset(self) -> None:
        self.resets += 1


class _MockSpeaker:
    def __init__(self, embedding: list[float]):
        self.embedding = np.asarray(embedding, dtype=np.float32)

    def extract(self, _pcm16: bytes) -> np.ndarray:
        return self.embedding.copy()


class TestHotkeyEngine(unittest.TestCase):
    def test_side_precedence_and_swallowing(self):
        hk = HotkeyStateMachine(summon="ctrl+space", voice="rctrl+space", panic="double_rshift", voice_hold_threshold_ms=300)
        self.assertEqual(hotkey_display_name("ctrl+space"), "Ctrl + Space")
        self.assertEqual(hotkey_display_name("rctrl+space"), "右 Ctrl + Space")

        # Left Ctrl + Space -> summon, swallows Space down AND up
        evs, sw = hk.process_key(VK_LCONTROL, True, now=1.0)
        self.assertEqual(evs, [])
        self.assertFalse(sw)
        evs, sw = hk.process_key(VK_SPACE, True, now=1.05)
        self.assertEqual([e[0] for e in evs], ["summon"])
        self.assertTrue(sw)
        evs, sw = hk.process_key(VK_SPACE, False, now=1.10)
        self.assertEqual(evs, [])
        self.assertTrue(sw)
        hk.process_key(VK_LCONTROL, False, now=1.12)

        # Left Ctrl + Shift + Space must NOT misfire summon
        hk.process_key(VK_LCONTROL, True, now=2.0)
        hk.process_key(VK_LSHIFT, True, now=2.02)
        evs, sw = hk.process_key(VK_SPACE, True, now=2.05)
        self.assertEqual(evs, [])
        self.assertFalse(sw)
        hk.process_key(VK_SPACE, False, now=2.08)
        hk.process_key(VK_LSHIFT, False, now=2.10)
        hk.process_key(VK_LCONTROL, False, now=2.12)

    def test_rctrl_space_hybrid_hold_and_tap(self):
        hk = HotkeyStateMachine(summon="ctrl+space", voice="rctrl+space", voice_hold_threshold_ms=300, voice_mode="hybrid")

        # 1. Quick tap (<300ms) -> voice_down + voice_tap_up (toggle mode)
        hk.process_key(VK_RCONTROL, True, now=10.0)
        evs, sw = hk.process_key(VK_SPACE, True, now=10.05)
        self.assertEqual([e[0] for e in evs], ["voice_down"])
        self.assertTrue(sw)
        evs, sw = hk.process_key(VK_SPACE, False, now=10.18)
        self.assertEqual([e[0] for e in evs], ["voice_tap_up"])
        self.assertTrue(sw)
        hk.process_key(VK_RCONTROL, False, now=10.22)

        # 2. Hold (>300ms), releasing RCTRL before Space -> still emits hold_engaged + voice_hold_up and swallows Space up
        hk.process_key(VK_RCONTROL, True, now=20.0)
        evs, sw = hk.process_key(VK_SPACE, True, now=20.05)
        self.assertEqual([e[0] for e in evs], ["voice_down"])
        self.assertTrue(sw)
        hk.process_key(VK_RCONTROL, False, now=20.20)
        polled = hk.poll_hold_timer(now=20.40)
        self.assertEqual([e[0] for e in polled], ["voice_hold_engaged"])
        evs, sw = hk.process_key(VK_SPACE, False, now=20.55)
        self.assertEqual([e[0] for e in evs], ["voice_hold_up"])
        self.assertTrue(sw)

    def test_double_rshift_ignores_capital_typing(self):
        hk = HotkeyStateMachine(summon="ctrl+space", voice="rctrl+space", panic="double_rshift", double_tap_ms=420)
        # Shift + 'A' (0x41) -> dirty, should NOT trigger double_rshift
        hk.process_key(VK_RSHIFT, True, now=1.00)
        hk.process_key(0x41, True, now=1.04)
        hk.process_key(0x41, False, now=1.08)
        hk.process_key(VK_RSHIFT, False, now=1.10)
        hk.process_key(VK_RSHIFT, True, now=1.20)
        evs, _ = hk.process_key(VK_RSHIFT, False, now=1.25)
        self.assertEqual(evs, [])

        # Clean double-tap Right Shift -> panic
        hk.process_key(VK_RSHIFT, True, now=3.00)
        hk.process_key(VK_RSHIFT, False, now=3.06)
        hk.process_key(VK_RSHIFT, True, now=3.18)
        evs, _ = hk.process_key(VK_RSHIFT, False, now=3.24)
        self.assertEqual([e[0] for e in evs], ["panic"])


class TestVoiceAttentionAndVoiceprint(unittest.TestCase):
    def test_phrase_to_kws_tokens(self):
        line = phrase_to_kws_line("哈基米", boost_score=1.5, threshold=0.25)
        self.assertIn("@哈基米", line)
        self.assertIn("h", line)
        self.assertIn(":1.50", line)
        self.assertIn("#0.25", line)
        raw_tok = phrase_to_kws_line("h ā j ī m ǐ @哈基米")
        self.assertEqual(raw_tok, "h ā j ī m ǐ @哈基米")

    def test_config_roundtrip_with_audio_attention_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "skyboard.toml"
            self.assertEqual(validate_config(DEFAULT_CONFIG), [])
            save_config(p, DEFAULT_CONFIG)
            loaded = load_config(p)
            blocks = loaded["voice"]["attention_blocks"]
            self.assertTrue(any(b.get("kind") == "audio_wake_word" and b.get("phrases") == ["哈基米"] for b in blocks))
            self.assertEqual(loaded["hotkey"]["summon"], "ctrl+space")
            self.assertEqual(loaded["hotkey"]["voice"], "rctrl+space")
            # Also verify zero-dep fallback TOML serializer handles array-of-tables cleanly
            parsed = tomllib.loads(dumps_toml(DEFAULT_CONFIG))
            self.assertEqual(len(parsed["voice"]["attention_blocks"]), len(DEFAULT_CONFIG["voice"]["attention_blocks"]))

    def test_manual_only_closes_continuous_stream(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = json.loads(json.dumps(DEFAULT_CONFIG))
            cfg["voice"]["attention_blocks"] = [b.to_spec() for b in make_audio_attention_preset("manual_only")]
            daemon = VoiceDaemon(Path(td), cfg, kws_backend=_MockKws())
            self.assertFalse(daemon._needs_continuous_stream_locked())
            self.assertFalse(daemon.status()["wake_enabled"])

    def test_ipad_style_voiceprint_gate_accepts_owner_and_rejects_stranger(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = json.loads(json.dumps(DEFAULT_CONFIG))
            kws = _MockKws()
            owner_vec = [1.0, 0.2, 0.0, 0.1, 0.3, 0.0, 0.2, 0.1, 0.4, 0.0]
            stranger_vec = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            speaker = _MockSpeaker(owner_vec)

            captured: list[VoiceUtterance] = []
            rejected: list[tuple[str, str]] = []
            done_evt = threading.Event()

            def _on_utt(u: VoiceUtterance):
                captured.append(u)
                done_evt.set()

            daemon = VoiceDaemon(
                root,
                cfg,
                on_utterance=_on_utt,
                on_wake_rejected=lambda kw, r: rejected.append((kw, r)),
                kws_backend=kws,
                speaker_backend=speaker,
            )
            self.assertEqual(kws.configured_phrases, ["哈基米"])

            # Enroll 3 samples of owner voice (just like iPad)
            pcm_sample = _tone_pcm16(0.60, amp=0.20)
            for i in range(3):
                r = daemon.enroll_voiceprint_from_pcm(pcm_sample, label=f"s{i+1}")
                self.assertTrue(r["ok"])
            self.assertTrue(daemon.status()["voiceprint"]["ready"])
            self.assertTrue(daemon.status()["voiceprint_gate_enabled"])

            # Prime pre-roll with speech
            for i in range(8):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.20), now=1.0 + i * 0.1)

            # 1. Stranger says wake word -> REJECTED by voiceprint gate!
            speaker.embedding = np.asarray(stranger_vec, dtype=np.float32)
            kws.next_hit = "哈基米"
            res = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.20), now=2.0)
            self.assertEqual(res["state"], "wake_rejected")
            self.assertFalse(daemon.is_capturing())
            self.assertEqual(len(rejected), 1)
            self.assertIn("voiceprint_mismatch", rejected[0][1])

            # 2. Owner says wake word -> ACCEPTED, then speaks + 0.8s silence -> auto-commits!
            speaker.embedding = np.asarray(owner_vec, dtype=np.float32)
            kws.next_hit = "哈基米"
            res = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.20), now=5.0)
            self.assertEqual(res["state"], "wake_triggered")
            self.assertTrue(daemon.is_capturing())

            # Speak for 0.5s, then 1.0s silence -> EOT debounce commits
            t = 5.1
            for _ in range(5):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.22), now=t)
                t += 0.1
            for _ in range(10):
                r = daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t)
                t += 0.1
                if r["state"] == "committed":
                    break
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].source, "wake_word")
            self.assertEqual(captured[0].wake_keyword, "哈基米")
            self.assertGreater(captured[0].voiceprint_score or 0.0, 0.9)

    def test_hold_mode_never_cuts_off_on_silence(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = json.loads(json.dumps(DEFAULT_CONFIG))
            captured: list[VoiceUtterance] = []
            done_evt = threading.Event()
            daemon = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=lambda u: (captured.append(u), done_evt.set()),
            )
            daemon.start_capture(source="hotkey", mode="hold")
            t = 10.0
            for _ in range(4):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.20), now=t)
                t += 0.1
            # 2.0s of silence while STILL holding key -> must stay capturing!
            for _ in range(20):
                r = daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t)
                self.assertEqual(r["state"], "capturing_hold")
                t += 0.1
            self.assertTrue(daemon.is_capturing())
            # Release key -> commits immediately
            daemon.stop_capture(reason="hold_release")
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertEqual(captured[0].stop_reason, "hold_release")

    def test_native_audio_passthrough_routing_and_provider_payload(self):
        # Auto mode attaches WAV for tone/music cues or empty ASR, skips for plain text
        att, _ = AudioPassthroughRouter.should_attach_audio(
            mode="auto", provider_supports_audio=True, asr_text="帮我打开记事本", asr_ok=True, duration_sec=1.2
        )
        self.assertFalse(att)
        att, reason = AudioPassthroughRouter.should_attach_audio(
            mode="auto", provider_supports_audio=True, asr_text="听听我这段唱得怎么样", asr_ok=True, duration_sec=2.1
        )
        self.assertTrue(att)
        self.assertIn("audio_intent", reason)
        att, _ = AudioPassthroughRouter.should_attach_audio(
            mode="always", provider_supports_audio=False, asr_text="hello", asr_ok=True, duration_sec=1.0
        )
        self.assertFalse(att)

        # Verify GeminiProvider & OpenAICompatProvider encode inline audio parts cleanly
        with tempfile.TemporaryDirectory() as td:
            gp = GeminiProvider("gemini", {"kind": "gemini", "model": "gemini-3-flash", "base_url": "https://x", "api_key": "k"}, Path(td))
            self.assertTrue(gp.supports_audio)
            seen: dict[str, Any] = {}
            gp.http.post_json = lambda url, body, hdrs: (
                seen.update({"body": body}),
                (200, json.dumps({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})),
            )[1]
            gp.generate("sys", [{"role": "user", "text": "听听语气", "audios": [{"b64": "UklGRg==", "mime_type": "audio/wav"}]}], [])
            parts = seen["body"]["contents"][0]["parts"]
            self.assertTrue(any(p.get("inline_data", {}).get("mime_type") == "audio/wav" for p in parts))

            op = OpenAICompatProvider(
                "oai",
                {"kind": "openai_compat", "model": "gpt-4o-audio", "base_url": "http://127.0.0.1:9999/v1", "supports_audio": True},
                Path(td),
            )
            seen_oai: dict[str, Any] = {}
            op.http.post_json = lambda url, body, hdrs: (
                seen_oai.update({"body": body}),
                (200, json.dumps({"choices": [{"message": {"content": "ok"}}]})),
            )[1]
            op.generate("sys", [{"role": "user", "text": "听听", "audios": [{"b64": "UklGRg==", "format": "wav"}]}], [])
            oai_parts = seen_oai["body"]["messages"][1]["content"]
            self.assertTrue(any(p.get("type") == "input_audio" and p["input_audio"]["data"] == "UklGRg==" for p in oai_parts))

    def test_dynamic_overlay_keywords_interrupt_stop_and_ttl_revert(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            kws = _MockKws()
            interrupts: list[tuple[str, str]] = []
            captured: list[Any] = []
            done_evt = threading.Event()
            daemon = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=lambda u: (captured.append(u), done_evt.set()),
                on_interrupt=lambda kw, blk: interrupts.append((kw, blk)),
                kws_backend=kws,
            )
            # Base has 哈基米; overlay adds interrupt=['停', '等等'] and stop=['好了'] with TTL
            st = daemon.manage_blocks(
                layer="overlay",
                add=[
                    {"kind": "audio_wake_word", "name": "barge_in", "action": "interrupt", "phrases": ["停", "等等"], "ttl_s": 20.0},
                    {"kind": "audio_wake_word", "name": "done_word", "action": "stop", "phrases": ["好了"], "ttl_s": 20.0},
                ],
                now=100.0,
            )
            self.assertIn("哈基米", st["wake_phrases"])
            self.assertIn("停", st["interrupt_phrases"])
            self.assertIn("好了", st["stop_phrases"])
            # Base defaults remain untouched!
            self.assertEqual(len(daemon.export_block_specs()), len(DEFAULT_CONFIG["voice"]["attention_blocks"]))

            # 1) Interrupt fires even while idle
            kws.next_hit = "停"
            r = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.2), now=101.0)
            self.assertEqual(r["state"], "interrupted")
            self.assertEqual(interrupts, [("停", "barge_in")])

            # 2) Early stop phrase commits capture without waiting for silence debounce
            daemon.start_capture(source="hotkey", mode="toggle")
            for i in range(4):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.2), now=102.0 + i * 0.1)
            kws.next_hit = "好了"
            r2 = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.2), now=102.5)
            self.assertEqual(r2["state"], "committed")
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertEqual(captured[0].stop_reason, "stop_phrase:好了")

            # 3) After TTL expires (t=125 > 100+20), overlays vanish and KWS reverts to Base
            daemon.process_pcm_chunk(_silence_pcm16(0.10), now=125.0)
            st_after = daemon.status(now=125.0)
            self.assertEqual(st_after["interrupt_phrases"], [])
            self.assertEqual(st_after["stop_phrases"], [])
            self.assertEqual(st_after["wake_phrases"], ["哈基米"])

    def test_dynamic_eot_overlay_and_suppress_and_tts_echo_guard(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            kws = _MockKws()
            interrupts: list[tuple[str, str]] = []
            daemon = VoiceDaemon(
                Path(td),
                cfg,
                on_interrupt=lambda kw, blk: interrupts.append((kw, blk)),
                kws_backend=kws,
            )
            # Dynamic overlay widens silence debounce to 2.0s for a single utterance (once=True)
            st = daemon.manage_blocks(
                layer="overlay",
                add=[
                    {"kind": "audio_end_of_turn", "name": "slow_dictation", "silence_debounce_sec": 2.0, "adaptive": False, "once": True},
                    {"kind": "audio_suppress", "name": "meeting_mute", "allow_interrupt": True, "reason": "meeting", "ttl_s": 10.0},
                    {"kind": "audio_wake_word", "name": "barge", "action": "interrupt", "phrases": ["别点"], "ttl_s": 10.0},
                ],
                now=50.0,
            )
            self.assertAlmostEqual(st["silence_debounce_sec"], 2.0, places=2)
            self.assertTrue(st["suppressed"])

            # Passive wake is suppressed while audio_suppress is active
            kws.next_hit = "哈基米"
            r = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.2), now=51.0)
            self.assertEqual(r["state"], "suppressed")
            self.assertFalse(daemon.is_capturing())

            # Interrupt word still punches through when allow_interrupt=True
            kws.next_hit = "别点"
            r2 = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.2), now=52.0)
            self.assertEqual(r2["state"], "interrupted")
            self.assertEqual(len(interrupts), 1)

            # Manual capture still works during suppress and respects widened 2.0s debounce
            daemon.start_capture(source="hotkey", mode="toggle")
            t = 53.0
            for _ in range(4):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.2), now=t)
                t += 0.1
            # 1.2s silence (< 2.0s overlay debounce) -> still listening!
            for _ in range(12):
                r3 = daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t)
                self.assertEqual(r3["state"], "capturing_vad")
                t += 0.1
            # Another 0.9s silence -> reaches 2.0s -> commits and consumes once=True overlay
            committed = False
            for _ in range(10):
                r4 = daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t)
                t += 0.1
                if r4["state"] == "committed":
                    committed = True
                    break
            self.assertTrue(committed)
            # Reverted back to Base 0.8s debounce!
            self.assertAlmostEqual(daemon.status(now=t)["silence_debounce_sec"], 0.8, places=2)

            # TTS echo guard suppresses passive wake while speaking
            daemon.manage_blocks(clear_overlays=True, now=t)
            daemon.set_tts_speaking(True)
            kws.next_hit = "哈基米"
            r_tts = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.2), now=t + 0.1)
            self.assertEqual(r_tts["state"], "suppressed")
            daemon.set_tts_speaking(False, cooldown_sec=0.0)

    def test_speak_mode_and_summon_when_open_config_defaults(self):
        self.assertEqual(DEFAULT_CONFIG["hotkey"]["summon_when_open"], "close")
        self.assertEqual(DEFAULT_CONFIG["voice"]["speak_mode"], "auto")
        self.assertEqual(DEFAULT_CONFIG["voice"]["input_device"], "")
        self.assertEqual(DEFAULT_CONFIG["asr"]["loopback_device"], "")
        self.assertEqual(validate_config(DEFAULT_CONFIG), [])
        bad = copy.deepcopy(DEFAULT_CONFIG)
        bad["tts"]["default_volume"] = 3.5
        self.assertTrue(any("default_volume" in e for e in validate_config(bad)))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy.toml"
            p.write_text("[voice]\nspeak_reply = true\n", encoding="utf-8")
            loaded = load_config(p)
            self.assertEqual(loaded["voice"]["speak_mode"], "always")

    def test_audio_io_routing_probe_and_voice_input_precedence(self):
        from skyboard.direct_control import DIRECT_DESKTOP_TOOLS, LOCK_FREE_MEDIA_TOOLS
        from skyboard.drivers.media import AudioInputDriver, generate_test_tone_wav, parse_and_scale_wav

        self.assertIn("audio_config", DIRECT_DESKTOP_TOOLS)
        self.assertIn("audio_config", LOCK_FREE_MEDIA_TOOLS)

        # Test tone generator produces valid PCM WAV
        tone = generate_test_tone_wav(duration_sec=0.4)
        pcm, nch, sw, sr, dur = parse_and_scale_wav(tone, volume=0.8)
        self.assertEqual(nch, 1)
        self.assertEqual(sw, 2)
        self.assertEqual(sr, 24000)
        self.assertGreater(dur, 0.35)
        self.assertGreater(len(pcm), 1000)

        # Probe devices ranks active mic above silent mic
        def _fake_rec(device="default", **_kw):
            if "Blue" in device:
                return {"ok": True, "device": "麦克风 (Blue Snowball)", "duration_sec": 0.6, "peak_rms": 0.14}
            return {"ok": True, "device": device, "duration_sec": 0.6, "peak_rms": 0.001}

        ain = AudioInputDriver(record_hook=_fake_rec)
        pr = ain.probe_devices(devices=["Voicemeeter Out B1", "Blue Snowball"], duration_sec=0.6)
        self.assertTrue(pr["ok"])
        self.assertEqual(pr["best_device"], "麦克风 (Blue Snowball)")
        self.assertEqual(pr["results"][0]["device"], "麦克风 (Blue Snowball)")

        # VoiceDaemon prefers voice.input_device over asr.default_input_device
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["asr"]["default_input_device"] = "Blue Snowball"
            daemon = VoiceDaemon(Path(td), cfg, kws_backend=_MockKws())
            self.assertEqual(daemon.status()["input_device"], "Blue Snowball")
            cfg2 = copy.deepcopy(cfg)
            cfg2["voice"]["input_device"] = "NVIDIA Broadcast"
            daemon.apply_config(cfg2)
            self.assertEqual(daemon.status()["input_device"], "NVIDIA Broadcast")
            cfg3 = copy.deepcopy(cfg2)
            cfg3["voice"]["input_device"] = "default"
            daemon.apply_config(cfg3)
            self.assertEqual(daemon.status()["input_device"], "default")

        # AsrDriver.transcribe_wav_bytes exists and never throws on unreachable backend
        from skyboard.drivers.media import AsrDriver
        bad_cfg = copy.deepcopy(DEFAULT_CONFIG)
        bad_cfg["asr"]["hachimic_url"] = "http://127.0.0.1:1"
        bad_cfg["asr"]["timeout_sec"] = 0.5
        asr = AsrDriver(Path("/tmp"), bad_cfg)
        res_err = asr.transcribe_wav_bytes(tone)
        self.assertFalse(res_err["ok"])
        self.assertTrue(bool(res_err.get("error")))

    def test_dynamic_adaptive_vad_tracks_quiet_and_noisy_mics(self):
        vad = AdaptiveVadTracker()
        # 1. Quiet mic (like Blue Snowball): ambient floor ~0.0016, soft speech ~0.0085 (< static 0.012!)
        for _ in range(20):
            sp, thr, fl = vad.update_and_classify(0.0016, dynamic=True, fallback_threshold=0.012, snr_ratio=2.4)
            self.assertFalse(sp)
        self.assertLess(vad.noise_floor, 0.0025)
        self.assertLess(thr, 0.0065)
        sp_soft, _thr2, _fl2 = vad.update_and_classify(0.0085, dynamic=True, fallback_threshold=0.012, snr_ratio=2.4)
        self.assertTrue(sp_soft)
        # Drop back to ambient -> exits speech cleanly
        sp_end, _, _ = vad.update_and_classify(0.0018, dynamic=True, fallback_threshold=0.012, snr_ratio=2.4)
        self.assertFalse(sp_end)

        # 2. Switch to noisy mic -> reset adapts upward (~0.010 floor -> threshold ~0.024)
        vad.reset()
        for _ in range(25):
            sp_n, thr_n, _ = vad.update_and_classify(0.010, dynamic=True, fallback_threshold=0.012, snr_ratio=2.4)
        self.assertGreater(vad.noise_floor, 0.008)
        self.assertGreater(thr_n, 0.018)
        # Ambient 0.011 must NOT trigger speech on the noisy mic, while 0.035 DOES
        sp_amb, _, _ = vad.update_and_classify(0.011, dynamic=True, fallback_threshold=0.012, snr_ratio=2.4)
        self.assertFalse(sp_amb)
        sp_loud, _, _ = vad.update_and_classify(0.035, dynamic=True, fallback_threshold=0.012, snr_ratio=2.4)
        self.assertTrue(sp_loud)

    def test_wake_only_silence_commits_promptly_and_no_deadzone_hang(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            kws = _MockKws()
            captured: list[VoiceUtterance] = []
            done_evt = threading.Event()
            daemon = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=lambda u: (captured.append(u), done_evt.set()),
                kws_backend=kws,
            )
            # Calibrate quiet noise floor
            t = 10.0
            for _ in range(10):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.002), now=t)
                t += 0.1
            # Trigger wake word "哈基米"
            kws.next_hit = "哈基米"
            r = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.15), now=t)
            self.assertEqual(r["state"], "wake_triggered")
            t += 0.1
            # One tiny 0.1s breath blip (< min_speech_sec 0.25s), then 2.2s silence -> must commit wake_only ~2.0s!
            daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.05), now=t)
            t += 0.1
            committed = False
            for _ in range(25):
                rr = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.0015), now=t)
                t += 0.1
                if rr["state"] == "committed":
                    committed = True
                    break
            self.assertTrue(committed)
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertEqual(captured[0].stop_reason, "wake_only")
            self.assertEqual(captured[0].wake_keyword, "哈基米")

            # Also verify non-wake toggle mode with a 0.1s blip does NOT deadlock (exits no_speech_timeout)
            daemon.start_capture(source="hotkey", mode="toggle")
            daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.08), now=t)
            t += 0.1
            timed_out = False
            for _ in range(50):
                rr = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.0015), now=t)
                t += 0.1
                if rr["state"] == "no_speech_timeout":
                    timed_out = True
                    break
            self.assertTrue(timed_out)

    def test_post_commit_continuation_barge_in_and_tts_echo_guard(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            # Even in manual_only mode (no wake word), continuation window must keep stream alive briefly then close!
            cfg["voice"]["attention_blocks"] = [b.to_spec() for b in make_audio_attention_preset("manual_only")]
            cfg["voice"]["continuation_window_sec"] = 4.0
            captured: list[VoiceUtterance] = []
            cont_gaps: list[float] = []
            ev1 = threading.Event()
            ev2 = threading.Event()

            def _on_u(u: VoiceUtterance):
                captured.append(u)
                if len(captured) == 1:
                    ev1.set()
                elif len(captured) == 2:
                    ev2.set()

            daemon = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=_on_u,
                on_continuation_started=lambda g: cont_gaps.append(g),
                kws_backend=_MockKws(),
            )
            self.assertFalse(daemon._needs_continuous_stream_locked(now=1.0))

            # Utterance 1 via toggle -> speech + silence_debounce commit
            daemon.start_capture(source="hotkey", mode="toggle")
            t = 20.0
            for _ in range(5):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.18), now=t)
                t += 0.1
            committed1 = False
            for _ in range(15):
                r = daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t)
                t += 0.1
                if r["state"] == "committed":
                    committed1 = True
                    break
            self.assertTrue(committed1)
            self.assertTrue(ev1.wait(timeout=2.0))
            # Continuation window is now armed -> keeps stream open!
            self.assertTrue(daemon.status(now=t)["continuation_watching"])
            self.assertTrue(daemon._needs_continuous_stream_locked(now=t))

            # Single 100ms click must NOT false-trigger continuation
            r_click = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.18), now=t)
            self.assertEqual(r_click["state"], "idle")
            t += 0.1
            daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t)
            t += 0.1

            # TTS echo guard must suppress continuation completely
            daemon.set_tts_speaking(True)
            for _ in range(3):
                r_tts = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.20), now=t)
                self.assertEqual(r_tts["state"], "idle")
                t += 0.1
            self.assertFalse(daemon.is_capturing())
            daemon.set_tts_speaking(False, cooldown_sec=0.0)

            # User resumes speaking (3 consecutive strong chunks = 300ms) -> triggers continuation + barge_in!
            daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.18), now=t)
            t += 0.1
            daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.18), now=t)
            t += 0.1
            r_cont = daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.18), now=t)
            self.assertEqual(r_cont["state"], "continuation_triggered")
            self.assertEqual(len(cont_gaps), 1)
            self.assertTrue(daemon.is_capturing())
            self.assertGreaterEqual(daemon.status(now=t)["eot_stats"]["barge_ins"], 1)
            t += 0.1

            # Finish Utterance 2 -> silence commits second utterance
            for _ in range(4):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.18), now=t)
                t += 0.1
            for _ in range(20):
                r2 = daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t)
                t += 0.1
                if r2["state"] == "committed":
                    break
            self.assertTrue(ev2.wait(timeout=2.0))
            self.assertEqual(captured[1].source, "continuation")

            # After continuation window expires (+5s), manual_only closes continuous stream (0% idle CPU)
            daemon.process_pcm_chunk(_silence_pcm16(0.10), now=t + 5.0)
            self.assertFalse(daemon.status(now=t + 5.0)["continuation_watching"])
            self.assertFalse(daemon._needs_continuous_stream_locked(now=t + 5.0))

            # Explicit hold_release must NOT arm continuation window
            daemon.start_capture(source="hotkey", mode="hold")
            for _ in range(4):
                daemon.process_pcm_chunk(_tone_pcm16(0.10, amp=0.18), now=t + 6.0)
            daemon.stop_capture(reason="hold_release")
            self.assertFalse(daemon.status(now=t + 6.2)["continuation_watching"])

    def test_voice_turn_coordinator_stitching_races_and_async_inbox(self):
        c = VoiceTurnCoordinator()

        # Timeline A: Utterance 1 already submitted to LLM -> user keeps talking -> interrupts & stitches!
        d1 = c.on_voice_result(
            text="帮我看看",
            audios=[],
            stop_reason="silence_debounce",
            source="hotkey",
            voice_trace={"id": 1},
            daemon_capturing=False,
        )
        self.assertEqual(d1["action"], "submit_now")
        c.mark_turn_started(1, voice_origin=True, text=d1["text"], audios=[], stop_reason="silence_debounce")

        info = c.on_continuation_started()
        self.assertTrue(info["interrupted_voice_turn"])
        self.assertFalse(c.turn_in_flight)

        d2 = c.on_voice_result(
            text="这个报错怎么修",
            audios=[],
            stop_reason="silence_debounce",
            source="continuation",
            voice_trace={"id": 2},
            daemon_capturing=False,
        )
        self.assertEqual(d2["action"], "submit_now")
        self.assertTrue(d2["stitched"])
        self.assertEqual(d2["text"], "帮我看看，这个报错怎么修")

        # Timeline B: Utterance 1 ASR finishes AFTER continuation already started (out-of-order / race)
        c.reset_all()
        c.on_continuation_started()
        r_early = c.on_voice_result(
            text="打开设置",
            audios=[],
            stop_reason="silence_debounce",
            source="hotkey",
            voice_trace={"id": 3},
            daemon_capturing=True,
        )
        self.assertEqual(r_early["action"], "stitched_pending")
        r_cont = c.on_voice_result(
            text="把音量调低一点",
            audios=[],
            stop_reason="silence_debounce",
            source="continuation",
            voice_trace={"id": 4},
            daemon_capturing=False,
        )
        self.assertEqual(r_cont["action"], "submit_now")
        self.assertEqual(r_cont["text"], "打开设置，把音量调低一点")

        # Timeline C: Non-voice turn is busy -> 2 voice utterances arrive -> accumulated asynchronously & merged on done!
        c.reset_all()
        c.mark_turn_started(10, voice_origin=False)
        q1 = c.on_voice_result(
            text="顺便看一下邮箱",
            audios=[],
            stop_reason="silence_debounce",
            source="hotkey",
            voice_trace={"id": 5},
            daemon_capturing=False,
        )
        self.assertEqual(q1["action"], "queued_async")
        self.assertEqual(q1["inbox_count"], 1)
        q2 = c.on_voice_result(
            text="有新消息提醒我",
            audios=[],
            stop_reason="silence_debounce",
            source="hotkey",
            voice_trace={"id": 6},
            daemon_capturing=False,
        )
        self.assertEqual(q2["action"], "queued_async")
        self.assertEqual(q2["inbox_count"], 2)
        # Stale gen finishes -> ignored
        self.assertIsNone(c.on_turn_finished(9, daemon_capturing=False))
        # Current gen finishes -> flushes merged inbox!
        flushed = c.on_turn_finished(10, daemon_capturing=False)
        self.assertIsNotNone(flushed)
        self.assertEqual(flushed["count"], 2)
        self.assertEqual(flushed["text"], "顺便看一下邮箱，有新消息提醒我")

        # Timeline D: Interrupted partial utterance recovered if continuation capture turns out empty
        c.reset_all()
        c.mark_turn_started(20, voice_origin=True, text="刚才那句话", stop_reason="silence_debounce")
        c.on_continuation_started()
        rec = c.on_continuation_capture_aborted()
        self.assertIsNotNone(rec)
        self.assertEqual(rec["action"], "submit_now")
        self.assertEqual(rec["text"], "刚才那句话")

    def test_voice_latency_recorder_and_stale_keepalive_retry(self):
        with tempfile.TemporaryDirectory() as td:
            rec = VoiceLatencyRecorder(Path(td) / "voice_latency.jsonl")
            utt = VoiceUtterance(
                source="hotkey",
                wav_bytes=b"",
                duration_sec=1.6,
                speech_sec=0.8,
                rms=0.015,
                stop_reason="silence_debounce",
                speech_end_mono=100.0,
                commit_mono=100.8,
                audio_stats={
                    "device": "Blue Snowball",
                    "dynamic_vad": True,
                    "noise_floor_rms": 0.0016,
                    "effective_vad_threshold": 0.0042,
                    "rms_max": 0.025,
                },
            )
            tr = rec.begin_utterance(utt, asr_ms=260, asr_ok=True, asr_text="测试一下")
            rec.bind_active_turn(1, tr)
            rec.record_tts_call({
                "text_len": 8,
                "backend": "hachimic",
                "synth_ms": 850,
                "audio_dur_sec": 1.4,
                "play_start_mono": 103.2,
                "played": True,
            })
            row = rec.finish_turn(
                tr,
                provider="deepseek",
                model="deepseek-flash",
                screen_prep_ms=45,
                llm_total_ms=1100,
                rounds=1,
                tools_used=["speak"],
                ok=True,
            )
            self.assertIsNotNone(row)
            self.assertEqual(row["eot_wait_ms"], 800)
            self.assertEqual(row["asr_ms"], 260)
            self.assertEqual(row["first_audio_ms"], 3200)
            sm = rec.summarize(limit=10)
            self.assertEqual(sm["count"], 1)
            self.assertEqual(sm["metrics"]["asr_ms"]["avg"], 260)
            self.assertAlmostEqual(sm["avg_noise_floor_rms"], 0.0016, places=4)

        # Verify _HttpPool retries once cleanly on stale keep-alive socket drop
        pool = _HttpPool(timeout_sec=5.0)
        calls = {"n": 0, "cleared": 0}

        class _Resp:
            status = 200
            data = b'{"ok":true}'

        class _FakePool:
            def clear(self):
                calls["cleared"] += 1

            def request(self, *_a, **_kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise ConnectionResetError("Connection aborted: write operation timed out")
                return _Resp()

        pool._pool = _FakePool()
        status, text = pool.post_json("http://127.0.0.1:9999/test", {"a": 1}, {})
        self.assertEqual(status, 200)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(calls["cleared"], 1)

    def test_segment_ledger_out_of_order_asr_epoch_backpressure_and_overlap_dedup(self):
        c = VoiceTurnCoordinator(max_inbox_segments=3, max_inbox_audio_bytes=100)

        # 1. TRUE out-of-order ASR: seg 1 starts & goes ASR_PENDING, seg 2 (continuation) starts,
        #    seg 2 ASR finishes FIRST -> MUST wait! Then seg 1 finishes -> stitched in strict [1, 2] order!
        ep = c.current_epoch()
        c.register_capture_started(1, source="hotkey")
        ep1 = c.mark_segment_asr_pending(1, source="hotkey")
        c.on_continuation_started(segment_id=2)
        ep2 = c.mark_segment_asr_pending(2, source="continuation")
        self.assertEqual(ep, ep1)
        self.assertEqual(ep, ep2)

        r2_first = c.on_voice_result(
            text="调低一点",
            audios=[],
            stop_reason="silence_debounce",
            source="continuation",
            voice_trace={"seg": 2},
            daemon_capturing=False,
            segment_id=2,
            epoch=ep2,
        )
        self.assertEqual(r2_first["action"], "stitched_pending")

        r1_late = c.on_voice_result(
            text="帮我把音量",
            audios=[],
            stop_reason="silence_debounce",
            source="hotkey",
            voice_trace={"seg": 1},
            daemon_capturing=False,
            segment_id=1,
            epoch=ep1,
        )
        self.assertEqual(r1_late["action"], "submit_now")
        self.assertEqual(r1_late["text"], "帮我把音量，调低一点")
        self.assertEqual(r1_late["segment_ids"], [1, 2])

        # 2. Chained double continuation (seg 10 -> 11 -> 12) arriving in order [12, 10, 11] + boundary overlap dedup
        c.reset_all()
        ep = c.current_epoch()
        c.register_capture_started(10, source="wake_word")
        c.mark_segment_asr_pending(10, source="wake_word")
        c.on_continuation_started(segment_id=11)
        c.mark_segment_asr_pending(11, source="continuation")
        c.on_continuation_started(segment_id=12)
        c.mark_segment_asr_pending(12, source="continuation")

        self.assertEqual(
            c.on_voice_result(text="然后发送", audios=[], stop_reason="silence_debounce", source="continuation", voice_trace=None, daemon_capturing=False, segment_id=12, epoch=ep)["action"],
            "stitched_pending",
        )
        self.assertEqual(
            c.on_voice_result(text="帮我整理笔记", audios=[], stop_reason="silence_debounce", source="wake_word", voice_trace=None, daemon_capturing=False, segment_id=10, epoch=ep)["action"],
            "stitched_pending",
        )
        r_chain = c.on_voice_result(
            text="理笔记并总结重点",
            audios=[],
            stop_reason="silence_debounce",
            source="continuation",
            voice_trace=None,
            daemon_capturing=False,
            segment_id=11,
            epoch=ep,
        )
        self.assertEqual(r_chain["action"], "submit_now")
        # Overlap "理笔记" between seg 10 ("帮我整理笔记") and seg 11 ("理笔记并总结重点") deduplicated!
        self.assertEqual(r_chain["text"], "帮我整理笔记，并总结重点，然后发送")

        # 3. Panic/interrupt bumps epoch -> stale ASR callback from older epoch is cleanly ignored!
        old_ep = c.current_epoch()
        c.register_capture_started(20, source="hotkey")
        c.mark_segment_asr_pending(20, source="hotkey")
        new_ep = c.reset_all()
        self.assertGreater(new_ep, old_ep)
        stale = c.on_voice_result(
            text="旧的延迟识别",
            audios=[],
            stop_reason="silence_debounce",
            source="hotkey",
            voice_trace=None,
            daemon_capturing=False,
            segment_id=20,
            epoch=old_ep,
        )
        self.assertEqual(stale["action"], "ignore_stale")

        # 4. Bounded async_inbox backpressure (max_inbox_segments=3) drops oldest cleanly
        c.mark_turn_started(50, voice_origin=False)
        for idx in range(4):
            q = c.on_voice_result(
                text=f"补充{idx}",
                audios=[],
                stop_reason="silence_debounce",
                source="hotkey",
                voice_trace=None,
                daemon_capturing=False,
                segment_id=30 + idx,
                epoch=new_ep,
            )
            self.assertEqual(q["action"], "queued_async")
            if idx == 3:
                self.assertEqual(q["inbox_count"], 3)
                self.assertEqual(q["dropped_oldest"], 1)
        flushed = c.on_turn_finished(50, daemon_capturing=False)
        self.assertIsNotNone(flushed)
        self.assertEqual(flushed["text"], "补充1，补充2，补充3")

    def test_device_switch_resets_vad_and_media_collector_dynamic_vad(self):
        from skyboard.drivers.media import VadChunkCollector

        # 1. VoiceDaemon resets adaptive noise floor immediately on device switch (even when stopped)
        from skyboard.config import DEFAULT_CONFIG
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["voice"]["input_device"] = "NoisyMic"
            d = VoiceDaemon(Path(td), cfg)
            # Calibrate high ambient floor (~0.04 RMS via amp=0.056)
            noisy = _tone_pcm16(0.1, amp=0.056)
            for i in range(25):
                d.process_pcm_chunk(noisy, now=1.0 + i * 0.1)
            self.assertGreater(d._vad.noise_floor, 0.025)
            # Switch device -> noise floor resets to 0.0 so a quiet new mic is never starved
            cfg2 = copy.deepcopy(cfg)
            cfg2["voice"]["input_device"] = "QuietSnowball"
            d.apply_config(cfg2)
            self.assertEqual(d._vad.noise_floor, 0.0)

        # 2. Media VadChunkCollector uses shared AdaptiveVadTracker to detect quiet mic speech cleanly
        col = VadChunkCollector(
            sample_rate=16000,
            channels=1,
            max_sec=10.0,
            vad_silence_sec=0.4,
            vad_threshold=0.015,
            dynamic_vad=True,
        )
        # 500ms quiet floor (0.0008 RMS) + 500ms quiet speech (0.008 RMS, below static 0.015!) + 500ms quiet tail
        for _ in range(5):
            col.feed(_tone_pcm16(0.1, amp=0.0011))
        for _ in range(5):
            col.feed(_tone_pcm16(0.1, amp=0.0115))
        self.assertTrue(col.speech_detected)
        stopped = False
        for _ in range(6):
            if col.feed(_tone_pcm16(0.1, amp=0.0011)):
                stopped = True
                break
        self.assertTrue(stopped)
        self.assertEqual(col.stop_reason, "vad_silence")

    def test_unified_attention_and_config_tools_hide_legacy_aliases(self):
        from skyboard.plugins import PluginHost, load_enabled_plugins

        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg_path = Path(td) / "skyboard.toml"
            save_config(cfg_path, cfg)

            calls: list[tuple[str, dict[str, Any]]] = []

            class _FakeCtx:
                def __init__(self):
                    self.cfg = cfg
                    self.config_path = cfg_path

                def active_provider_name(self):
                    return "deepseek"

                def attention(self, **kw):
                    calls.append(("attention", kw))
                    return {"ok": True, "routed": kw}

                def watch_blocks(self, **kw):
                    calls.append(("watch_blocks", kw))
                    return {"ok": True}

            host = PluginHost(Path(__file__).resolve().parent.parent, cfg, _FakeCtx())
            load_enabled_plugins(host)
            visible_names = {s["name"] for s in host.tool_schemas()}
            all_names = set(host.tools.keys())

            # Unified tools are exposed in LLM schema
            self.assertIn("attention", visible_names)
            self.assertIn("config", visible_names)

            # 11 fragmented legacy tools are hidden from LLM prompt yet remain callable!
            legacy = {
                "watch_ambient", "watch_mute", "watch_focus", "watch_blocks", "voice_blocks",
                "wait_screen", "audio_devices", "audio_inputs", "audio_config",
                "get_config", "patch_config",
            }
            for nm in legacy:
                self.assertNotIn(nm, visible_names, f"{nm} should be hidden from LLM tool_schemas()")
                self.assertIn(nm, all_names, f"{nm} must remain callable as backward-compat alias")

            # Invoke unified attention & config handlers directly
            res_a = host.tools["attention"].handler(
                {"action": "add", "blocks": [{"kind": "audio_suppress", "ttl_s": 30}, {"kind": "heartbeat", "interval_s": 60}]},
                host.runtime,
            )
            self.assertTrue(res_a["ok"])
            self.assertEqual(len(res_a["routed"]["blocks"]), 2)

            res_c = host.tools["config"].handler(
                {"action": "set", "patch": {"voice.speak_mode": "off"}, "persist": True},
                host.runtime,
            )
            self.assertTrue(res_c["ok"])
            self.assertEqual(host.runtime.cfg["voice"]["speak_mode"], "off")

            res_g = host.tools["config"].handler({"action": "get", "key": "voice.speak_mode"}, host.runtime)
            self.assertTrue(res_g["ok"])
            self.assertEqual(res_g["value"], "off")

    def test_neural_audio_models_silero_vad_and_smart_turn_v3_eot(self):
        import numpy as np
        from skyboard.drivers.audio_models import SileroVadOnnx, SmartTurnV3Onnx, whisper_log_mel_80

        # 1. Verify Whisper-compatible 80-bin log-Mel spectrogram (left-padded 8s -> [1, 80, 800]) + gain invariance (do_normalize=True)
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        mel = whisper_log_mel_80(tone)
        mel_quiet = whisper_log_mel_80(tone * 0.05)  # 20x quieter mic gain
        self.assertEqual(mel.shape, (1, 80, 800))
        self.assertEqual(mel.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(mel)))
        # Left-padded -> trailing 100 frames (the 1s tone) must have strictly higher energy than leading silence
        self.assertGreater(float(mel[0, :, -100:].max()), float(mel[0, :, :100].max()) + 0.5)
        self.assertGreater(float(mel[0, :, -100:].mean()), float(mel[0, :, :100].mean()) + 0.05)
        # do_normalize=True makes features nearly identical across 20x mic gain difference!
        self.assertLess(float(np.abs(mel - mel_quiet).max()), 1e-2)

        # 2. Verify SileroVadOnnx v5 rolling 64-sample context (576 samples/frame) & state update
        class _Meta:
            def __init__(self, name, shape):
                self.name = name
                self.shape = shape

        seen_shapes = []
        seen_tails = []

        class _FakeSileroV5:
            def get_inputs(self):
                return [_Meta("input", [1, None]), _Meta("state", [2, 1, 128]), _Meta("sr", [])]

            def run(self, _out, feeds):
                x = feeds["input"]
                seen_shapes.append(tuple(x.shape))
                seen_tails.append(float(np.abs(x[0, :64]).mean()))
                rms = float(np.sqrt(np.mean(x * x)))
                p = 0.92 if rms > 0.05 else 0.04
                return [np.array([[p]], dtype=np.float32), feeds["state"] + 0.01]

        silero = SileroVadOnnx(session=_FakeSileroV5())
        self.assertEqual(silero.version, "v5")
        p1 = silero.process_pcm16(_tone_pcm16(amp=0.20, duration_sec=0.10))  # 1600 samples -> 3 frames (1536) + 64 remainder
        self.assertGreater(p1, 0.8)
        self.assertEqual(seen_shapes[0], (1, 576))
        self.assertEqual(seen_tails[0], 0.0)       # first frame context is zeros
        self.assertGreater(seen_tails[1], 0.0)     # second frame carries non-zero 64-sample rolling context!
        silero.reset()
        self.assertEqual(silero.last_prob, 0.0)

        # 3. Verify SmartTurnV3Onnx early commit (p=0.88) vs patient hold (p=0.12) in VoiceDaemon
        class _FakeSmartTurnSession:
            def __init__(self, prob: float):
                self.prob = prob
                self.calls = 0

            def get_inputs(self):
                return [_Meta("input_features", [1, 80, 800])]

            def run(self, _out, feeds):
                self.calls += 1
                self.last_shape = tuple(feeds["input_features"].shape)
                return [np.array([[self.prob]], dtype=np.float32)]

        class _FakeSileroToggle:
            def __init__(self):
                self.prob = 0.0
                self.resets = 0

            def reset(self):
                self.resets += 1

            def process_pcm16(self, _pcm):
                return self.prob

        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["voice"]["attention_blocks"] = [
                {
                    "kind": "audio_end_of_turn",
                    "name": "eot",
                    "enabled": True,
                    "silence_debounce_sec": 1.0,
                    "min_speech_sec": 0.25,
                    "adaptive": False,
                }
            ]
            # 3a. High completion probability (0.88) -> commits early at ~0.5s (< 1.0s base debounce!)
            emitted_fast = []
            st_fast_sess = _FakeSmartTurnSession(0.88)
            st_fast = SmartTurnV3Onnx(session=st_fast_sess)
            sv = _FakeSileroToggle()
            d_fast = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=lambda u: emitted_fast.append(u),
                silero_vad_backend=sv,
                smart_turn_backend=st_fast,
            )
            st = d_fast.status()
            self.assertEqual(st["vad_backend"], "silero_onnx")
            self.assertEqual(st["eot_backend"], "smart_turn_v3_onnx")

            d_fast.start_capture(source="hotkey", mode="toggle")
            t_now = 100.0
            # Loud keyboard clack with Silero prob=0.05 must NOT count as speech!
            sv.prob = 0.05
            d_fast.process_pcm_chunk(_tone_pcm16(amp=0.25, duration_sec=0.10), now=t_now)
            self.assertEqual(d_fast._capture_speech_sec, 0.0)

            # Real speech (0.4s) then silence
            sv.prob = 0.85
            for _ in range(4):
                t_now += 0.1
                d_fast.process_pcm_chunk(_tone_pcm16(amp=0.10, duration_sec=0.10), now=t_now)
            sv.prob = 0.05
            for _ in range(5):  # 0.5s silence -> Smart Turn p=0.88 compresses 1.0s -> 0.45s -> commits!
                t_now += 0.1
                d_fast.process_pcm_chunk(_tone_pcm16(amp=0.001, duration_sec=0.10), now=t_now)
            self.assertEqual(len(emitted_fast), 1)
            self.assertGreaterEqual(st_fast_sess.calls, 1)
            self.assertEqual(st_fast_sess.last_shape, (1, 80, 800))
            self.assertEqual(emitted_fast[0].audio_stats.get("eot_backend"), "smart_turn_v3_onnx")
            self.assertAlmostEqual(emitted_fast[0].audio_stats.get("smart_turn_prob"), 0.88, places=2)

            # 3b. Low completion probability (0.12, mid-thought) -> holds past 1.0s base debounce!
            emitted_slow = []
            st_slow = SmartTurnV3Onnx(session=_FakeSmartTurnSession(0.12))
            d_slow = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=lambda u: emitted_slow.append(u),
                silero_vad_backend=sv,
                smart_turn_backend=st_slow,
            )
            d_slow.start_capture(source="hotkey", mode="toggle")
            t_now = 200.0
            sv.prob = 0.85
            for _ in range(4):
                t_now += 0.1
                d_slow.process_pcm_chunk(_tone_pcm16(amp=0.10, duration_sec=0.10), now=t_now)
            sv.prob = 0.05
            for _ in range(11):  # 1.1s silence -> still holding because Smart Turn says incomplete!
                t_now += 0.1
                d_slow.process_pcm_chunk(_tone_pcm16(amp=0.001, duration_sec=0.10), now=t_now)
            self.assertEqual(len(emitted_slow), 0)
            for _ in range(7):  # up to 1.8s silence -> now commits cleanly
                t_now += 0.1
                d_slow.process_pcm_chunk(_tone_pcm16(amp=0.001, duration_sec=0.10), now=t_now)
            self.assertEqual(len(emitted_slow), 1)

            # 3c. Graceful fallback when models absent
            d_fb = VoiceDaemon(Path(td), cfg)
            fb_st = d_fb.status()
            self.assertEqual(fb_st["vad_backend"], "adaptive_rms")
            self.assertEqual(fb_st["eot_backend"], "statistical")

            # 3d. Merge-window retirement: starting a new capture while _pending_merge_utt is armed must retire old segment_id
            cfg_m = copy.deepcopy(DEFAULT_CONFIG)
            cfg_m["voice"]["utterance_merge_sec"] = 1.5
            coord_m = VoiceTurnCoordinator(max_inbox_segments=3, max_inbox_audio_bytes=100)
            aborted_ids = []
            dm = VoiceDaemon(
                Path(td),
                cfg_m,
                on_capture_started=lambda sid, src: coord_m.register_capture_started(sid, source=src),
                on_capture_aborted=lambda sid, rsn: (aborted_ids.append((sid, rsn)), coord_m.on_segment_aborted(sid)),
            )
            dm.start_capture(source="hotkey", mode="toggle")
            t_m = 300.0
            for _ in range(4):
                t_m += 0.1
                dm.process_pcm_chunk(_tone_pcm16(amp=0.15, duration_sec=0.10), now=t_m)
            for _ in range(10):
                t_m += 0.1
                dm.process_pcm_chunk(_tone_pcm16(amp=0.001, duration_sec=0.10), now=t_m)
            # Pending merge utterance is now held; start second capture -> old segment must be retired!
            dm.start_capture(source="hotkey", mode="toggle")
            self.assertTrue(any(rsn == "merged_into_next" for _sid, rsn in aborted_ids))
            dm.cancel_capture()

            # 3e. Singleton oversized audio payload in async_inbox must never violate max_inbox_audio_bytes
            coord_m.mark_turn_started(1, voice_origin=False)
            r_big = coord_m.on_voice_result(
                text="超长音频测试",
                source="hotkey",
                audios=[{"mime": "audio/wav", "b64": "A" * (coord_m.max_inbox_audio_bytes + 128)}],
                stop_reason="silence_debounce",
                voice_trace=None,
                daemon_capturing=False,
            )
            self.assertEqual(r_big["action"], "queued_async")
            self.assertEqual(coord_m.async_inbox[-1]["text"], "超长音频测试")
            self.assertEqual(coord_m.async_inbox[-1]["audios"], [])

    def test_config_ui_unified_workspace_endpoints(self):
        import urllib.error
        import urllib.request
        from skyboard.config import save_config
        from skyboard.config_ui import OnDemandConfigServer

        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg_path = Path(td) / "skyboard.toml"
            save_config(cfg_path, cfg)
            attn_calls = []
            audio_calls = []
            srv = OnDemandConfigServer(
                root=Path(__file__).resolve().parent.parent,
                config_path=cfg_path,
                on_applied=lambda _c: None,
                get_runtime_stats=lambda: {"last_prompt_tokens": 12000, "soft_limit_tokens": 65536, "cache_hit_pct": 85},
                attention_handler=lambda p: (attn_calls.append(p) or {"ok": True, "visual": {"blocks": []}, "audio": {"blocks": []}}),
                audio_handler=lambda p: (audio_calls.append(p) or {"ok": True, "outputs": [{"name": "Speaker"}], "inputs": [{"name": "Mic"}]}),
                voice_stats_handler=lambda: {"count": 1, "metrics": {"asr_ms": {"n": 1, "avg": 210, "p90": 210}}},
            )
            url = srv.ensure_started()
            try:
                base, q = url.split("?", 1)
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                # Without token -> 403
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    opener.open(f"{base}api/state", timeout=5)
                self.assertEqual(ctx.exception.code, 403)

                # With token -> HTML + all unified JSON endpoints
                html = opener.open(url, timeout=5).read().decode("utf-8")
                self.assertIn("注意力流", html)
                self.assertIn("高级设置", html)

                st = json.loads(opener.open(f"{base}api/state?{q}", timeout=5).read().decode("utf-8"))
                self.assertTrue(st["ok"])
                att = json.loads(opener.open(f"{base}api/attention?{q}", timeout=5).read().decode("utf-8"))
                self.assertTrue(att["ok"])
                aud = json.loads(opener.open(f"{base}api/audio?{q}", timeout=5).read().decode("utf-8"))
                self.assertTrue(aud["ok"])
                vst = json.loads(opener.open(f"{base}api/voice/stats?{q}", timeout=5).read().decode("utf-8"))
                self.assertTrue(vst["ok"])
                self.assertEqual(vst["count"], 1)

                # POST /api/attention & /api/audio
                req_a = urllib.request.Request(
                    f"{base}api/attention?{q}",
                    data=json.dumps({"action": "preset", "modality": "audio", "preset": "wake_default"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                r_a = json.loads(opener.open(req_a, timeout=5).read().decode("utf-8"))
                self.assertTrue(r_a["ok"])
                self.assertEqual(attn_calls[-1]["preset"], "wake_default")
            finally:
                srv.stop()

    def test_sentence_streaming_tts_and_cancel(self):
        import time as _time
        from skyboard.drivers.media import (
            AudioOutputDriver,
            TtsDriver,
            _TtsCancelled,
            generate_test_tone_wav,
            split_tts_sentences,
        )

        # 1. First chunk stays short (<= 24 chars) even for a long Chinese paragraph
        long_txt = (
            "哈吉米在呢，你屏幕上是一个左右分屏的 Edge 窗口：左边是 DSH 本地构建的对话，"
            "右边是一张 2026 年度个人账单表格，需要我帮你看哪一栏吗？"
        )
        chunks = split_tts_sentences(long_txt)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertLessEqual(len(chunks[0]), 26)
        self.assertEqual(split_tts_sentences("好的，马上看。"), ["好的，马上看。"])

        # 2. Async streaming playback returns immediately, plays chunks in order, and supports mid-stream cancel
        played_chunks: list[str] = []
        synth_started: list[str] = []
        play_states: list[tuple[bool, float]] = []
        metrics: list[dict] = []
        chunk1_playing = threading.Event()
        release_chunk1 = threading.Event()

        def _fake_play(pcm, nch, sw, sr, dev, vol, wait):
            played_chunks.append(f"len={len(pcm)}")
            if len(played_chunks) == 1:
                chunk1_playing.set()
                release_chunk1.wait(timeout=2.0)
            return {"ok": True, "played": True, "duration_sec": 0.2, "device": "mock"}

        audio = AudioOutputDriver(player_hook=_fake_play)
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["tts"]["backend"] = "hachimic"
        cfg["tts"]["stream_sentences"] = True
        with tempfile.TemporaryDirectory() as td:
            tts = TtsDriver(Path(td), cfg, audio)
            tts.on_playback_state = lambda spk, cd: play_states.append((spk, cd))
            tts.on_tts_metric = lambda m: metrics.append(m)

            wav_stub = generate_test_tone_wav(duration_sec=0.1)

            def _fake_synth(text, *, cancel_event=None, **_kw):
                synth_started.append(text)
                if cancel_event is not None and cancel_event.is_set():
                    raise _TtsCancelled()
                if len(synth_started) >= 2 and cancel_event is not None:
                    # Wait briefly so cancel() can interrupt chunk 2 mid-synthesis
                    if cancel_event.wait(0.4):
                        raise _TtsCancelled()
                return wav_stub, {"backend": "hachimic", "synth_ms": 120, "bytes": len(wav_stub)}

            tts.synthesize = _fake_synth  # type: ignore[method-assign]

            t0 = _time.monotonic()
            res = tts.speak("第一句先响起来。第二句正在合成。第三句应该被取消掉。", wait=False)
            dt_ms = (_time.monotonic() - t0) * 1000
            self.assertTrue(res["ok"])
            self.assertTrue(res["streaming"])
            self.assertTrue(res["queued"])
            self.assertGreaterEqual(res["chunks"], 3)
            self.assertLess(dt_ms, 250.0)  # non-blocking immediate return!

            self.assertTrue(chunk1_playing.wait(timeout=2.0))
            tts.cancel()
            release_chunk1.set()
            _time.sleep(0.25)
            # Chunk 3 must never have been played after cancel()
            self.assertEqual(len(played_chunks), 1)
            self.assertTrue(any(not spk for spk, _cd in play_states))
            self.assertGreaterEqual(len(metrics), 1)
            self.assertEqual(metrics[0]["chunk_index"], 0)

    def test_continuation_noise_rejection_and_ptt_hold_blind_pass(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["voice"]["continuation_window_sec"] = 4.0

            class _FakeSilero:
                def __init__(self):
                    self.prob = 0.05

                def reset(self):
                    pass

                def process_pcm16(self, pcm16: bytes):
                    return self.prob, 0.2

            sv = _FakeSilero()
            emitted = []
            cont_events = []
            d = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=lambda u: emitted.append(u),
                on_continuation_started=lambda g, sid: cont_events.append((g, sid)),
                silero_vad_backend=sv,
            )
            # 1. Complete a normal utterance -> arms continuation window
            d.start_capture(source="hotkey", mode="toggle")
            t_now = 500.0
            sv.prob = 0.90
            for _ in range(4):
                t_now += 0.1
                d.process_pcm_chunk(_tone_pcm16(amp=0.12, duration_sec=0.10), now=t_now)
            sv.prob = 0.05
            for _ in range(12):
                t_now += 0.1
                d.process_pcm_chunk(_tone_pcm16(amp=0.001, duration_sec=0.10), now=t_now)
            self.assertEqual(len(emitted), 1)

            # 2. Faint murmur (low RMS 0.0045 / moderate Silero 0.55) MUST NOT falsely trigger continuation!
            sv.prob = 0.55
            for _ in range(5):
                t_now += 0.1
                d.process_pcm_chunk(_tone_pcm16(amp=0.0045, duration_sec=0.10), now=t_now)
            self.assertEqual(len(cont_events), 0)

            # 3. Only 2 strong chunks (< 300ms) still shouldn't trigger; 3rd strong chunk triggers cleanly!
            sv.prob = 0.85
            for _ in range(2):
                t_now += 0.1
                d.process_pcm_chunk(_tone_pcm16(amp=0.08, duration_sec=0.10), now=t_now)
            self.assertEqual(len(cont_events), 0)
            t_now += 0.1
            d.process_pcm_chunk(_tone_pcm16(amp=0.08, duration_sec=0.10), now=t_now)
            self.assertEqual(len(cont_events), 1)
            d.cancel_capture()

            # 4. Explicit PTT hold mode: blindly captures soft speech until release (never drops on VAD!)
            emitted_hold = []
            d_hold = VoiceDaemon(
                Path(td),
                cfg,
                on_utterance=lambda u: emitted_hold.append(u),
                silero_vad_backend=sv,
            )
            d_hold.start_capture(source="hotkey", mode="toggle")
            d_hold.switch_capture_to_hold()
            sv.prob = 0.05  # Silero thinks silent, and audio is very quiet (amp=0.002)
            for _ in range(8):  # 0.8s held
                t_now += 0.1
                d_hold.process_pcm_chunk(_tone_pcm16(amp=0.002, duration_sec=0.10), now=t_now)
            # Still capturing (no silence debounce cutoff while held!)
            self.assertTrue(d_hold.is_capturing())
            self.assertEqual(len(emitted_hold), 0)
            # Release -> blindly emits held audio to ASR!
            d_hold.stop_capture(reason="hold_release")
            self.assertEqual(len(emitted_hold), 1)
            self.assertEqual(emitted_hold[0].stop_reason, "hold_release")
            self.assertGreaterEqual(emitted_hold[0].duration_sec, 0.7)

    def test_agent_cancel_check_aborts_before_stale_tool_call(self):
        from skyboard.agent import SkyboardAgent
        from skyboard.plugins import PluginHost
        from skyboard.providers import ModelTurn, ToolCall

        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            tool_calls_ran: list[str] = []
            host = PluginHost(Path(td), cfg, None)
            host.register_tool(
                name="speak",
                description="mock speak",
                parameters={"type": "object", "properties": {"text": {"type": "string"}}},
                handler=lambda args, _ctx: (tool_calls_ran.append(str(args.get("text"))) or {"ok": True}),
                plugin_id="test",
            )
            agent = SkyboardAgent(Path(td), cfg, host)
            cancelled = {"flag": False}

            class _FakeProv:
                model = "fake-model"
                supports_audio = False

                def generate(self, _sys, _msgs, _tools):
                    # Turn gets superseded right while LLM is thinking!
                    cancelled["flag"] = True
                    return ModelTurn(
                        text="",
                        tool_calls=[ToolCall(id="tc1", name="speak", arguments={"text": "旧轮废话"}, raw_arguments="{}")],
                        usage={"prompt": 10, "output": 5},
                        latency_ms=50,
                    )

            agent.provider = _FakeProv()  # type: ignore[assignment]
            res = agent.run_turn(
                event_type="prompt",
                user_text="旧问题",
                image_b64="",
                active_window="Test",
                active_win_rect=None,
                screen_size=(1920, 1080),
                uia_controls=[],
                av_summary="",
                user_stroke_boxes=[],
                tool_ctx=type("_Ctx", (), {"set_overlay_sink": lambda self, _f: None})(),
                cancel_check=lambda: cancelled["flag"],
            )
            self.assertTrue(res.get("cancelled"))
            self.assertEqual(tool_calls_ran, [])  # Stale speak() MUST NOT execute!
            self.assertEqual(len(agent.messages), 0)  # History rolled back cleanly!


if __name__ == "__main__":
    unittest.main()
