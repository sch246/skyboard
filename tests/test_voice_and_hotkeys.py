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
    AudioEndOfTurnBlock,
    AudioPassthroughRouter,
    AudioVoiceprintGateBlock,
    AudioWakeWordBlock,
    VoiceDaemon,
    VoiceUtterance,
    VoiceprintStore,
    make_audio_attention_preset,
    phrase_to_kws_line,
)
from skyboard.providers import GeminiProvider, OpenAICompatProvider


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


if __name__ == "__main__":
    unittest.main()
