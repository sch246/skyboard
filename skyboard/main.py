# -*- coding: utf-8 -*-
"""
Skyboard Main Worker Application.
Boots config, plugins, CUA UIA bridge, 30s AV ring, bidirectional Win10 canvas,
consumes any Yuzu-style 233 reboot continuation envelope, and runs the Qt event loop.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication

from skyboard.agent import OverlayDirective, SkyboardAgent
from skyboard.config import load_config, patch_config_key, save_config, snapshot_last_good, validate_config
from skyboard.providers import NullProvider
from skyboard.config_ui import OnDemandConfigServer
from skyboard.direct_control import DirectControlHub
from skyboard.drivers.av_ring import AVRingWatcher, DeltaBundle
from skyboard.drivers.media import (
    AsrDriver,
    AudioInputDriver,
    AudioOutputDriver,
    CameraDriver,
    TtsDriver,
    generate_test_tone_wav,
)
from skyboard.drivers.voice_engine import (
    AudioPassthroughRouter,
    VoiceDaemon,
    VoiceLatencyRecorder,
    VoiceTurnCoordinator,
    VoiceUtterance,
)
from skyboard.drivers.cua_bridge import (
    CuaBridge,
    send_key_combo,
    send_key_sequence,
    send_mouse_scroll,
    send_shortcut,
    send_system_click,
)
from skyboard.drivers.screen import (
    ClipboardDocumentBuffer,
    crop_zoom_with_ruler,
    encode_model_frame,
    get_screen_size,
    get_window_norm_rect,
    grab_screen_bgr,
    set_clipboard_text,
    stroke_bounding_boxes,
)
from skyboard.drivers.win_overlay import (
    ColorKeyOverlay,
    CommandPalette,
    HotkeyFilter,
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    SketchCatcher,
    VK_SPACE,
    hotkey_display_name,
)
from skyboard.mailbox import MailboxService, mail_preview, sender_display, short_mail_id
from skyboard.peer_link import PeerLinkServer
from skyboard.plugins import PluginHost, load_enabled_plugins
from skyboard.script_runtime import ScriptRuntime
from skyboard.state import consume_reboot_envelope, consume_recovery_notice, write_reboot_envelope
from skyboard.telemetry import TelemetryLogger

if hasattr(ctypes, "windll"):
    import win32gui


def _parse_cli_value(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if s.startswith(("[", "{", '"')) or (s.lstrip("-").isdigit()):
            return json.loads(s)
        if "." in s:
            return float(s)
    except Exception:
        pass
    return s


class _Signals(QObject):
    step_done = pyqtSignal(int, dict)
    step_error = pyqtSignal(int, str, str)
    busy_changed = pyqtSignal(int, str)
    auto_advance_fired = pyqtSignal()
    gate_fired = pyqtSignal(object)
    config_reloaded = pyqtSignal(dict)
    reboot_requested = pyqtSignal(int)
    transient_toast = pyqtSignal(str, str)
    peer_present = pyqtSignal(list, str, str, bool)
    peer_command = pyqtSignal(str, dict, object)
    script_layer_changed = pyqtSignal(str, list, bool)
    script_layer_cleared = pyqtSignal(object)
    script_banner = pyqtSignal(str, str)
    mailbox_toast = pyqtSignal(str)
    mailbox_unread_changed = pyqtSignal(int)
    sessions_refreshed = pyqtSignal()
    peers_refreshed = pyqtSignal()
    voice_state_changed = pyqtSignal(str, str)
    voice_result_ready = pyqtSignal(dict)
    voice_wake_rejected = pyqtSignal(str, str)
    voice_interrupted = pyqtSignal(str, str)
    voice_capture_started = pyqtSignal(int, str)
    voice_capture_aborted = pyqtSignal(int, str)
    voice_continuation_started = pyqtSignal(float, int)


class _ToolRuntimeContext:
    """Capability facade passed to plugin tool handlers during a turn."""

    def __init__(self, controller: "SkyboardController"):
        self.ctrl = controller
        self.cfg = controller.cfg
        self.config_path = controller.config_path
        self.cur_bgr: np.ndarray | None = None
        self.cur_hwnd: int = 0
        self._overlay_sink = None

    def set_frame(self, bgr: np.ndarray, hwnd: int):
        self.cur_bgr = bgr
        self.cur_hwnd = hwnd

    def set_overlay_sink(self, sink):
        self._overlay_sink = sink

    def emit_overlay(self, directive: OverlayDirective):
        if self._overlay_sink:
            self._overlay_sink(directive)

    def active_provider_name(self) -> str:
        return self.ctrl.agent.provider_name

    def zoom_crop(self, box: list[int]) -> dict[str, Any]:
        if self.cur_bgr is None:
            return {"ok": False, "error": "No frame available"}
        b64, lbl = crop_zoom_with_ruler(self.cur_bgr, box)
        return {"ok": True, "label": lbl, "_extra_images": [{"label": lbl, "b64": b64}]}

    def cua_uia(self, app_query: str = "") -> dict[str, Any]:
        items = self.ctrl.cua.get_foreground_uia_compact(self.cur_hwnd, app_query=app_query)
        return {"ok": True, "count": len(items), "controls": items[:35]}

    def cua_uia_structured(self, app_query: str = "") -> list[dict[str, Any]]:
        return self.ctrl.cua.get_foreground_uia_structured(self.cur_hwnd, app_query=app_query)

    def emit_script_layer(self, layer: str, items: list[dict[str, Any]], *, replace: bool = True) -> None:
        self.ctrl.sig.script_layer_changed.emit(str(layer or "default"), list(items), bool(replace))

    def clear_script_layers(self, layer: str | None = None) -> None:
        self.ctrl.sig.script_layer_cleared.emit(layer)

    def emit_script_banner(self, title: str, detail: str = "") -> None:
        self.ctrl.sig.script_banner.emit(str(title or ""), str(detail or ""))

    def run_script(self, code: str, timeout_sec: float = 12.0) -> dict[str, Any]:
        return self.ctrl.script_rt.execute(code, self, timeout_sec=timeout_sec)

    def cua_click(self, x: int, y: int, double: bool, right: bool, *, smooth: bool = True, check_fg: bool = True) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'; use draw_overlay instead of clicking"}
        return send_system_click(x, y, double=double, right=right, smooth=smooth, check_fg=check_fg)

    def cua_type(self, text: str, enter: bool, restore_clipboard: bool = True) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'; use draw_overlay + clipboard_text"}
        prev = self.ctrl.clip_buf.backup_user_clipboard() if restore_clipboard else None
        set_clipboard_text(text)
        time.sleep(0.03)
        send_key_combo("v", ["ctrl"])
        if enter:
            time.sleep(0.06)
            send_key_combo("enter")
        if restore_clipboard and prev is not None:
            time.sleep(0.08)
            set_clipboard_text(prev)
        return {"ok": True, "typed_len": len(text), "restored_clipboard": bool(restore_clipboard and prev is not None)}

    def cua_key(self, key: str, modifiers: list[str]) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'"}
        ok = send_key_combo(key, modifiers)
        return {"ok": ok, "key": key, "modifiers": modifiers}

    def cua_shortcut(self, action: str, repeat: int = 1) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'"}
        ok, info = send_shortcut(action, repeat)
        return {"ok": ok, "action": info} if ok else {"ok": False, "error": info}

    def cua_keys(self, steps: list[str]) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'"}

        def _paste_step(txt: str) -> None:
            prev = self.ctrl.clip_buf.backup_user_clipboard()
            set_clipboard_text(txt)
            time.sleep(0.03)
            send_key_combo("v", ["ctrl"])
            if prev is not None:
                time.sleep(0.07)
                set_clipboard_text(prev)

        return send_key_sequence(steps, paste_text_cb=_paste_step)

    def cua_scroll(self, notches: int, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'"}
        send_mouse_scroll(notches, x, y)
        return {"ok": True, "notches": notches, "pos": [x, y] if (x is not None and y is not None) else None}

    def clipboard_read(
        self,
        *,
        pull_from_focus: bool = False,
        start_line: int = 1,
        max_lines: int = 120,
        query: str = "",
    ) -> dict[str, Any]:
        if pull_from_focus:
            if (self.cfg.get("general") or {}).get("authority") != "full":
                return {"ok": False, "error": "authority is 'guide'; cannot send Ctrl+A/Ctrl+C"}
            self.mark_self_action()
            self.ctrl.clip_buf.backup_user_clipboard()
            send_shortcut("select_all", 1)
            time.sleep(0.05)
            send_shortcut("copy", 1)
            time.sleep(0.11)
        snap = self.ctrl.clip_buf.sync_from_system()
        if not snap.get("ok", True):
            return snap
        kind = snap.get("kind")
        if kind == "text":
            view = self.ctrl.clip_buf.format_view(
                str(snap.get("text") or ""),
                start_line=start_line,
                max_lines=max_lines,
                query=query,
            )
            view["pulled_from_focus"] = bool(pull_from_focus)
            return view
        if kind == "image" and snap.get("image_b64"):
            b64 = str(snap["image_b64"])
            return {
                "ok": True,
                "kind": "image",
                "width": snap.get("width"),
                "height": snap.get("height"),
                "_extra_images": [{"label": f"clipboard_image ({snap.get('width')}x{snap.get('height')})", "b64": b64}],
            }
        return snap

    def clipboard_edit(
        self,
        *,
        edits: list[dict[str, Any]] | None = None,
        content: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        validate: str = "none",
        push_to_focus: bool = False,
    ) -> dict[str, Any]:
        if push_to_focus and (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'; cannot push via Ctrl+A/Ctrl+V"}
        res = self.ctrl.clip_buf.edit_and_write(
            edits=edits,
            content=content,
            start_line=start_line,
            end_line=end_line,
            validate=validate,
            write_system=True,
        )
        if not res.get("ok"):
            return res
        if push_to_focus:
            self.mark_self_action()
            time.sleep(0.04)
            send_shortcut("select_all", 1)
            time.sleep(0.05)
            send_shortcut("paste", 1)
            time.sleep(0.06)
            res["pushed_to_focus"] = True
        return res

    def grab_av_recent(self, seconds: int) -> dict[str, Any]:
        kfs = self.ctrl.av.get_recent_keyframes(seconds)
        return {"ok": True, "summary": self.ctrl.av.snapshot_summary(), "frames": len(kfs), "_extra_images": kfs}

    def mark_self_action(self, duration_sec: float | None = None) -> None:
        self.ctrl.av.mark_self_action(duration_sec)

    def watch_ambient(self) -> dict[str, Any]:
        return self.ctrl.av.mark_ambient()

    def watch_mute(self, box: list[int] | None) -> dict[str, Any]:
        return self.ctrl.av.mute_region(box)

    def watch_focus(self, foci: list[dict[str, Any]], *, clear: bool = True) -> dict[str, Any]:
        return self.ctrl.av.set_focus_waves(foci, clear=clear)

    def watch_blocks(
        self,
        *,
        preset: str = "",
        add: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        clear: bool = False,
        status: bool = False,
    ) -> dict[str, Any]:
        if status and not preset and not add and not remove and not clear:
            return {"ok": True, **self.ctrl.av.get_attention_blocks_status()}
        return self.ctrl.av.configure_attention_blocks(preset=preset, add=add, remove=remove, clear=clear)

    def voice_blocks(
        self,
        *,
        preset: str = "",
        layer: str = "overlay",
        add: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        clear_overlays: bool = False,
        speak_mode: str = "",
        audio_passthrough: str = "",
        silence_debounce_sec: float | None = None,
        ttl_s: float | None = None,
        persist: bool | None = None,
        status: bool = False,
    ) -> dict[str, Any]:
        return self.ctrl.manage_voice_blocks(
            preset=preset,
            layer=layer,
            add=add,
            remove=remove,
            clear_overlays=clear_overlays,
            speak_mode=speak_mode,
            audio_passthrough=audio_passthrough,
            silence_debounce_sec=silence_debounce_sec,
            ttl_s=ttl_s,
            persist=persist,
            status=status,
        )

    def attention(
        self,
        *,
        action: str = "status",
        modality: str = "all",
        layer: str = "overlay",
        preset: str = "",
        blocks: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        persist: bool | None = None,
        foci: list[dict[str, Any]] | None = None,
        box: list[int] | None = None,
        clear: bool = False,
        mode: str = "change",
        text: str = "",
        gone: bool = False,
        region: list[int] | None = None,
        near: list[int] | None = None,
        radius: int = 120,
        window_contains: str = "",
        timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        return self.ctrl.manage_attention(
            action=action,
            modality=modality,
            layer=layer,
            preset=preset,
            blocks=blocks,
            remove=remove,
            persist=persist,
            foci=foci,
            box=box,
            clear=clear,
            mode=mode,
            text=text,
            gone=gone,
            region=region,
            near=near,
            radius=radius,
            window_contains=window_contains,
            timeout_sec=timeout_sec,
            cur_bgr=self.cur_bgr,
        )

    def manage_config(
        self,
        *,
        action: str = "get",
        key: str = "",
        value: Any = None,
        has_value: bool = False,
        patch: dict[str, Any] | None = None,
        persist: bool = True,
        devices: list[str] | None = None,
        query: str = "",
        duration_sec: float = 0.6,
        max_devices: int = 8,
        device: str = "",
        volume: float | None = None,
        text: str = "",
        tone_only: bool = False,
    ) -> dict[str, Any]:
        return self.ctrl.manage_config(
            action=action,
            key=key,
            value=value,
            has_value=has_value,
            patch=patch,
            persist=persist,
            devices=devices,
            query=query,
            duration_sec=duration_sec,
            max_devices=max_devices,
            device=device,
            volume=volume,
            text=text,
            tone_only=tone_only,
        )

    def find_text(self, query: str = "", region: list[int] | None = None) -> dict[str, Any]:
        return self.ctrl.av.find_text_now(query=query, region=region, bgr=self.cur_bgr)

    def wait_screen(
        self,
        *,
        mode: str = "change",
        window_contains: str = "",
        text: str = "",
        gone: bool = False,
        region: list[int] | None = None,
        near: list[int] | None = None,
        radius: int = 120,
        timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        return self.ctrl.av.set_wait_sentinel(
            mode=mode,
            window_contains=window_contains,
            text=text,
            gone=gone,
            region=region,
            near=near,
            radius=radius,
            timeout_sec=timeout_sec,
            cur_bgr=self.cur_bgr,
        )

    def camera_list(self, max_index: int = 5) -> dict[str, Any]:
        return self.ctrl.camera.list_cameras(max_index=max_index)

    def camera_snap(
        self,
        *,
        index: int | None = None,
        width: int | None = None,
        height: int | None = None,
        warmup_frames: int = 2,
        quality: int = 82,
        max_size: int = 1280,
    ) -> dict[str, Any]:
        res = self.ctrl.camera.capture_frame(
            index=index,
            width=width,
            height=height,
            warmup_frames=warmup_frames,
            quality=quality,
            max_size=max_size,
        )
        if not res.get("ok"):
            return res
        b64 = str(res.pop("image_b64", ""))
        lbl = f"camera[{res.get('index', 0)}] ({res.get('width')}x{res.get('height')})"
        res["_extra_images"] = [{"label": lbl, "b64": b64}]
        return res

    def audio_devices(self) -> dict[str, Any]:
        devs = self.ctrl.audio_out.list_output_devices()
        tcfg = (self.cfg.get("tts") or {}) if isinstance(self.cfg, dict) else {}
        return {
            "ok": True,
            "count": len(devs),
            "default_device": str(tcfg.get("default_device") or "") or "default",
            "default_volume": float(tcfg.get("default_volume", 1.0)),
            "devices": devs,
        }

    def audio_inputs(self) -> dict[str, Any]:
        devs = self.ctrl.audio_in.list_input_devices()
        acfg = (self.cfg.get("asr") or {}) if isinstance(self.cfg, dict) else {}
        vcfg = (self.cfg.get("voice") or {}) if isinstance(self.cfg, dict) else {}
        return {
            "ok": True,
            "count": len(devs),
            "default_input_device": str(acfg.get("default_input_device") or "") or "default",
            "voice_input_device": str(vcfg.get("input_device") or "") or "(inherit)",
            "devices": devs,
            "loopback_ready": bool(self.ctrl.av.audio_ok),
            "loopback_device": str(acfg.get("loopback_device") or "") or "default",
            "loopback_active_device": str(getattr(self.ctrl.av, "loopback_device_name", "") or ""),
            "loopbacks": self.ctrl.av.list_wasapi_render_devices(),
        }

    def audio_config(
        self,
        *,
        action: str = "status",
        output_device: str | None = None,
        output_volume: float | None = None,
        input_device: str | None = None,
        voice_input_device: str | None = None,
        loopback_device: str | None = None,
        persist: bool = True,
        devices: list[str] | None = None,
        query: str = "",
        duration_sec: float = 0.6,
        max_devices: int = 8,
        device: str = "",
        volume: float | None = None,
        text: str = "",
        tone_only: bool = False,
    ) -> dict[str, Any]:
        return self.ctrl.manage_audio_config(
            action=action,
            output_device=output_device,
            output_volume=output_volume,
            input_device=input_device,
            voice_input_device=voice_input_device,
            loopback_device=loopback_device,
            persist=persist,
            devices=devices,
            query=query,
            duration_sec=duration_sec,
            max_devices=max_devices,
            device=device,
            volume=volume,
            text=text,
            tone_only=tone_only,
        )

    def listen(
        self,
        *,
        source: str = "mic",
        device: str = "",
        seconds: float = 6.0,
        vad_silence_sec: float = 1.2,
        vad_threshold: float = 0.012,
        sample_rate: int = 16000,
        transcribe: bool = True,
        asr_backend: str = "",
        language: str = "",
        return_wav_b64: bool = False,
        save_path: str = "",
        stop: bool = False,
    ) -> dict[str, Any]:
        if stop:
            return self.ctrl.audio_in.stop()
        src = (source or "mic").strip().lower()
        if src == "loopback":
            cap = self.ctrl.av.get_recent_loopback_wav(seconds=seconds, target_sr=sample_rate)
        elif src == "mic":
            asr_cfg = (self.cfg.get("asr") or {}) if isinstance(self.cfg, dict) else {}
            eff_dev = device if device else str(asr_cfg.get("default_input_device") or "")
            cap = self.ctrl.audio_in.record_wav(
                device=eff_dev,
                max_sec=seconds,
                sample_rate=sample_rate,
                vad_silence_sec=vad_silence_sec,
                vad_threshold=vad_threshold,
            )
        else:
            return {"ok": False, "error": f"Unknown listen source '{src}' (use 'mic' or 'loopback')"}

        if not cap.get("ok"):
            return cap

        wav_bytes = bytes(cap.pop("wav_bytes", b""))
        out: dict[str, Any] = {"ok": True, "source": src, **cap}
        if save_path:
            p = Path(os.path.expandvars(save_path)).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(wav_bytes)
            out["wav_path"] = str(p)
        if return_wav_b64:
            import base64
            out["wav_b64"] = base64.b64encode(wav_bytes).decode("ascii")
        if transcribe:
            try:
                tr = self.ctrl.asr.transcribe_wav(wav_bytes, backend=asr_backend, language=language)
                out["text"] = str(tr.get("text") or "")
                out["asr_backend"] = str(tr.get("backend") or "")
                out["asr_ms"] = int(tr.get("asr_ms") or 0)
            except Exception as e:
                out["text"] = ""
                out["asr_error"] = str(e)
        return out

    def speak(
        self,
        *,
        text: str,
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
        if play:
            self.ctrl.voice.set_tts_speaking(True)
        res: dict[str, Any] = {}
        try:
            res = self.ctrl.tts.speak(
                text,
                device=device,
                volume=volume,
                backend=backend,
                voice=voice,
                ref_audio_path=ref_audio_path,
                prompt_text=prompt_text,
                speed=speed,
                text_lang=text_lang,
                prompt_lang=prompt_lang,
                wait=wait,
                save_path=save_path,
                play=play,
            )
        finally:
            # For async sentence-streaming playback (`streaming=True` and `wait=False`),
            # `tts.on_playback_state` tracks the true start/end of every spoken chunk.
            if play and not (res.get("streaming") and not wait):
                est_hold = 0.6 if wait else min(8.0, max(1.5, len(text or "") * 0.18 + 0.8))
                self.ctrl.voice.set_tts_speaking(False, cooldown_sec=est_hold)
        return res

    def play_audio(
        self,
        *,
        path: str = "",
        wav_b64: str = "",
        device: str = "",
        volume: float | None = None,
        wait: bool = False,
        stop: bool = False,
    ) -> dict[str, Any]:
        if stop:
            return self.ctrl.tts.cancel()
        tcfg = (self.cfg.get("tts") or {}) if isinstance(self.cfg, dict) else {}
        eff_dev = device if device else str(tcfg.get("default_device") or "")
        eff_vol = float(tcfg.get("default_volume", 1.0) if volume is None else volume)
        if wav_b64:
            import base64
            try:
                raw = base64.b64decode(wav_b64)
            except Exception as e:
                return {"ok": False, "error": f"Invalid wav_b64: {e}"}
            return self.ctrl.audio_out.play_wav_bytes(raw, device=eff_dev, volume=eff_vol, wait=wait)
        if path:
            return self.ctrl.audio_out.play_wav_file(path, device=eff_dev, volume=eff_vol, wait=wait)
        return {"ok": False, "error": "Provide path, wav_b64, or stop=true"}

    def schedule_reboot_233(self, *, reason: str, resume: bool, pending_prompt: str = "") -> None:
        write_reboot_envelope(
            self.ctrl.state_dir,
            resume=resume,
            reason=reason,
            episode_id=self.ctrl.agent.episode_id,
            goal=self.ctrl.agent.goal,
            handoff=self.ctrl.agent.build_handoff_summary(),
            pending_prompt=pending_prompt,
            provider=self.ctrl.agent.provider_name,
        )
        self.ctrl.sig.reboot_requested.emit(233)


class SkyboardController:
    def __init__(self, root: Path, config_path: Path):
        self.root = root
        self.config_path = config_path
        self.state_dir = root / "state"
        self.out_dir = root / "out"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.cfg = load_config(config_path)
        self.sig = _Signals()
        self.exit_code = 0

        gen = self.cfg.get("general") or {}
        hk = self.cfg.get("hotkey") or {}
        perc = self.cfg.get("perception") or {}
        self.auto_watch = bool(perc.get("auto_watch", gen.get("auto_watch", True)))
        self.req_gen = 0
        self.summon_open = False
        self.prev_hwnd = 0
        self.prev_title = ""
        self._cfg_mtime = config_path.stat().st_mtime if config_path.exists() else 0.0
        self._agent_lock = threading.Lock()
        self.clip_buf = ClipboardDocumentBuffer(self.state_dir)
        self._dsh_sessions_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
        self._dsh_sessions_fetching: bool = False
        self._dsh_peers_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
        self._dsh_peers_fetching: bool = False

        # Telemetry & Multi-Timescale Fast/Slow Gate Learner
        self.telemetry = TelemetryLogger(root, self.cfg)

        # Drivers
        ov_cfg = self.cfg.get("overlay") or {}
        self.cua = CuaBridge(gen.get("cua_helper_path"))
        self.av = AVRingWatcher(self.cfg, telemetry=self.telemetry)
        self.camera = CameraDriver(self.cfg)
        self.audio_out = AudioOutputDriver()
        self.audio_in = AudioInputDriver()
        self.tts = TtsDriver(root, self.cfg, self.audio_out)
        self.asr = AsrDriver(root, self.cfg)
        self.voice_latency = VoiceLatencyRecorder(self.state_dir / "voice_latency.jsonl")
        self.tts.on_tts_metric = self.voice_latency.record_tts_call
        self.tts.on_playback_state = lambda spk, cd=0.0: self.voice.set_tts_speaking(spk, cooldown_sec=cd)
        self.voice_coord = VoiceTurnCoordinator()
        self.voice = VoiceDaemon(
            root,
            self.cfg,
            on_utterance=self._on_voice_utterance_bg,
            on_state_changed=lambda st, d: self.sig.voice_state_changed.emit(st, d),
            on_wake_rejected=lambda kw, reason: self.sig.voice_wake_rejected.emit(kw, reason),
            on_interrupt=lambda kw, blk_name: self.sig.voice_interrupted.emit(kw, blk_name),
            on_capture_started=lambda seg_id, src: self.sig.voice_capture_started.emit(seg_id, src),
            on_capture_aborted=lambda seg_id, rsn: self.sig.voice_capture_aborted.emit(seg_id, rsn),
            on_continuation_started=lambda gap, seg_id=0: self.sig.voice_continuation_started.emit(gap, seg_id),
        )
        self._voice_stop_on_release: bool = False
        self._pending_palette_audios: list[dict[str, str]] = []
        self.script_rt = ScriptRuntime()
        vc = self.cfg.get("voice") or {}
        self.overlay = ColorKeyOverlay(
            summon_key=str(hk.get("summon") or "ctrl+space"),
            voice_key=str(hk.get("voice") or "rctrl+space"),
            panic_key=str(hk.get("panic") or "double_rshift"),
            double_tap_ms=int(hk.get("double_tap_window_ms") or hk.get("double_rctrl_window_ms") or 420),
            voice_hold_threshold_ms=int(hk.get("voice_hold_threshold_ms") or 320),
            voice_mode=str(vc.get("hotkey_mode") or "hybrid"),
            default_fade_ms=int(gen.get("toast_fade_ms") or 1800),
            annotation_auto_fade_sec=float(ov_cfg.get("annotation_auto_fade_sec", 0) or 0),
            draw_animation_ms=int(ov_cfg.get("draw_animation_ms", 280)),
            default_arrow_color=str(ov_cfg.get("default_arrow_color") or "#FF453A"),
        )
        self.catcher = SketchCatcher()
        self.palette = CommandPalette()
        self.palette.set_hotkey_labels(
            self.overlay.summon_label,
            voice_label=self.overlay.voice_label,
            voice_mode=str(vc.get("hotkey_mode") or "hybrid"),
            hold_threshold_ms=int(hk.get("voice_hold_threshold_ms") or 320),
        )
        self._schema_fields: list[dict[str, Any]] = self._load_schema_fields()
        self._history_path: Path = self.state_dir / "input_history.jsonl"
        self._reply_history_path: Path = self.state_dir / "reply_history.jsonl"
        self._input_history: list[dict[str, Any]] = self._load_input_history()
        self._reply_history: list[dict[str, Any]] = self._load_reply_history()
        self._last_banner_title: str = ""
        self._last_banner_detail: str = ""
        if self._reply_history:
            last_r = self._reply_history[-1]
            self._last_banner_title = str(last_r.get("reply") or "")
            self._last_banner_detail = str(last_r.get("detail") or "")
        self.palette.set_completer(self._complete_slash_command)
        self.palette.set_history_provider(self._search_input_history)
        self.palette.set_reply_history_provider(self._search_reply_history)

        # Local persistent mailbox + DSH push/pull dual-track sync (initialized before plugins so memory_intent can bind)
        self.mailbox = MailboxService(
            root,
            self.cfg,
            on_new_mail=self._on_mailbox_new_mail,
            on_unread_changed=lambda n: self.sig.mailbox_unread_changed.emit(n),
        )

        # Plugins & Agent
        self.tool_ctx = _ToolRuntimeContext(self)
        self.host = PluginHost(root, self.cfg, self.tool_ctx)
        self.host.register_mailbox(self.mailbox)
        load_enabled_plugins(self.host)
        self.agent = SkyboardAgent(root, self.cfg, self.host)
        self.av.set_episode_provider(lambda: self.agent.episode_id)

        # On-demand localhost Unified Workspace Config UI (`/ui`) — zero resident overhead
        self.config_ui = OnDemandConfigServer(
            root,
            config_path,
            on_applied=lambda new_cfg: self.sig.config_reloaded.emit(new_cfg),
            get_runtime_stats=self._runtime_stats,
            voice_handlers={
                "status": self.voice.status,
                "enroll": self._ui_voiceprint_enroll,
                "test": self._ui_voiceprint_test,
                "clear": self._ui_voiceprint_clear,
            },
            attention_handler=lambda body: self.manage_attention(
                action=str(body.get("action") or "status"),
                modality=str(body.get("modality") or "all"),
                layer=str(body.get("layer") or "overlay"),
                preset=str(body.get("preset") or ""),
                blocks=body.get("blocks"),
                remove=body.get("remove"),
                persist=body.get("persist"),
                clear=bool(body.get("clear", False)),
            ),
            audio_handler=lambda body: self.manage_audio_config(
                action=str(body.get("action") or "status"),
                output_device=body.get("output_device"),
                output_volume=body.get("output_volume"),
                input_device=body.get("input_device"),
                voice_input_device=body.get("voice_input_device"),
                loopback_device=body.get("loopback_device"),
                persist=bool(body.get("persist", True)),
                duration_sec=float(body.get("duration_sec") or 0.6),
                max_devices=int(body.get("max_devices") or 6),
                device=str(body.get("device") or ""),
                tone_only=bool(body.get("tone_only", False)),
            ),
            voice_stats_handler=lambda: self.voice_latency.summarize(limit=15),
        )

        # Direct-control facade (bypass fast-brain LLM when invoked over Peer-Link)
        self.direct = DirectControlHub(
            host=self.host,
            tool_ctx=self.tool_ctx,
            lock=self._agent_lock,
            get_cfg=lambda: self.cfg,
            on_overlay=self._direct_present_overlay,
            on_refresh_frame=self._direct_refresh_frame,
            on_before_desktop_action=lambda: self.av.mark_self_action(),
            on_after_action=lambda: self.av.note_attention(),
        )

        # Authenticated bidirectional Peer-Link HTTP server (DSH session -> Skyboard)
        self.peer_link = PeerLinkServer(
            root,
            self.cfg,
            get_status=self._peer_get_status,
            get_history=self._peer_get_history,
            get_screen=self._peer_get_screen,
            get_clipboard=self._peer_get_clipboard,
            handle_message=self._peer_handle_message,
            handle_command=self._peer_handle_command,
            handle_bind=self._peer_handle_bind,
            handle_mailbox_push=self._peer_handle_mailbox_push,
            get_mailbox=self._peer_get_mailbox,
            get_tools=self.direct.list_tools,
            handle_tool=self.direct.call_tool,
            get_events=self._peer_get_events,
            get_camera=self._peer_get_camera,
            handle_speak=self._peer_handle_speak,
            handle_listen=self._peer_handle_listen,
        )

        # Lightweight TOML mtime watcher for Ctrl+S hot-reload
        self._cfg_timer = QTimer()
        self._cfg_timer.timeout.connect(self._poll_config_file)

        # Wiring
        self.av.on_gate_fire = self._on_av_gate_fire
        self.av.on_auto_advance = lambda: self.sig.auto_advance_fired.emit()
        self.overlay.double_rctrl.connect(self.on_double_rctrl)
        self.overlay.single_esc.connect(self.cancel_summon)
        self.overlay.panic_cleared.connect(self.on_panic)
        self.overlay.human_action.connect(self.av.notify_human_action)
        self.overlay.alt_state_changed.connect(self.on_alt_changed)
        self.overlay.voice_pressed.connect(self._on_voice_trigger_pressed)
        self.overlay.voice_hold_engaged.connect(self._on_voice_trigger_hold_engaged)
        self.overlay.voice_hold_released.connect(self._on_voice_trigger_hold_released)
        self.overlay.voice_tapped.connect(self._on_voice_trigger_tapped)

        self.catcher.stroke_started.connect(self.overlay.add_stroke_start)
        self.catcher.stroke_started.connect(lambda _x, _y: self.mailbox.mark_human_active())
        self.catcher.stroke_moved.connect(self.overlay.add_stroke_point)
        self.catcher.stroke_ended.connect(self.palette.ensure_focus)
        self.catcher.undo_requested.connect(self.on_undo_stroke)
        self.catcher.wheel_scrolled.connect(self.overlay.handle_external_wheel)
        self.overlay.set_wheel_ignore_rects_provider(
            lambda: [self.palette.frameGeometry()] if self.palette.isVisible() else []
        )

        self.palette.submitted.connect(self.on_command_submitted)
        self.palette.cancelled.connect(self.cancel_summon)
        self.palette.sketch_toggled.connect(self.on_sketch_toggled)
        self.palette.clear_strokes_clicked.connect(self.overlay.clear_user_strokes)
        self.palette.mic_pressed.connect(self._on_voice_trigger_pressed)
        self.palette.mic_hold_engaged.connect(self._on_voice_trigger_hold_engaged)
        self.palette.mic_hold_released.connect(self._on_voice_trigger_hold_released)
        self.palette.mic_tapped.connect(self._on_voice_trigger_tapped)
        self.palette.reply_previewed.connect(self._on_reply_previewed)
        self.palette.reply_copied.connect(lambda txt: set_clipboard_text(txt))
        self.palette.banner_scroll_requested.connect(self.overlay.scroll_banner)

        self.sig.auto_advance_fired.connect(self.on_auto_advance)
        self.sig.gate_fired.connect(self.on_gate_fired)
        self.sig.config_reloaded.connect(lambda c: self.apply_live_config(c, notify=True))
        self.sig.step_done.connect(self.on_step_done)
        self.sig.step_error.connect(self.on_step_error)
        self.sig.busy_changed.connect(self.on_busy_changed)
        self.sig.reboot_requested.connect(self.on_reboot_requested)
        self.sig.transient_toast.connect(lambda t, d: self.overlay.show_transient_toast(t, d))
        self.sig.peer_present.connect(self._on_peer_present)
        self.sig.peer_command.connect(self._on_peer_command_qt)
        self.sig.script_layer_changed.connect(lambda layer, items, rep: self.overlay.set_script_layer(layer, items, replace=rep))
        self.sig.script_layer_cleared.connect(lambda layer: self.overlay.clear_script_layers(layer))
        self.sig.script_banner.connect(lambda title, detail: self.overlay.set_banner_text(title, detail))
        self.sig.mailbox_toast.connect(lambda txt: self.overlay.show_corner_toast(txt))
        self.sig.mailbox_unread_changed.connect(self._on_mailbox_unread_changed)
        self.sig.sessions_refreshed.connect(self._on_sessions_refreshed)
        self.sig.peers_refreshed.connect(self._on_peers_refreshed)
        self.sig.voice_state_changed.connect(self._on_voice_state_changed)
        self.sig.voice_result_ready.connect(self._on_voice_result_ready)
        self.sig.voice_wake_rejected.connect(self._on_voice_wake_rejected)
        self.sig.voice_interrupted.connect(self._on_voice_interrupted)
        self.sig.voice_capture_started.connect(self._on_voice_capture_started)
        self.sig.voice_capture_aborted.connect(self._on_voice_capture_aborted)
        self.sig.voice_continuation_started.connect(self._on_voice_continuation_started)

    def _load_input_history(self) -> list[dict[str, Any]]:
        """Load append-only JSONL rich command/prompt history (auto-migrating legacy JSON if present)."""
        records: list[dict[str, Any]] = []
        legacy = self.state_dir / "input_history.json"
        try:
            if not self._history_path.exists() and legacy.exists():
                old = json.loads(legacy.read_text(encoding="utf-8"))
                if isinstance(old, list):
                    for x in old:
                        s = str(x).strip()
                        if s:
                            records.append({"ts": "", "text": s, "kind": "command" if s.startswith("/") else "prompt", "window": ""})
            elif self._history_path.exists():
                for ln in self._history_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict) and str(obj.get("text") or "").strip():
                            records.append(obj)
                    except Exception:
                        continue
        except Exception:
            pass
        # Seed from episodes.jsonl if input_history is brand new so prior sessions are already searchable!
        if not records:
            ep_log = self.root / "logs" / "episodes.jsonl"
            if ep_log.exists():
                try:
                    for ln in ep_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-200:]:
                        obj = json.loads(ln)
                        ut = str(obj.get("user_text") or "").strip()
                        if ut:
                            records.append({
                                "ts": str(obj.get("ts") or ""),
                                "text": ut,
                                "kind": "command" if ut.startswith("/") else "prompt",
                                "window": str(obj.get("active_window") or "")[:64],
                                "provider": str(obj.get("provider") or ""),
                                "episode_id": str(obj.get("episode_id") or ""),
                            })
                except Exception:
                    pass
        return records[-3000:]

    def _record_input_history(self, text: str, *, had_strokes: bool = False) -> None:
        s = (text or "").strip()
        if not s:
            return
        rec: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "text": s,
            "kind": "command" if s.startswith("/") else "prompt",
            "window": (self.prev_title or "")[:64],
            "provider": self.agent.provider_name,
            "had_strokes": bool(had_strokes),
            "episode_id": self.agent.episode_id,
        }
        self._input_history.append(rec)
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            with self._history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            # Compact only when very large (>4500 lines -> keep newest 3000)
            if len(self._input_history) > 4500:
                self._input_history = self._input_history[-3000:]
                tmp = self._history_path.with_suffix(".jsonl.tmp")
                tmp.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in self._input_history) + "\n",
                    encoding="utf-8",
                )
                tmp.replace(self._history_path)
        except Exception:
            pass

    def _search_input_history(self, query: str = "") -> list[dict[str, Any]]:
        """Deduplicated, recency+prefix+token ranked search over persisted input history."""
        q = (query or "").strip().lower()
        q_tokens = [tok for tok in q.split() if tok]
        today = time.strftime("%Y-%m-%d")

        # Aggregate counts & keep latest metadata per unique text
        agg: dict[str, dict[str, Any]] = {}
        for idx, rec in enumerate(self._input_history):
            t = str(rec.get("text") or "").strip()
            if not t:
                continue
            prev = agg.get(t)
            cnt = (prev["count"] + 1) if prev else 1
            agg[t] = {
                "text": t,
                "ts": str(rec.get("ts") or ""),
                "window": str(rec.get("window") or ""),
                "kind": str(rec.get("kind") or "prompt"),
                "count": cnt,
                "last_idx": idx,
            }

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for entry in agg.values():
            t_low = entry["text"].lower()
            w_low = entry["window"].lower()
            if not q:
                tier = 0
            elif t_low.startswith(q):
                tier = 0
            elif q in t_low:
                tier = 1
            elif len(q_tokens) > 1 and all(tok in t_low or tok in w_low for tok in q_tokens):
                tier = 2
            elif q in w_low:
                tier = 3
            else:
                continue

            ts = entry["ts"]
            if ts.startswith(today) and len(ts) >= 16:
                ts_short = ts[11:16]
            elif len(ts) >= 10:
                ts_short = ts[5:10]
            else:
                ts_short = ""
            w = entry["window"]
            win_short = (w[:14] + "…") if len(w) > 15 else w
            scored.append((
                tier,
                -entry["last_idx"],
                {
                    "text": entry["text"],
                    "ts_short": ts_short,
                    "count": entry["count"],
                    "window_short": win_short,
                },
            ))

        scored.sort(key=lambda x: (x[0], x[1]))
        return [x[2] for x in scored[:50]]

    def _load_reply_history(self) -> list[dict[str, Any]]:
        """Load append-only JSONL assistant reply history (auto-seeded from logs/episodes.jsonl)."""
        records: list[dict[str, Any]] = []
        try:
            if self._reply_history_path.exists():
                for ln in self._reply_history_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict) and str(obj.get("reply") or "").strip():
                            records.append(obj)
                    except Exception:
                        continue
        except Exception:
            pass
        if not records:
            ep_log = self.root / "logs" / "episodes.jsonl"
            if ep_log.exists():
                try:
                    for ln in ep_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-300:]:
                        obj = json.loads(ln)
                        rep = str(obj.get("top_toast") or "").strip()
                        if rep and rep != "已完成":
                            records.append({
                                "ts": str(obj.get("ts") or ""),
                                "user": str(obj.get("user_text") or "").strip(),
                                "reply": rep,
                                "detail": str(obj.get("detail_line") or "").strip(),
                                "provider": str(obj.get("provider") or ""),
                                "episode_id": str(obj.get("episode_id") or ""),
                            })
                except Exception:
                    pass
        return records[-2000:]

    def _record_reply_history(self, *, user_text: str, reply: str, detail: str) -> None:
        rep = (reply or "").strip()
        if not rep:
            return
        rec: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "user": (user_text or "").strip()[:2000],
            "reply": rep[:600],
            "detail": (detail or "").strip()[:12000],
            "provider": self.agent.provider_name,
            "episode_id": self.agent.episode_id,
        }
        self._reply_history.append(rec)
        try:
            self._reply_history_path.parent.mkdir(parents=True, exist_ok=True)
            with self._reply_history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(self._reply_history) > 3000:
                self._reply_history = self._reply_history[-2000:]
                tmp = self._reply_history_path.with_suffix(".jsonl.tmp")
                tmp.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in self._reply_history) + "\n",
                    encoding="utf-8",
                )
                tmp.replace(self._reply_history_path)
        except Exception:
            pass

    def _search_reply_history(self, query: str = "") -> list[dict[str, Any]]:
        """Search Skyboard's assistant replies (newest first, matching reply, detail, or user question)."""
        q = (query or "").strip().lower()
        q_tokens = [tok for tok in q.split() if tok]
        today = time.strftime("%Y-%m-%d")
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for idx, rec in enumerate(self._reply_history):
            rep = str(rec.get("reply") or "").strip()
            det = str(rec.get("detail") or "").strip()
            uq = str(rec.get("user") or "").strip()
            if not rep:
                continue
            r_low, d_low, u_low = rep.lower(), det.lower(), uq.lower()
            if not q:
                tier = 0
            elif q in r_low:
                tier = 0
            elif q in d_low or q in u_low:
                tier = 1
            elif len(q_tokens) > 1 and all(tok in r_low or tok in d_low or tok in u_low for tok in q_tokens):
                tier = 2
            else:
                continue
            ts = str(rec.get("ts") or "")
            if ts.startswith(today) and len(ts) >= 16:
                ts_short = ts[11:16]
            elif len(ts) >= 10:
                ts_short = ts[5:10]
            else:
                ts_short = ""
            scored.append((tier, -idx, {"reply": rep, "detail": det, "user": uq, "ts_short": ts_short}))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [x[2] for x in scored[:40]]

    def _on_reply_previewed(self, title: str, detail: str) -> None:
        """Preview highlighted historical reply right in the top HUD banner; empty restores latest."""
        if not title and not detail:
            if self._last_banner_title:
                self.overlay.set_banner_text(self._last_banner_title, self._last_banner_detail)
        else:
            self.overlay.set_banner_text(title, detail)
        if self.palette.isVisible():
            geo = QApplication.primaryScreen().geometry()
            self.palette.move(self.palette.x(), geo.y() + self.overlay.banner_bottom_y())

    def _load_schema_fields(self) -> list[dict[str, Any]]:
        try:
            p = self.root / "skyboard" / "config_schema.json"
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                return list(data.get("fields") or [])
        except Exception:
            pass
        return []

    def _cfg_get_dotted(self, dotted: str) -> Any:
        cur: Any = self.cfg
        for part in dotted.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return cur

    def _complete_slash_command(self, text: str) -> list[dict[str, Any]]:
        """Multi-level slash command completer (commands -> /set keys -> presets/values)."""
        if not text.startswith("/"):
            return []
        raw_after = text[1:]
        has_space = " " in raw_after

        builtin_cmds: list[tuple[str, str, bool]] = [
            ("/ui", "打开本地 Schema 可视化配置台（保存即热更）", True),
            ("/dsh ", "向绑定 DSH 会话排队发消息", False),
            ("/steer ", "向绑定 DSH 会话运行中直接插话（不打断当前步）", False),
            ("/subagent ", "为绑定 DSH 会话异步启动子代理（结果自动回邮箱）", False),
            ("/sessions", "列出活跃 DSH 会话（可附关键词或直接切换）", True),
            ("/peers", "查看同组/全部 Skyboard 设备在线状态与绑定会话", True),
            ("/mail ", "浏览未读/全部邮件、阅读或原路回信", False),
            ("/bind ", "绑定或查看 DSH 会话", False),
            ("/status", "查看模型、KV 缓存命中、感知流与 DSH 绑定状态", True),
            ("/set ", "热改任意配置键：/set <键> <值>", False),
            ("/probe ", "开关 L1 静默主动探针：on / off", False),
            ("/wake ", "开关或查看语音唤醒词积木：on / off / status", False),
            ("/voice ", "查看全链路语音延迟瀑布图与动态底噪状态：stats", False),
            ("/audio ", "查看或热切换音频输入/输出/回环设备：out / in / loopback / vol / test", False),
            ("/voiceprint ", "iPad 同款声纹录入/测试/清空：enroll / test / status / clear", False),
            ("/provider ", "秒切模型服务商（无需重启）", False),
            ("/auto ", "开关收集流自动跟进：on / off", False),
            ("/toml", "打开 skyboard.toml（Ctrl+S 自动热更新）", True),
            ("/new", "开启全新对话并清空标注", True),
            ("/reboot", "233 优雅自我重启", True),
            ("/handoff ", "归档摘要到 DSH session-bus（可附备注）", False),
            ("/plugins", "查看已加载插件与工具数", True),
            ("/shot", "隐身截屏验证（cloak_check.png）", True),
            ("/quit", "退出 Skyboard", True),
        ]
        # Append any plugin-registered slash commands
        seen_cmds = {c[0].strip() for c in builtin_cmds}
        for pcmd in sorted(self.host.commands.keys()):
            c = pcmd if pcmd.startswith("/") else f"/{pcmd}"
            if c not in seen_cmds:
                builtin_cmds.append((c, "插件命令", True))

        # Level 1: command name completion
        if not has_space:
            q = text.lower()
            prefix_hits: list[dict[str, Any]] = []
            sub_hits: list[dict[str, Any]] = []
            for ins, desc, submit in builtin_cmds:
                cand = ins.strip().lower()
                item = {"insert": ins, "label": ins.strip(), "desc": desc, "submit": submit}
                if cand.startswith(q):
                    prefix_hits.append(item)
                elif q[1:] and q[1:] in cand:
                    sub_hits.append(item)
            return prefix_hits + sub_hits

        cmd_head, rest = text.split(" ", 1)
        cmd_low = cmd_head.lower()

        # Level 2: /probe, /auto, /wake, /voice, /audio, /voiceprint
        if cmd_low in ("/probe", "/auto", "/wake", "/voice", "/audio", "/voiceprint"):
            arg_q = rest.strip().lower()
            if cmd_low == "/probe":
                opts = [("on", "开启 L1 静默主动探针"), ("off", "关闭 L1 静默主动探针")]
            elif cmd_low == "/auto":
                opts = [("on", "开启收集流自动跟进"), ("off", "关闭自动跟进")]
            elif cmd_low == "/wake":
                opts = [("on", "开启唤醒词积木"), ("off", "关闭唤醒词积木（0% CPU）"), ("status", "查看语音与唤醒积木状态")]
            elif cmd_low == "/voice":
                opts = [("stats", "查看最近语音各环节耗时瀑布与动态底噪/阈值状态")]
            elif cmd_low == "/audio":
                opts = [
                    ("status", "查看当前音频输入/输出/回环路由与设备列表"),
                    ("out ", "设置默认输出设备（扬声器/耳机/Voicemeeter 或 default）"),
                    ("in ", "设置默认麦克风输入设备（或 default）"),
                    ("voice_in ", "单独设置常驻语音/唤醒麦克风（或 default 继承）"),
                    ("loopback ", "设置系统回环采集出口（或 default）"),
                    ("vol ", "设置默认播放音量增益（0.0..2.0）"),
                    ("test ", "向当前或指定输出设备播放测试提示音"),
                ]
            else:
                opts = [
                    ("enroll", "录入一遍声纹（像 iPad 念 3 遍唤醒词）"),
                    ("test", "现场测试声纹相似度"),
                    ("status", "查看声纹录入状态"),
                    ("clear", "清空已录声纹"),
                ]
            return [
                {
                    "insert": f"{cmd_low} {o}",
                    "label": f"{cmd_low} {o.strip()}",
                    "desc": d,
                    "submit": not o.endswith(" "),
                }
                for o, d in opts
                if not arg_q or o.strip().startswith(arg_q)
            ]

        # Level 2: /bind & /sessions -> list live DSH sessions asynchronously (never blocks Qt main thread!)
        if cmd_low in ("/bind", "/sessions"):
            arg_q = rest.strip().lower()
            now = time.monotonic()
            cached_ts, cached_items = self._dsh_sessions_cache
            if (now - cached_ts) > 6.0:
                self._refresh_dsh_sessions_async()
            cur_sid = str((self.cfg.get("dsh_bridge") or {}).get("session_id") or "")
            out_b: list[dict[str, Any]] = []
            if cmd_low == "/sessions":
                q_cmd = f"/sessions {rest.strip()}".strip()
                out_b.append({
                    "insert": q_cmd,
                    "label": q_cmd,
                    "desc": "列出匹配的活跃会话" if rest.strip() else "列出全部活跃会话",
                    "submit": True,
                })
            for s in cached_items:
                sid = str(s.get("sessionId") or s.get("id") or "")
                title = str(s.get("title") or "").strip()
                ws = str(s.get("workspaceTitle") or s.get("cwd") or s.get("workspacePath") or "").strip()
                running = bool(s.get("running", False))
                if not sid:
                    continue
                if arg_q and arg_q not in sid.lower() and arg_q not in title.lower() and arg_q not in ws.lower():
                    continue
                run_dot = "●" if running else "○"
                mark = " [已绑定]" if sid == cur_sid else (" [切换绑定]" if cmd_low == "/sessions" else "")
                ws_short = Path(ws).name if ("/" in ws or "\\" in ws) else ws[:14]
                ws_tag = f" · {ws_short}" if ws_short else ""
                out_b.append({
                    "insert": f"/bind {sid}",
                    "label": f"{run_dot} {sid[:12]}",
                    "desc": f"{title[:26] or '(无标题)'}{ws_tag}{mark}",
                    "submit": True,
                })
            if not out_b:
                out_b.append({"insert": "/bind ", "label": "/bind <session_id>", "desc": "输入目标 DSH Session ID", "submit": False})
            return out_b

        # Level 2: /peers -> list Skyboard peer devices asynchronously (never blocks Qt main thread!)
        if cmd_low == "/peers":
            arg_q = rest.strip().lower()
            now = time.monotonic()
            cached_ts, cached_items = self._dsh_peers_cache
            if (now - cached_ts) > 6.0:
                self._refresh_dsh_peers_async()
            self_id = self.mailbox.mailbox_id()
            out_p: list[dict[str, Any]] = []
            list_cmd = f"/peers {rest.strip()}".strip()
            out_p.append({
                "insert": list_cmd,
                "label": list_cmd,
                "desc": "列出指定分组设备" if rest.strip() else "列出全部已注册设备",
                "submit": True,
            })
            for m in cached_items:
                mid = str(m.get("mailboxId") or "").strip()
                grp = str(m.get("group") or "").strip()
                bsid = str(m.get("boundSessionId") or "").strip()
                online = bool(m.get("online", False))
                is_self = bool(m.get("isSelf") or (mid and mid == self_id))
                if not mid:
                    continue
                if arg_q and arg_q not in mid.lower() and arg_q not in grp.lower() and arg_q not in bsid.lower():
                    continue
                dot = "●" if online else "○"
                tags: list[str] = []
                if is_self:
                    tags.append("本机")
                if grp:
                    tags.append(grp)
                if bsid:
                    tags.append(f"绑定 {bsid[:10]}")
                unread = int(m.get("unreadCount") or 0)
                if unread > 0:
                    tags.append(f"未读 {unread}")
                if is_self:
                    out_p.append({
                        "insert": list_cmd,
                        "label": f"{dot} {mid}",
                        "desc": " · ".join(tags) or "本机",
                        "submit": True,
                    })
                else:
                    out_p.append({
                        "insert": f"/dsh @{mid} ",
                        "label": f"{dot} {mid}",
                        "desc": (" · ".join(tags) + " · 回车填入传话") if tags else "回车填入传话",
                        "submit": False,
                    })
            return out_p

        # Level 2: /mail [all|read <id>|ack|reply <id> <msg>]
        if cmd_low == "/mail":
            today = time.strftime("%Y-%m-%d")

            def _short_ts(ts_val: str) -> str:
                if ts_val.startswith(today) and len(ts_val) >= 16:
                    return ts_val[11:16]
                return ts_val[5:10] if len(ts_val) >= 10 else ""

            sub = rest.strip()
            sub_low = sub.lower()
            out_m: list[dict[str, Any]] = []

            if sub_low.startswith("reply "):
                after = sub[6:].strip()
                if " " in after:
                    return []  # User is typing the reply message body
                q = after.lower()
                for m in self.mailbox.list_messages(unread_only=False, limit=12):
                    full_id = m["id"]
                    short_id = short_mail_id(full_id)
                    snd = sender_display(m)
                    if q and q not in full_id.lower() and q not in snd.lower():
                        continue
                    dot = "●" if not m.get("read") else "○"
                    out_m.append({
                        "insert": f"/mail reply {full_id} ",
                        "label": f"{dot} {short_id} · {snd[:16]}",
                        "desc": mail_preview(m, 40),
                        "submit": False,
                    })
                return out_m

            if sub_low.startswith("read "):
                q = sub[5:].strip().lower()
                for m in self.mailbox.list_messages(unread_only=False, limit=12):
                    full_id = m["id"]
                    snd = sender_display(m)
                    prev = mail_preview(m, 42)
                    if q and q not in full_id.lower() and q not in snd.lower() and q not in prev.lower():
                        continue
                    dot = "●" if not m.get("read") else "○"
                    out_m.append({
                        "insert": f"/mail read {full_id}",
                        "label": f"{dot} {snd[:16]}",
                        "desc": f"{_short_ts(m.get('ts', ''))} · {prev}",
                        "submit": True,
                    })
                return out_m

            if sub_low == "all" or sub_low.startswith("all "):
                q = sub[3:].strip().lower()
                # Keep the list command first so pressing Enter on `/mail all` never silently marks/reads the 1st mail!
                out_m.append({
                    "insert": text.strip(),
                    "label": "/mail all",
                    "desc": "在顶部展开全部邮件列表",
                    "submit": True,
                })
                for m in self.mailbox.list_messages(unread_only=False, limit=12):
                    full_id = m["id"]
                    snd = sender_display(m)
                    prev = mail_preview(m, 42)
                    if q and q not in full_id.lower() and q not in snd.lower() and q not in prev.lower():
                        continue
                    dot = "●" if not m.get("read") else "○"
                    out_m.append({
                        "insert": f"/mail read {full_id}",
                        "label": f"{dot} {snd[:16]}",
                        "desc": f"{_short_ts(m.get('ts', ''))} · {prev}",
                        "submit": True,
                    })
                return out_m

            # Default `/mail ` view: unread mails right in the dropdown + lightweight actions
            unread_total = self.mailbox.unread_count()
            unread_items = self.mailbox.list_messages(unread_only=True, limit=6)
            for m in unread_items:
                full_id = m["id"]
                snd = sender_display(m)
                prev = mail_preview(m, 42)
                if sub_low and sub_low not in full_id.lower() and sub_low not in snd.lower() and sub_low not in prev.lower():
                    continue
                out_m.append({
                    "insert": f"/mail read {full_id}",
                    "label": f"● {snd[:16]}",
                    "desc": f"{_short_ts(m.get('ts', ''))} · {prev}",
                    "submit": True,
                })
            actions: list[tuple[str, str, str, bool]] = [
                ("/mail all", "/mail all", "浏览最近全部邮件（含已读）", True),
                ("/mail reply ", "/mail reply <id> <消息>", "原路回信", False),
            ]
            if unread_total > 0:
                actions.insert(1, ("/mail ack", "/mail ack", f"全部标为已读 ({unread_total})", True))
            for ins, lbl, desc, submit in actions:
                if not sub_low or sub_low in ins.lower() or sub_low in desc.lower():
                    out_m.append({"insert": ins, "label": lbl, "desc": desc, "submit": submit})
            return out_m

        # Level 2: /provider
        if cmd_low == "/provider":
            arg_q = rest.strip().lower()
            provs = self.cfg.get("providers") or {}
            out: list[dict[str, Any]] = []
            for pname, pcfg in provs.items():
                if arg_q and arg_q not in pname.lower():
                    continue
                model = str((pcfg or {}).get("model") or "")
                cur_tag = " [当前]" if pname == self.agent.provider_name else ""
                out.append({
                    "insert": f"/provider {pname}",
                    "label": f"/provider {pname}",
                    "desc": f"{model}{cur_tag}",
                    "submit": True,
                })
            return out

        # Level 2 & 3: /set <key> [value]
        if cmd_low == "/set":
            parts = rest.split(" ", 1)
            key_q = parts[0].strip()
            has_val_space = len(parts) == 2

            if not has_val_space:
                kq = key_q.lower()
                p_hits: list[dict[str, Any]] = []
                s_hits: list[dict[str, Any]] = []
                for fld in self._schema_fields:
                    k = str(fld.get("key") or "")
                    lbl = str(fld.get("label") or "")
                    cur_v = self._cfg_get_dotted(k)
                    cur_str = json.dumps(cur_v, ensure_ascii=False) if cur_v is not None else "—"
                    item = {
                        "insert": f"/set {k} ",
                        "label": k,
                        "desc": f"{lbl} [当前: {cur_str}]",
                        "submit": False,
                    }
                    if not kq or k.lower().startswith(kq):
                        p_hits.append(item)
                    elif kq in k.lower() or kq in lbl.lower():
                        s_hits.append(item)
                return p_hits + s_hits

            # Level 3: value suggestions for known schema key
            val_q = parts[1].strip().lower()
            fld = next((f for f in self._schema_fields if f.get("key") == key_q), None)
            if fld is None:
                return []
            ftype = str(fld.get("type") or "")
            cur_v = self._cfg_get_dotted(key_q)
            cands: list[tuple[str, str]] = []
            if ftype == "bool":
                cands = [("true", "开启"), ("false", "关闭")]
            elif ftype == "provider_select":
                for pname, pcfg in (self.cfg.get("providers") or {}).items():
                    cands.append((pname, str((pcfg or {}).get("model") or "")))
            elif fld.get("presets"):
                for pr in fld["presets"]:
                    cands.append((str(pr.get("value")), str(pr.get("label") or "")))
            elif fld.get("options"):
                for op in fld["options"]:
                    cands.append((str(op.get("value")), str(op.get("label") or "")))
            elif "default" in fld:
                dval = str(fld["default"])
                rng = f" (范围 {fld['min']}..{fld['max']})" if ("min" in fld and "max" in fld) else ""
                cands.append((dval, f"默认值{rng}"))
                if cur_v is not None and str(cur_v) != dval:
                    cands.append((str(cur_v), "当前值"))

            out_v: list[dict[str, Any]] = []
            for v_str, v_desc in cands:
                if val_q and val_q not in v_str.lower() and val_q not in v_desc.lower():
                    continue
                cur_mark = " ✓" if str(cur_v).lower() == v_str.lower() else ""
                out_v.append({
                    "insert": f"/set {key_q} {v_str}",
                    "label": v_str,
                    "desc": f"{v_desc}{cur_mark}",
                    "submit": True,
                })
            return out_v

        return []

    def _runtime_stats(self) -> dict[str, Any]:
        gen = self.cfg.get("general") or {}
        cache_pct = int(self.agent.total_cached_tokens * 100 / max(1, self.agent.total_prompt_tokens))
        perc_s = self.av.snapshot_summary()
        return {
            "provider": self.agent.provider_name,
            "model": self.agent.provider.model,
            "cua_ready": self.cua.ready,
            "steps": self.agent.step_count,
            "last_prompt_tokens": self.agent.last_prompt_tokens,
            "soft_limit_tokens": int(gen.get("context_soft_limit_tokens") or 65536),
            "compactions": self.agent.compaction_count,
            "cache_pct": cache_pct,
            "cache_hit_pct": cache_pct,
            "collector": perc_s,
            "perception": perc_s,
            "telemetry": self.telemetry.summary_stats(),
        }

    def _poll_config_file(self) -> None:
        if not self.config_path.exists():
            return
        try:
            mt = self.config_path.stat().st_mtime
        except Exception:
            return
        if mt <= self._cfg_mtime + 1e-6:
            return
        self._cfg_mtime = mt
        try:
            raw_text = self.config_path.read_text(encoding="utf-8-sig")
            tomllib.loads(raw_text)
            new_cfg = load_config(self.config_path)
            errs = validate_config(new_cfg)
            if errs:
                raise ValueError("; ".join(errs))
            self.apply_live_config(new_cfg, notify=True)
        except Exception as e:
            self.overlay.show_transient_toast("⚠ skyboard.toml 校验失败（已保持旧配置）", str(e)[:72])

    def _persist_config_patch(self, updates: dict[str, Any]) -> None:
        """Persist one or more dotted keys to skyboard.toml and keep in-memory cfg & mtime in sync."""
        base_cfg = load_config(self.config_path) if self.config_path.exists() else dict(self.cfg)
        new_cfg = base_cfg
        for k, v in updates.items():
            new_cfg = patch_config_key(new_cfg, k, v)
        save_config(self.config_path, new_cfg)
        if self.config_path.exists():
            try:
                self._cfg_mtime = self.config_path.stat().st_mtime
            except Exception:
                pass
        self.cfg = new_cfg
        self.tool_ctx.cfg = new_cfg
        self.agent.cfg = new_cfg

    def apply_live_config(self, new_cfg: dict[str, Any], *, notify: bool = False) -> None:
        self.cfg = new_cfg
        self.tool_ctx.cfg = new_cfg
        self.agent.cfg = new_cfg
        gen = new_cfg.get("general") or {}
        hk = new_cfg.get("hotkey") or {}
        perc = new_cfg.get("perception") or {}

        self.auto_watch = bool(perc.get("auto_watch", gen.get("auto_watch", True)))
        self.telemetry.apply_config(new_cfg)
        self.av.apply_config(new_cfg)
        self.camera.apply_config(new_cfg)
        self.tts.apply_config(new_cfg)
        self.asr.apply_config(new_cfg)
        self.voice.apply_config(new_cfg)
        if self.host.memory is not None and hasattr(self.host.memory, "apply_config"):
            self.host.memory.apply_config(new_cfg)
        self.mailbox.apply_config(new_cfg)
        self.peer_link.apply_config(new_cfg)
        ov_cfg = new_cfg.get("overlay") or {}
        vc = new_cfg.get("voice") or {}
        self.overlay.apply_hotkey_config(
            summon_key=str(hk.get("summon") or "ctrl+space"),
            voice_key=str(hk.get("voice") or "rctrl+space"),
            panic_key=str(hk.get("panic") or "double_rshift"),
            double_tap_ms=int(hk.get("double_tap_window_ms") or 420),
            voice_hold_threshold_ms=int(hk.get("voice_hold_threshold_ms") or 320),
            voice_mode=str(vc.get("hotkey_mode") or "hybrid"),
            default_fade_ms=int(gen.get("toast_fade_ms") or 1800),
            annotation_auto_fade_sec=float(ov_cfg.get("annotation_auto_fade_sec", 0) or 0),
            draw_animation_ms=int(ov_cfg.get("draw_animation_ms", 280)),
            default_arrow_color=str(ov_cfg.get("default_arrow_color") or "#FF453A"),
        )
        self.palette.set_hotkey_labels(
            self.overlay.summon_label,
            voice_label=self.overlay.voice_label,
            voice_mode=str(vc.get("hotkey_mode") or "hybrid"),
            hold_threshold_ms=int(hk.get("voice_hold_threshold_ms") or 320),
        )

        want_prov = str(gen.get("default_provider") or self.agent.provider_name)
        if want_prov == "none" or want_prov in (new_cfg.get("providers") or {}):
            try:
                self.agent.switch_provider(want_prov)
            except Exception:
                pass
        if self.config_path.exists():
            try:
                self._cfg_mtime = self.config_path.stat().st_mtime
            except Exception:
                pass
        snapshot_last_good(self.config_path, self.state_dir)
        if notify:
            self.overlay.show_transient_toast(
                f"✓ 配置已热更新 · {self.agent.provider_name}({self.agent.provider.model})",
                f"召唤:{self.overlay.summon_label} · 语音:{self.overlay.voice_label} · 清屏:{self.overlay.panic_label}",
            )

    def boot(self) -> None:
        self.overlay.show_and_cloak()
        threading.Thread(target=self.cua.start, daemon=True).start()
        self.av.start()
        self.voice.start()
        self.peer_link.start(self.cfg)
        self.mailbox.start()
        self._cfg_timer.start(1500)

        # Snapshot last_good config after successful boot
        snapshot_last_good(self.config_path, self.state_dir)

        # Check supervisor crash recovery notice
        recovery = consume_recovery_notice(self.state_dir)
        if recovery:
            self.overlay.show_transient_toast(f"⚠ {recovery}", "请检查 skyboard.toml")
            return

        # Check Yuzu-style 233 reboot continuation envelope
        env = consume_reboot_envelope(self.state_dir)
        if env:
            if env.get("provider") and env["provider"] in (self.cfg.get("providers") or {}):
                try:
                    self.agent.switch_provider(env["provider"])
                except Exception:
                    pass
            if env.get("resume"):
                self.agent.seed_from_reboot(env)
                self.overlay.set_busy(f"🔄 233 重启完成 ({env.get('reason','')})，正在接续任务...")
                QTimer.singleShot(900, lambda: self._continue_after_reboot(env))
            else:
                welcome_title = "Skyboard 重启完成 ✓"
                welcome_sub = f"{self.overlay.summon_label} 召唤/圈屏 · {self.overlay.panic_label} 清屏 · /ui 配置"
                self._last_banner_title = welcome_title
                self._last_banner_detail = welcome_sub
                self.overlay.set_present([], welcome_title, welcome_sub, transient=False)
            return

        welcome_title = f"Skyboard 就绪 · {self.agent.provider_name} ({self.agent.provider.model})"
        welcome_sub = f"{self.overlay.summon_label} 召唤/圈屏 · {self.overlay.voice_label} 语音 · {self.overlay.panic_label} 清屏 · /ui 配置"
        self._last_banner_title = welcome_title
        self._last_banner_detail = welcome_sub
        self.overlay.set_present([], welcome_title, welcome_sub, transient=False)

    def _continue_after_reboot(self, env: dict[str, Any]) -> None:
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
        bgr = grab_screen_bgr()
        pending = str(env.get("pending_prompt") or "")
        self._start_turn("reboot_resume", pending, bgr, hwnd, title, [])

    def on_double_rctrl(self) -> None:
        if self.summon_open:
            mode = str((self.cfg.get("hotkey") or {}).get("summon_when_open") or "close").strip().lower()
            if mode == "submit":
                self.palette.trigger_submit()
            else:
                self.cancel_summon()
        else:
            self.open_summon()

    def _refresh_dsh_sessions_async(self) -> None:
        if self._dsh_sessions_fetching:
            return
        if self.host.memory is None or not hasattr(self.host.memory, "list_dsh_sessions"):
            return
        self._dsh_sessions_fetching = True

        def _bg():
            try:
                res = self.host.memory.list_dsh_sessions(limit=20)
                if res.get("ok", True):
                    items = list(res.get("sessions") or res.get("items") or [])
                    self._dsh_sessions_cache = (time.monotonic(), items)
                    self.sig.sessions_refreshed.emit()
                else:
                    self._dsh_sessions_cache = (time.monotonic(), self._dsh_sessions_cache[1])
            except Exception:
                self._dsh_sessions_cache = (time.monotonic(), self._dsh_sessions_cache[1])
            finally:
                self._dsh_sessions_fetching = False

        threading.Thread(target=_bg, daemon=True, name="skyboard-sessions-cache").start()

    def _on_sessions_refreshed(self) -> None:
        if not self.palette.isVisible():
            return
        cur = self.palette.input.toPlainText().lower()
        if cur.startswith("/bind ") or cur.startswith("/sessions "):
            self.palette.refresh_completions()

    def _refresh_dsh_peers_async(self) -> None:
        if self._dsh_peers_fetching:
            return
        if self.host.memory is None or not hasattr(self.host.memory, "list_dsh_peers"):
            return
        self._dsh_peers_fetching = True

        def _bg():
            try:
                res = self.host.memory.list_dsh_peers()
                if res.get("ok", True):
                    items = list(res.get("peers") or res.get("mailboxes") or [])
                    self._dsh_peers_cache = (time.monotonic(), items)
                    self.sig.peers_refreshed.emit()
                else:
                    self._dsh_peers_cache = (time.monotonic(), self._dsh_peers_cache[1])
            except Exception:
                self._dsh_peers_cache = (time.monotonic(), self._dsh_peers_cache[1])
            finally:
                self._dsh_peers_fetching = False

        threading.Thread(target=_bg, daemon=True, name="skyboard-peers-cache").start()

    def _on_peers_refreshed(self) -> None:
        if not self.palette.isVisible():
            return
        cur = self.palette.input.toPlainText().lower()
        if cur.startswith("/peers "):
            self.palette.refresh_completions()

    def _on_mailbox_new_mail(self, mail: dict[str, Any], _unread: int, batch_count: int) -> None:
        """Non-intrusive corner toast on incoming mail; never grabs _agent_lock or overwrites HUD banner."""
        snd = sender_display(mail)
        prev = mail_preview(mail, 36)
        extra = f" (+{batch_count - 1})" if batch_count > 1 else ""
        self.sig.mailbox_toast.emit(f"📬 {snd}: {prev}{extra}")

    def _on_mailbox_unread_changed(self, _unread: int) -> None:
        if self.palette.isVisible():
            self.palette.update_base_status(self._build_palette_status())

    def _build_palette_status(self) -> str:
        cua_s = "CUA在线" if self.cua.ready else "CUA离线"
        soft_k = int((self.cfg.get("general") or {}).get("context_soft_limit_tokens") or 65536) / 1000.0
        tok_s = (
            f"tok {self.agent.last_prompt_tokens / 1000:.1f}k/{soft_k:.0f}k · 缓{int(self.agent.total_cached_tokens * 100 / max(1, self.agent.total_prompt_tokens))}%"
            if self.agent.total_prompt_tokens
            else f"新对话(上限{soft_k:.0f}k)"
        )
        unread = self.mailbox.unread_count()
        mail_tag = f" · 📬 {unread}" if unread > 0 else ""
        return (
            f"{self.agent.provider_name}({self.agent.provider.model}) · {cua_s} · {tok_s}{mail_tag} · "
            f"Shift+Enter / \\+Enter 换行 · ↓回答 ↑输入 · /命令"
        )

    def open_summon(self) -> None:
        self.mailbox.mark_human_active()
        self.av.disarm_watch()
        self.av.set_summon_open(True)
        self.summon_open = True
        self.prev_hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        self.prev_title = win32gui.GetWindowText(self.prev_hwnd) if self.prev_hwnd else ""
        self.overlay.clear_user_strokes()
        # Seamless continuity: keep the existing top HUD banner untouched; if it was cleared/faded
        # earlier, quietly restore the last reply banner right above the input bar!
        if not self.overlay.top_toast and not self.overlay.busy_text and self._last_banner_title:
            self.overlay.set_banner_text(self._last_banner_title, self._last_banner_detail)
        self.overlay.set_summon_active(True)

        st = self._build_palette_status()
        self.catcher.activate_catcher()
        self.palette.summon(st, anchor_y=self.overlay.banner_bottom_y())

    def cancel_summon(self) -> None:
        if not self.summon_open:
            return
        if self.palette.dismiss_popup_if_open():
            return
        self.summon_open = False
        self.av.set_summon_open(False)
        if self.voice.is_capturing():
            self.voice.cancel_capture()
        self._pending_palette_audios = []
        self.catcher.deactivate_catcher()
        self.palette.hide()
        self.overlay.clear_user_strokes()
        self.overlay.set_summon_active(False)
        self._restore_prev_focus()

    def on_sketch_toggled(self, enabled: bool) -> None:
        if not self.summon_open:
            return
        if enabled:
            self.catcher.activate_catcher()
            self.palette.raise_()
        else:
            self.catcher.deactivate_catcher()

    def on_alt_changed(self, alt_down: bool) -> None:
        if not self.summon_open or not self.palette.sketch_enabled:
            return
        if alt_down:
            self.catcher.deactivate_catcher()
        else:
            self.catcher.activate_catcher()
            self.palette.raise_()

    def on_undo_stroke(self) -> None:
        self.overlay.undo_stroke()

    def _restore_prev_focus(self) -> None:
        if hasattr(ctypes, "windll") and self.prev_hwnd and win32gui.IsWindow(self.prev_hwnd):
            try:
                win32gui.SetForegroundWindow(self.prev_hwnd)
            except Exception:
                pass

    def on_panic(self) -> None:
        self.req_gen += 1
        self.summon_open = False
        self.av.set_summon_open(False)
        self.av.set_reactor_busy(False)
        self.voice.cancel_capture()
        self.voice_coord.reset_all()
        try:
            self.tts.cancel()
        except Exception:
            pass
        self.voice.set_tts_speaking(False, cooldown_sec=0.0)
        self._pending_palette_audios = []
        self.catcher.deactivate_catcher()
        self.palette.hide()
        self.overlay.set_summon_active(False)
        self.overlay.show_transient_toast("已清屏 ✓", "", clear_annotations=True)
        self.av.disarm_watch()
        self.av.cancel_wait_sentinel()
        self.telemetry.record_panic_feedback()
        threading.Thread(target=self.cua.release_held_inputs, daemon=True).start()

    # --- Voice Hotkey, Mic Button, Wake Word & Voiceprint Handlers ---

    def _on_voice_trigger_pressed(self) -> None:
        self.mailbox.mark_human_active()
        if self.voice.is_capturing():
            self._voice_stop_on_release = True
            self.voice.stop_capture(reason="toggle_stop")
            return
        try:
            self.tts.cancel()
        except Exception:
            pass
        self.voice.set_tts_speaking(False, cooldown_sec=0.0)
        self._voice_stop_on_release = False
        src = "palette" if self.summon_open else "hotkey"
        vmode = str((self.cfg.get("voice") or {}).get("hotkey_mode") or "hybrid").strip().lower()
        init_mode = "hold" if vmode == "hold" else "toggle"
        self.voice.start_capture(source=src, mode=init_mode)

    def _on_voice_trigger_hold_engaged(self) -> None:
        if not self._voice_stop_on_release:
            self.voice.switch_capture_to_hold()

    def _on_voice_trigger_hold_released(self) -> None:
        if not self._voice_stop_on_release:
            self.voice.stop_capture(reason="hold_release")
        self._voice_stop_on_release = False

    def _on_voice_trigger_tapped(self) -> None:
        if self._voice_stop_on_release:
            self._voice_stop_on_release = False
            return
        # Stay in toggle/VAD mode until EOT silence debounce or second tap

    def _on_voice_capture_started(self, segment_id: int, source: str) -> None:
        if source != "palette" and not self.summon_open:
            self.voice_coord.register_capture_started(segment_id, source=source)

    def _on_voice_capture_aborted(self, segment_id: int, reason: str) -> None:
        rec = self.voice_coord.on_segment_aborted(
            segment_id=segment_id,
            daemon_capturing=self.voice.is_capturing(),
        )
        if rec is None:
            return
        if rec["action"] == "submit_now":
            self._submit_desktop_voice_turn(
                text=rec["text"],
                audios=rec["audios"],
                voice_trace=rec["trace"],
                stop_reason=rec["stop_reason"],
                stitched=bool(rec.get("stitched")),
            )
        elif rec["action"] == "queued_async":
            self.overlay.show_corner_toast(
                f"📥 已异步暂存补充语音 ({rec['inbox_count']}段) · 本步完成后自动合并发送",
                duration_ms=3200,
            )

    def _on_voice_continuation_started(self, gap_sec: float, segment_id: int = 0) -> None:
        info = self.voice_coord.on_continuation_started(segment_id=segment_id)
        if info["interrupted_voice_turn"]:
            self.req_gen += 1
            try:
                self.tts.cancel()
            except Exception:
                pass
            self.voice.set_tts_speaking(False, cooldown_sec=0.0)
            self.overlay.show_corner_toast("🔴 检测到继续说话 · 已打断半句并继续拼接...", persistent=True)
        else:
            self.overlay.show_corner_toast("🔴 检测到继续说话 · 正在拼接补充...", persistent=True)
        print(
            f"[Voice] continuation started seg={info.get('segment_id')} gap={gap_sec:.2f}s "
            f"interrupted={info['interrupted_voice_turn']} stitched={info['stitched_count']}",
            flush=True,
        )

    def _on_voice_state_changed(self, state: str, detail: str) -> None:
        self.palette.set_voice_state(state, detail)
        if self.summon_open:
            if state == "idle":
                self.overlay.clear_corner_toast()
            return
        if state == "listening_hold":
            self.overlay.show_corner_toast("🔴 按住说话中（松开即发送）...", persistent=True)
        elif state == "listening_toggle":
            self.overlay.show_corner_toast(f"🔴 聆听中（说完自动停 / {self.overlay.voice_label} 结束）", persistent=True)
        elif state == "listening_wake":
            self.overlay.show_corner_toast(f"🔴 已唤醒「{detail}」· 请说...", persistent=True)
        elif state == "listening_followup":
            self.overlay.show_corner_toast("🔴 连续对话聆听中...", persistent=True)
        elif state == "listening_continuation":
            self.overlay.show_corner_toast("🔴 检测到继续说话 · 继续拼接中...", persistent=True)
        elif state == "debouncing":
            self.overlay.show_corner_toast("🎤 停顿确认中...", persistent=True)
        elif state == "transcribing":
            self.overlay.show_corner_toast("⏳ 正在识别语音...", persistent=True)
        elif state == "idle":
            if detail == "empty":
                mic_name = str(self.voice.status().get("active_input_device_name") or "default")
                self.overlay.show_corner_toast(f"⚠ 未检测到清晰人声（麦: {mic_name} · /audio 可切换）", duration_ms=3200)
            else:
                self.overlay.clear_corner_toast()

    def _on_voice_wake_rejected(self, keyword: str, reason: str) -> None:
        print(f"[Voice] wake '{keyword}' rejected by voiceprint gate: {reason}", flush=True)

    def _on_voice_interrupted(self, keyword: str, block_name: str) -> None:
        print(f"[Voice] interrupt keyword '{keyword}' fired by block '{block_name}'", flush=True)
        self.req_gen += 1
        self.voice_coord.reset_all()
        try:
            self.tts.cancel()
        except Exception:
            pass
        self.voice.set_tts_speaking(False, cooldown_sec=0.1)
        self.overlay.show_transient_toast(f"✋ 听到打断词「{keyword}」", "已停止当前播报/动作")

    def manage_voice_blocks(
        self,
        *,
        preset: str = "",
        layer: str = "overlay",
        add: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        clear_overlays: bool = False,
        speak_mode: str = "",
        audio_passthrough: str = "",
        silence_debounce_sec: float | None = None,
        ttl_s: float | None = None,
        persist: bool | None = None,
        status: bool = False,
    ) -> dict[str, Any]:
        vc = self.cfg.get("voice") or {}
        if (
            status
            and not preset
            and not add
            and not remove
            and not clear_overlays
            and not speak_mode
            and not audio_passthrough
            and silence_debounce_sec is None
        ):
            st = self.voice.status()
            st["speak_mode"] = str(vc.get("speak_mode") or "auto")
            st["audio_passthrough"] = str(vc.get("audio_passthrough") or "auto")
            return {"ok": True, **st}

        add_list = list(add or [])
        target_layer = "base" if str(layer or "overlay").strip().lower() == "base" else "overlay"
        if silence_debounce_sec is not None:
            eot_spec: dict[str, Any] = {
                "kind": "audio_end_of_turn",
                "name": "end_of_turn" if target_layer == "base" else "eot_override",
                "enabled": True,
                "silence_debounce_sec": float(silence_debounce_sec),
            }
            if target_layer == "overlay" and ttl_s is not None:
                eot_spec["ttl_s"] = float(ttl_s)
            add_list.append(eot_spec)

        cfg_changed = False
        new_cfg = self.cfg
        if speak_mode:
            sm = speak_mode.strip().lower()
            if sm not in ("auto", "always", "off"):
                return {"ok": False, "error": f"Invalid speak_mode '{speak_mode}' (use auto/always/off)"}
            new_cfg = patch_config_key(new_cfg, "voice.speak_mode", sm)
            cfg_changed = True
        if audio_passthrough:
            ap = audio_passthrough.strip().lower()
            if ap not in ("auto", "always", "off"):
                return {"ok": False, "error": f"Invalid audio_passthrough '{audio_passthrough}' (use auto/always/off)"}
            new_cfg = patch_config_key(new_cfg, "voice.audio_passthrough", ap)
            cfg_changed = True

        st = self.voice.manage_blocks(
            preset=preset,
            add=add_list,
            remove=remove,
            clear_overlays=clear_overlays,
            layer=target_layer,
        )

        base_mutated = bool(preset or (target_layer == "base" and (add_list or remove)))
        should_persist = bool(persist) if persist is not None else (base_mutated or cfg_changed)
        if base_mutated:
            new_cfg = patch_config_key(new_cfg, "voice.attention_blocks", self.voice.export_block_specs())
        if cfg_changed or base_mutated:
            self.cfg = new_cfg
            self.tool_ctx.cfg = new_cfg
            self.agent.cfg = new_cfg
            if should_persist:
                try:
                    save_config(self.config_path, new_cfg)
                except Exception as e:
                    st["persist_error"] = str(e)
        vc_now = self.cfg.get("voice") or {}
        st["speak_mode"] = str(vc_now.get("speak_mode") or "auto")
        st["audio_passthrough"] = str(vc_now.get("audio_passthrough") or "auto")
        st["persisted"] = bool(should_persist and (cfg_changed or base_mutated))
        return {"ok": True, **st}

    def manage_audio_config(
        self,
        *,
        action: str = "status",
        output_device: str | None = None,
        output_volume: float | None = None,
        input_device: str | None = None,
        voice_input_device: str | None = None,
        loopback_device: str | None = None,
        persist: bool = True,
        devices: list[str] | None = None,
        query: str = "",
        duration_sec: float = 0.6,
        max_devices: int = 8,
        device: str = "",
        volume: float | None = None,
        text: str = "",
        tone_only: bool = False,
    ) -> dict[str, Any]:
        act = (action or "status").strip().lower()
        if act in ("list", "get", "info"):
            act = "status"

        def _norm_dev(val: str | None) -> str:
            s = str(val or "").strip()
            return "" if s.lower() == "default" else s

        def _snapshot() -> dict[str, Any]:
            tcfg = self.cfg.get("tts") or {}
            acfg = self.cfg.get("asr") or {}
            vcfg = self.cfg.get("voice") or {}
            vst = self.voice.status()
            outputs = self.audio_out.list_output_devices()
            inputs = self.audio_in.list_input_devices()
            loopbacks = self.av.list_wasapi_render_devices()
            return {
                "ok": True,
                "active": {
                    "output_device": str(tcfg.get("default_device") or "") or "default",
                    "output_volume": float(tcfg.get("default_volume", 1.0)),
                    "input_device": str(acfg.get("default_input_device") or "") or "default",
                    "voice_input_device": str(vcfg.get("input_device") or "") or "(inherit)",
                    "voice_active_device": str(vst.get("active_input_device_name") or vst.get("input_device") or "default"),
                    "voice_stream_running": bool(vst.get("stream_running")),
                    "loopback_device": str(acfg.get("loopback_device") or "") or "default",
                    "loopback_active_device": str(getattr(self.av, "loopback_device_name", "") or ""),
                    "loopback_ready": bool(self.av.audio_ok),
                    "speak_mode": str(vcfg.get("speak_mode") or "auto"),
                    "tts_backend": str(tcfg.get("backend") or ""),
                    "asr_backend": str(acfg.get("backend") or ""),
                },
                "outputs": outputs,
                "inputs": inputs,
                "loopbacks": loopbacks,
            }

        if act == "status":
            return _snapshot()

        if act == "probe_inputs":
            return self.audio_in.probe_devices(
                devices=devices,
                query=query,
                duration_sec=duration_sec,
                max_devices=max_devices,
            )

        if act == "test_output":
            tcfg = self.cfg.get("tts") or {}
            eff_dev = device.strip() if device else str(tcfg.get("default_device") or "")
            eff_vol = float(tcfg.get("default_volume", 1.0) if volume is None else volume)
            phrase = (text or "").strip() or "音频输出测试，如果你能听到这段声音说明通道正常。"
            if not tone_only:
                try:
                    self.voice.set_tts_speaking(True)
                    try:
                        r = self.tts.speak(phrase, device=eff_dev, volume=eff_vol, wait=True, play=True)
                    finally:
                        self.voice.set_tts_speaking(False, cooldown_sec=0.6)
                    if r.get("ok"):
                        return {"ok": True, "mode": "tts", **r}
                except Exception as e:
                    fallback_err = str(e)
                else:
                    fallback_err = str(r.get("error") or "")
            else:
                fallback_err = ""
            chime = generate_test_tone_wav(duration_sec=0.45)
            self.voice.set_tts_speaking(True)
            try:
                pr = self.audio_out.play_wav_bytes(chime, device=eff_dev, volume=eff_vol, wait=True)
            finally:
                self.voice.set_tts_speaking(False, cooldown_sec=0.5)
            out = {"ok": bool(pr.get("ok")), "mode": "tone", **pr}
            if fallback_err:
                out["tts_fallback_reason"] = fallback_err
            return out

        if act != "set":
            return {"ok": False, "error": f"Unknown audio_config action '{action}' (use status/set/probe_inputs/test_output)"}

        def _validate_match(req: str, catalog: list[dict[str, Any]], kind_label: str) -> tuple[bool, str, str]:
            """Resolve req against live device catalog if non-empty; return (ok, canonical_or_req, error)."""
            if not req or not catalog:
                return True, req, ""
            if req.isdigit():
                idx = int(req)
                for d in catalog:
                    if int(d.get("id", -1)) == idx:
                        return True, str(d.get("name") or req), ""
                avail = ", ".join(f"[{d['id']}] {d['name']}" for d in catalog[:10])
                return False, "", f"{kind_label} index {idx} not found. Available: {avail}"
            low = req.lower()
            for d in catalog:
                name = str(d.get("name") or "")
                if low in name.lower():
                    return True, name, ""
            avail = ", ".join(f"[{d['id']}] {d['name']}" for d in catalog[:10])
            return False, "", f"{kind_label} '{req}' not found. Available: {avail}"

        new_cfg = self.cfg
        changed: dict[str, Any] = {}
        mic_changed = False
        lb_changed = False

        if output_device is not None:
            req = _norm_dev(output_device)
            ok, resolved, err = _validate_match(req, self.audio_out.list_output_devices(), "Output device")
            if not ok:
                return {"ok": False, "error": err}
            new_cfg = patch_config_key(new_cfg, "tts.default_device", resolved)
            changed["output_device"] = resolved or "default"

        if output_volume is not None:
            vol = float(output_volume)
            if vol < 0.0 or vol > 2.0:
                return {"ok": False, "error": "output_volume must be between 0.0 and 2.0"}
            new_cfg = patch_config_key(new_cfg, "tts.default_volume", round(vol, 3))
            changed["output_volume"] = round(vol, 3)

        if input_device is not None:
            req = _norm_dev(input_device)
            ok, resolved, err = _validate_match(req, self.audio_in.list_input_devices(), "Input device")
            if not ok:
                return {"ok": False, "error": err}
            new_cfg = patch_config_key(new_cfg, "asr.default_input_device", resolved)
            changed["input_device"] = resolved or "default"
            mic_changed = True

        if voice_input_device is not None:
            req = _norm_dev(voice_input_device)
            ok, resolved, err = _validate_match(req, self.audio_in.list_input_devices(), "Voice input device")
            if not ok:
                return {"ok": False, "error": err}
            new_cfg = patch_config_key(new_cfg, "voice.input_device", resolved)
            changed["voice_input_device"] = resolved or "(inherit)"
            mic_changed = True

        if loopback_device is not None:
            req = _norm_dev(loopback_device)
            ok, resolved, err = _validate_match(req, self.av.list_wasapi_render_devices(), "Loopback device")
            if not ok:
                return {"ok": False, "error": err}
            new_cfg = patch_config_key(new_cfg, "asr.loopback_device", resolved)
            changed["loopback_device"] = resolved or "default"
            lb_changed = True

        if not changed:
            snap = _snapshot()
            snap["changed"] = {}
            snap["persisted"] = False
            return snap

        self.cfg = new_cfg
        self.tool_ctx.cfg = new_cfg
        self.agent.cfg = new_cfg
        self.tts.apply_config(new_cfg)
        self.asr.apply_config(new_cfg)
        if mic_changed:
            self.voice.apply_config(new_cfg)
            self.voice.reload_input_device()
        if lb_changed:
            self.av.apply_config(new_cfg)

        persisted = False
        persist_err = ""
        if persist:
            try:
                save_config(self.config_path, new_cfg)
                if self.config_path.exists():
                    self._cfg_mtime = self.config_path.stat().st_mtime
                persisted = True
            except Exception as e:
                persist_err = str(e)

        snap = _snapshot()
        snap["changed"] = changed
        snap["persisted"] = persisted
        if persist_err:
            snap["persist_error"] = persist_err
        return snap

    def manage_attention(
        self,
        *,
        action: str = "status",
        modality: str = "all",
        layer: str = "overlay",
        preset: str = "",
        blocks: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        persist: bool | None = None,
        foci: list[dict[str, Any]] | None = None,
        box: list[int] | None = None,
        clear: bool = False,
        mode: str = "change",
        text: str = "",
        gone: bool = False,
        region: list[int] | None = None,
        near: list[int] | None = None,
        radius: int = 120,
        window_contains: str = "",
        timeout_sec: float = 30.0,
        cur_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Unified multimodal (visual + audio) attention block & wait controller."""
        act = (action or "status").strip().lower()
        mod = (modality or "all").strip().lower()
        if mod not in ("all", "visual", "audio"):
            return {"ok": False, "error": f"Unknown modality '{modality}' (use all/visual/audio)"}

        _AUDIO_KINDS = {
            "audio_wake_word",
            "wake_word",
            "audio_barge_in",
            "barge_in",
            "interrupt_word",
            "stop_word",
            "audio_voiceprint_gate",
            "voiceprint_gate",
            "audio_end_of_turn",
            "end_of_turn",
            "audio_attention_boost",
            "audio_energy_spike",
            "energy_spike",
            "audio_suppress",
            "suppress_audio",
        }
        _AUDIO_PRESETS = {"wake_default", "wake_with_followup", "dictation_relaxed", "manual_only"}
        _VISUAL_PRESETS = {"passive", "watchful", "gaming", "quiet"}

        def _unified_snapshot() -> dict[str, Any]:
            out: dict[str, Any] = {"ok": True, "modality": mod}
            if mod in ("all", "visual"):
                out["visual"] = self.av.get_attention_blocks_status()
            if mod in ("all", "audio"):
                vc = self.cfg.get("voice") or {}
                ast = self.voice.status()
                ast["speak_mode"] = str(vc.get("speak_mode") or "auto")
                ast["audio_passthrough"] = str(vc.get("audio_passthrough") or "auto")
                out["audio"] = ast
            return out

        if act == "status" and not preset and not blocks and not remove and not clear:
            return _unified_snapshot()

        if act == "wait":
            return self.av.set_wait_sentinel(
                mode=mode,
                window_contains=window_contains,
                text=text,
                gone=gone,
                region=region,
                near=near,
                radius=radius,
                timeout_sec=timeout_sec,
                cur_bgr=cur_bgr,
            )

        if act == "focus":
            return self.av.set_focus_waves(list(foci or []), clear=bool(clear if clear else True))

        if act == "ambient":
            return self.av.mark_ambient()

        if act == "mute":
            return self.av.mute_region(box)

        vis_add: list[dict[str, Any]] = []
        aud_add: list[dict[str, Any]] = []
        for spec in (blocks or []):
            if not isinstance(spec, dict):
                continue
            k = str(spec.get("kind") or spec.get("type") or "").strip().lower()
            if mod == "audio" or (mod == "all" and (k in _AUDIO_KINDS or k.startswith("audio_"))):
                aud_add.append(spec)
            else:
                vis_add.append(spec)

        vis_preset = ""
        aud_preset = ""
        if preset:
            p_low = preset.strip().lower()
            if mod == "visual" or (mod == "all" and p_low in _VISUAL_PRESETS):
                vis_preset = p_low
            elif mod == "audio" or (mod == "all" and p_low in _AUDIO_PRESETS):
                aud_preset = p_low
            else:
                return {
                    "ok": False,
                    "error": (
                        f"Unknown preset '{preset}'. Visual: {sorted(_VISUAL_PRESETS)}; "
                        f"Audio: {sorted(_AUDIO_PRESETS)}"
                    ),
                }

        rm_list = [str(x).strip() for x in (remove or []) if str(x).strip()]
        vis_clear = bool(clear or act == "clear") and mod in ("all", "visual")
        aud_clear_overlays = bool(act in ("clear_overlays", "clear") or clear) and mod in ("all", "audio")

        results: dict[str, Any] = {"ok": True, "action": act, "modality": mod}
        if mod in ("all", "visual") and (vis_preset or vis_add or (rm_list and act in ("remove", "add")) or vis_clear):
            results["visual"] = self.av.configure_attention_blocks(
                preset=vis_preset,
                add=vis_add,
                remove=rm_list,
                clear=vis_clear,
            )
        if mod in ("all", "audio") and (
            aud_preset or aud_add or (rm_list and act in ("remove", "add")) or aud_clear_overlays
        ):
            results["audio"] = self.manage_voice_blocks(
                preset=aud_preset,
                layer=layer,
                add=aud_add,
                remove=rm_list,
                clear_overlays=aud_clear_overlays,
                persist=persist,
            )
        if "visual" not in results and mod in ("all", "visual"):
            results["visual"] = self.av.get_attention_blocks_status()
        if "audio" not in results and mod in ("all", "audio"):
            results["audio"] = self.voice.status()
        return results

    def manage_config(
        self,
        *,
        action: str = "get",
        key: str = "",
        value: Any = None,
        has_value: bool = False,
        patch: dict[str, Any] | None = None,
        persist: bool = True,
        devices: list[str] | None = None,
        query: str = "",
        duration_sec: float = 0.6,
        max_devices: int = 8,
        device: str = "",
        volume: float | None = None,
        text: str = "",
        tone_only: bool = False,
    ) -> dict[str, Any]:
        """Unified live config & audio/device routing controller with immediate hot-reload."""
        from skyboard.config import redacted_config

        act = (action or "get").strip().lower()
        if act in ("status", "read"):
            act = "get"

        if act == "devices":
            snap = self.manage_audio_config(action="status")
            snap["cameras"] = self.camera.list_cameras(max_index=4).get("cameras", [])
            return snap

        if act == "probe_audio":
            return self.manage_audio_config(
                action="probe_inputs",
                devices=devices,
                query=query,
                duration_sec=duration_sec,
                max_devices=max_devices,
            )

        if act == "test_audio":
            return self.manage_audio_config(
                action="test_output",
                device=device,
                volume=volume,
                text=text,
                tone_only=tone_only,
            )

        if act == "get":
            red = redacted_config(self.cfg)
            if key:
                cur: Any = red
                for part in key.strip().split("."):
                    if isinstance(cur, dict) and part in cur:
                        cur = cur[part]
                    else:
                        return {"ok": False, "error": f"Config key not found: '{key}'"}
                return {"ok": True, "key": key.strip(), "value": cur}
            return {
                "ok": True,
                "config_path": str(self.config_path),
                "active_provider": self.agent.provider_name,
                "config": red,
            }

        if act != "set":
            return {"ok": False, "error": f"Unknown config action '{action}' (use get/set/devices/probe_audio/test_audio)"}

        updates: dict[str, Any] = {}
        if isinstance(patch, dict):
            for k, v in patch.items():
                ks = str(k or "").strip()
                if ks:
                    updates[ks] = v
        if key.strip() and has_value:
            updates[key.strip()] = value

        if not updates:
            return {"ok": False, "error": "Provide `key`+`value` or `patch={...}` for config(action='set')"}

        # Route pure audio device shortcuts cleanly if present, and apply all general dotted keys with validation
        audio_keys = {
            "tts.default_device": "output_device",
            "tts.default_volume": "output_volume",
            "asr.default_input_device": "input_device",
            "voice.input_device": "voice_input_device",
            "asr.loopback_device": "loopback_device",
        }
        audio_kwargs: dict[str, Any] = {}
        other_updates: dict[str, Any] = {}
        for k, v in updates.items():
            if k in audio_keys:
                audio_kwargs[audio_keys[k]] = v
            else:
                other_updates[k] = v

        audio_res: dict[str, Any] | None = None
        if audio_kwargs:
            audio_res = self.manage_audio_config(action="set", persist=persist, **audio_kwargs)
            if not audio_res.get("ok"):
                return audio_res

        if other_updates:
            new_cfg = self.cfg
            for k, v in other_updates.items():
                new_cfg = patch_config_key(new_cfg, k, v)
            errs = validate_config(new_cfg)
            if errs:
                return {"ok": False, "error": f"Config validation failed: {'; '.join(errs)}"}
            if persist:
                save_config(self.config_path, new_cfg)
                if self.config_path.exists():
                    try:
                        self._cfg_mtime = self.config_path.stat().st_mtime
                    except Exception:
                        pass
            # Hot-reload safely on Qt main thread (and update immediate in-memory refs)
            self.cfg = new_cfg
            self.tool_ctx.cfg = new_cfg
            self.agent.cfg = new_cfg
            self.sig.config_reloaded.emit(new_cfg)

        out: dict[str, Any] = {
            "ok": True,
            "updated": updates,
            "persisted": bool(persist),
            "hot_reloaded": True,
        }
        if audio_res is not None:
            out["audio"] = audio_res.get("active")
        return out

    def _on_voice_utterance_bg(self, utt: VoiceUtterance) -> None:
        import base64 as _b64

        epoch = (
            self.voice_coord.mark_segment_asr_pending(utt.segment_id, source=utt.source)
            if utt.source != "palette"
            else self.voice_coord.current_epoch()
        )

        if utt.stop_reason == "wake_only":
            trace = self.voice_latency.begin_utterance(utt, asr_ms=0, asr_ok=True, asr_text=utt.wake_keyword)
            self.voice.log_eot_commit(utt, len(utt.wake_keyword or ""))
            self.sig.voice_result_ready.emit({
                "segment_id": utt.segment_id,
                "epoch": epoch,
                "source": utt.source,
                "stop_reason": "wake_only",
                "text": "",
                "asr_ok": True,
                "asr_error": "",
                "audios": [],
                "audio_reason": "wake_only",
                "duration_sec": utt.duration_sec,
                "wake_keyword": utt.wake_keyword,
                "voiceprint_score": utt.voiceprint_score,
                "voice_trace": trace,
            })
            return

        t_asr0 = time.monotonic()
        try:
            asr_res = self.asr.transcribe_wav_bytes(utt.wav_bytes)
        except Exception as e:
            asr_res = {"ok": False, "text": "", "error": str(e)}
        asr_ms = int(asr_res.get("asr_ms") or round((time.monotonic() - t_asr0) * 1000))
        text = str(asr_res.get("text") or "").strip() if asr_res.get("ok") else ""
        vc = self.cfg.get("voice") or {}
        attach_audio, reason = AudioPassthroughRouter.should_attach_audio(
            mode=str(vc.get("audio_passthrough") or "auto"),
            provider_supports_audio=bool(getattr(self.agent.provider, "supports_audio", False)),
            asr_text=text,
            asr_ok=bool(asr_res.get("ok")),
            duration_sec=utt.duration_sec,
        )
        audios: list[dict[str, str]] = []
        if attach_audio:
            audios.append({
                "b64": _b64.b64encode(utt.wav_bytes).decode("ascii"),
                "mime_type": "audio/wav",
                "format": "wav",
                "label": f"voice_input ({utt.duration_sec:.1f}s, {reason})",
            })
        trace = self.voice_latency.begin_utterance(
            utt,
            asr_ms=asr_ms,
            asr_ok=bool(asr_res.get("ok")),
            asr_text=text,
            asr_error=str(asr_res.get("error") or ""),
        )
        self.voice.log_eot_commit(utt, len(text))
        self.sig.voice_result_ready.emit({
            "segment_id": utt.segment_id,
            "epoch": epoch,
            "source": utt.source,
            "stop_reason": utt.stop_reason,
            "text": text,
            "asr_ok": bool(asr_res.get("ok")),
            "asr_error": str(asr_res.get("error") or ""),
            "audios": audios,
            "audio_reason": reason,
            "duration_sec": utt.duration_sec,
            "wake_keyword": utt.wake_keyword,
            "voiceprint_score": utt.voiceprint_score,
            "voice_trace": trace,
        })

    def _submit_desktop_voice_turn(
        self,
        *,
        text: str,
        audios: list[dict[str, str]],
        voice_trace: dict[str, Any] | None,
        stop_reason: str = "",
        stitched: bool = False,
        inbox_count: int = 0,
    ) -> None:
        preview = (text[:30] + "…") if len(text) > 30 else (text or "原生语音")
        if inbox_count > 1:
            busy_lbl = f"🎤 已合并 {inbox_count} 段暂存语音「{preview}」· 思考中..."
        elif stitched:
            busy_lbl = f"🎤 已拼接续说「{preview}」· 思考中..."
        else:
            busy_lbl = f"🎤 「{preview}」· 思考中..."
        self.overlay.set_busy(busy_lbl)
        self._record_input_history(text or "[原生语音输入]", had_strokes=False)
        cur_hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else self.prev_hwnd
        cur_title = win32gui.GetWindowText(cur_hwnd) if cur_hwnd else self.prev_title
        bgr = grab_screen_bgr()
        recent_bundle = self.av.drain_recent_bundle("voice_context", max_age_sec=0.0)
        delta_tl = recent_bundle.timeline_text if recent_bundle else ""
        sb_sheets = recent_bundle.storyboards if recent_bundle else []
        ev = "steer" if self.agent.step_count > 0 else "prompt"
        self._start_turn(
            ev,
            text or "（用户通过原生语音提问，请直接听取附带音频并回应）",
            bgr,
            cur_hwnd,
            cur_title,
            [],
            delta_timeline=delta_tl,
            storyboards=sb_sheets,
            user_audios=audios,
            voice_origin=True,
            voice_trace=voice_trace,
            voice_stop_reason=stop_reason,
        )

    def _play_local_wake_ack_bg(self) -> None:
        """0-LLM instant local wake acknowledgment (cached wav if available, else crisp chime)."""
        vc = self.cfg.get("voice") or {}
        if str(vc.get("speak_mode") or "auto").strip().lower() == "off":
            return
        tcfg = self.cfg.get("tts") or {}
        eff_dev = str(tcfg.get("default_device") or "")
        eff_vol = float(tcfg.get("default_volume", 1.0))
        ack_wav = self.state_dir / "wake_ack.wav"

        def _play() -> None:
            self.voice.set_tts_speaking(True)
            try:
                if ack_wav.is_file():
                    self.audio_out.play_wav_file(str(ack_wav), device=eff_dev, volume=eff_vol, wait=True)
                else:
                    chime = generate_test_tone_wav(freq_hz=880.0, duration_sec=0.18)
                    self.audio_out.play_wav_bytes(chime, device=eff_dev, volume=min(eff_vol, 0.7), wait=True)
            except Exception:
                pass
            finally:
                self.voice.set_tts_speaking(False, cooldown_sec=0.18)

        threading.Thread(target=_play, name="skyboard-wake-ack", daemon=True).start()

    def _on_voice_result_ready(self, payload: dict[str, Any]) -> None:
        if not self.voice.is_capturing() and not self.voice_coord.continuation_capturing:
            self.overlay.clear_corner_toast()
        seg_id = int(payload.get("segment_id") or 0)
        epoch = payload.get("epoch")
        source = str(payload.get("source") or "hotkey")
        stop_reason = str(payload.get("stop_reason") or "")
        text = str(payload.get("text") or "").strip()
        audios = list(payload.get("audios") or [])
        voice_trace = payload.get("voice_trace")
        wake_kw = str(payload.get("wake_keyword") or "").strip()
        vc = self.cfg.get("voice") or {}

        # Bare wake-word ("哈基米" followed by silence): 0-LLM instant local ack + arm 14s follow-up window!
        # Never starts an LLM turn or sets turn_in_flight, so user's immediate next sentence triggers cleanly.
        if stop_reason == "wake_only":
            if seg_id > 0:
                self.voice_coord.on_segment_aborted(segment_id=seg_id, epoch=epoch, daemon_capturing=self.voice.is_capturing())
            self.voice.note_reply_finished()
            self.voice.manage_blocks(
                layer="overlay",
                add=[{
                    "kind": "audio_attention_boost",
                    "name": "wake_ack_followup",
                    "enabled": True,
                    "gain": 1.6,
                    "half_life_s": 14.0,
                    "allow_followup_without_wake": True,
                    "once": True,
                    "ttl_s": 16.0,
                }],
            )
            kw_label = wake_kw or "唤醒词"
            if self.summon_open:
                self.palette.status_label.setText(f"🎤 听到「{kw_label}」· 在呢，请直接说或打字")
            else:
                self.overlay.show_corner_toast(f"🎤 听到「{kw_label}」· 在呢，请说...", duration_ms=4200)
                if not self.voice_coord.continuation_capturing and not self.voice.is_capturing():
                    self._play_local_wake_ack_bg()
            self.voice_latency.finish_turn(voice_trace, ok=True)
            return

        if source == "palette" or self.summon_open:
            if not text and not audios:
                err = str(payload.get("asr_error") or "")
                self.voice_latency.finish_turn(voice_trace, ok=False, error=err or "empty_asr")
                if err:
                    self.palette.status_label.setText(f"⚠ 语音识别失败: {err[:64]}")
                    self.overlay.show_transient_toast("⚠ 语音识别失败", err[:72])
                else:
                    self.palette.status_label.setText("🎤 未识别到有效语音 · 请靠近麦克风或 /audio 切换麦")
                return
            self.voice_latency.finish_turn(voice_trace, ok=True)
            if audios:
                self._pending_palette_audios.extend(audios)
            if text:
                self.palette.append_voice_text(text)
                self.palette.status_label.setText(f"🎤 已识别语音（{float(payload.get('duration_sec') or 0):.1f}s）· Enter 发送")
            elif audios:
                tot_s = float(payload.get("duration_sec") or 0.0)
                cnt = len(self._pending_palette_audios)
                self.palette.status_label.setText(
                    f"🎤 已附带原声 {tot_s:.1f}s (共{cnt}段) · 按 Enter 直接发给 {self.agent.provider_name}，或继续补文字/圈画"
                )
            if bool(vc.get("auto_submit_palette", False)):
                self.palette.trigger_submit()
            return

        # Desktop direct voice trigger (wake_word / hotkey / followup / continuation)
        if not bool(vc.get("auto_submit_desktop", True)):
            if seg_id > 0:
                self.voice_coord.on_segment_aborted(segment_id=seg_id, epoch=epoch, daemon_capturing=self.voice.is_capturing())
            if not text and not audios:
                err = str(payload.get("asr_error") or "")
                self.voice_latency.finish_turn(voice_trace, ok=False, error=err or "empty_asr")
                if err:
                    self.overlay.show_transient_toast("⚠ 语音识别失败", err[:72])
                else:
                    self.overlay.show_corner_toast("🎤 未识别到有效语音", duration_ms=2600)
                return
            self.voice_latency.finish_turn(voice_trace, ok=True)
            self.open_summon()
            if audios:
                self._pending_palette_audios.extend(audios)
            if text:
                self.palette.append_voice_text(text)
            return

        # Segment-ledger stitching + bounded async voice inbox accumulation
        decision = self.voice_coord.on_voice_result(
            text=text,
            audios=audios,
            stop_reason=stop_reason,
            source=source,
            voice_trace=voice_trace,
            daemon_capturing=self.voice.is_capturing(),
            segment_id=seg_id,
            epoch=epoch,
        )
        act = decision["action"]
        if act == "ignore_stale":
            self.voice_latency.finish_turn(voice_trace, ok=True)
            return
        if act == "stitched_pending":
            self.voice_latency.finish_turn(voice_trace, ok=True)
            self.overlay.show_corner_toast("🔴 已保留前半句 · 继续聆听拼接中...", persistent=True)
            return
        if act == "ignore_empty":
            err = str(payload.get("asr_error") or "")
            self.voice_latency.finish_turn(voice_trace, ok=False, error=err or "empty_asr")
            if err:
                self.overlay.show_transient_toast("⚠ 语音识别失败", err[:72])
            else:
                self.overlay.show_corner_toast("🎤 未识别到有效语音", duration_ms=2600)
            return
        if act == "queued_async":
            drop_note = f"（已丢弃最早 {decision['dropped_oldest']} 段）" if decision.get("dropped_oldest") else ""
            self.overlay.show_corner_toast(
                f"📥 已异步暂存补充语音 ({decision['inbox_count']}段){drop_note} · 当前步骤完成后自动合并发送",
                duration_ms=3600,
            )
            return

        # Default: direct auto-submit (including stitched continuation)!
        self._submit_desktop_voice_turn(
            text=decision["text"],
            audios=decision["audios"],
            voice_trace=decision["trace"],
            stop_reason=decision["stop_reason"],
            stitched=bool(decision.get("stitched")),
        )

    def _persist_audio_blocks(self, blocks: list[dict[str, Any]]) -> None:
        try:
            new_cfg = patch_config_key(self.cfg, "voice.attention_blocks", blocks)
            save_config(self.config_path, new_cfg)
            self.cfg = new_cfg
        except Exception as e:
            print(f"[Voice] failed to persist attention_blocks: {e}", flush=True)

    def _ui_voiceprint_enroll(self, body: dict[str, Any]) -> dict[str, Any]:
        res = self.voice.enroll_voiceprint_live(
            max_sec=float(body.get("max_sec") or 4.0),
            label=str(body.get("label") or ""),
        )
        if res.get("ok") and isinstance(res.get("blocks"), list):
            self._persist_audio_blocks(res["blocks"])
        return res

    def _ui_voiceprint_test(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.voice.test_voiceprint_live(max_sec=float(body.get("max_sec") or 4.0))

    def _ui_voiceprint_clear(self, _body: dict[str, Any]) -> dict[str, Any]:
        res = self.voice.clear_voiceprint()
        if res.get("ok") and isinstance(res.get("blocks"), list):
            self._persist_audio_blocks(res["blocks"])
        return res

    def on_busy_changed(self, gen: int, text: str) -> None:
        if gen == self.req_gen:
            self.overlay.set_busy(text)

    def on_reboot_requested(self, code: int) -> None:
        self.exit_code = code
        self.overlay.set_busy("🔄 正在执行 233 自我重启，马上回来接续...")
        QTimer.singleShot(350, QApplication.quit)

    def on_command_submitted(self, text: str) -> None:
        self.mailbox.mark_human_active()
        self.summon_open = False
        self.av.set_summon_open(False)
        if self.voice.is_capturing():
            self.voice.cancel_capture()
        pending_audios = list(self._pending_palette_audios)
        self._pending_palette_audios = []
        self.catcher.deactivate_catcher()
        strokes = [list(s) for s in self.overlay.user_strokes]
        self.overlay.set_summon_active(False)
        if text.strip():
            self._record_input_history(text, had_strokes=bool(strokes))

        low = text.lower().strip()
        if low in ("/ui", "/config"):
            url = self.config_ui.open_in_browser()
            self.overlay.show_transient_toast("✓ 已在浏览器打开 Schema 配置台", f"{url.split('?')[0]} · 保存即热更新，闲置10分钟自动退出")
            return
        if low == "/toml":
            if os.name == "nt":
                try:
                    os.startfile(str(self.config_path))  # type: ignore[attr-defined]
                    self.overlay.show_transient_toast("✓ 已打开 skyboard.toml", "编辑并 Ctrl+S 保存后 1.5 秒内自动热更新")
                except Exception as e:
                    self.overlay.show_transient_toast(f"打开失败: {str(e)[:55]}", str(self.config_path))
            else:
                self.overlay.show_transient_toast("配置文件路径", str(self.config_path))
            return
        if low == "/status":
            st = self._runtime_stats()
            tm = st.get("telemetry") or {}
            gn = tm.get("gate_net") or {}
            unread = self.mailbox.unread_count()
            mail_s = f" · 📬 {unread}" if unread > 0 else ""
            self.overlay.show_transient_toast(
                f"{st['provider']}({st['model']}) · tok {st['last_prompt_tokens']/1000:.1f}k/{st['soft_limit_tokens']/1000:.0f}k · 缓{st['cache_hit_pct']}% · 压缩{st['compactions']}次{mail_s}",
                f"感知: {st['perception']} | 日志:{tm.get('events',0)}ev/{tm.get('feedback',0)}fb 门控更新:{gn.get('n_updates',0)}",
            )
            return
        if low.startswith("/set"):
            parts = text.split(None, 2)
            if len(parts) < 3:
                self.overlay.show_transient_toast("用法: /set <配置键> <值>", "例: /set hotkey.panic double_rshift 或 /set perception.proactive_probe true")
                return
            key, raw_val = parts[1].strip(), parts[2].strip()
            val = _parse_cli_value(raw_val)
            try:
                new_cfg = patch_config_key(self.cfg, key, val)
                save_config(self.config_path, new_cfg)
                self.apply_live_config(load_config(self.config_path), notify=False)
                self.overlay.show_transient_toast(f"✓ 已热更新 {key} = {val!r}", "已同步写入 skyboard.toml")
            except Exception as e:
                self.overlay.show_transient_toast(f"⚠ /set 失败: {str(e)[:60]}", "")
            return
        if low in ("/probe on", "/probe off"):
            en = low.endswith("on")
            try:
                new_cfg = patch_config_key(self.cfg, "perception.proactive_probe", en)
                save_config(self.config_path, new_cfg)
                self.apply_live_config(load_config(self.config_path), notify=False)
                self.overlay.show_transient_toast(
                    f"L1 静默主动探针已{'开启 ✓' if en else '关闭'}",
                    f"上限 {self.av.proactive_max_calls_per_hour} 次/小时 · NOOP 零记忆污染" if en else "仅在引导中/哨兵等待时触发",
                )
            except Exception as e:
                self.overlay.show_transient_toast(f"切换失败: {str(e)[:55]}", "")
            return
        if low == "/shot":
            out = self.out_dir / "cloak_check.png"
            bgr = grab_screen_bgr()
            cv2.imwrite(str(out), bgr)
            self._restore_prev_focus()
            self.overlay.show_transient_toast(f"✓ 隐身截屏已存: {out.name}", "完全不含浮窗与画笔")
            return
        if low in ("/quit", "/exit"):
            self.exit_code = 0
            QApplication.quit()
            return
        if low == "/reboot":
            self.tool_ctx.schedule_reboot_233(reason="manual /reboot", resume=False)
            return
        if low == "/new":
            self.req_gen += 1
            try:
                self.tts.cancel()
            except Exception:
                pass
            self.voice_coord.reset_all()
            self.voice.clear_continuation_window()
            self.av.disarm_watch()
            self.av.cancel_wait_sentinel()
            self.av.clear_deltas()
            self.script_rt.reset_mem()
            self.agent.reset_episode()
            self._last_banner_title = ""
            self._last_banner_detail = ""
            self.overlay.show_transient_toast("已开启全新对话 ✓", f"{self.overlay.summon_label} 说出新目标或圈画", clear_annotations=True)
            return
        if low == "/auto on":
            self.auto_watch = True
            self.av.auto_watch_enabled = True
            try:
                self._persist_config_patch({"perception.auto_watch": True, "general.auto_watch": True})
            except Exception:
                pass
            self.overlay.show_transient_toast("智能自动跟进已开启 ✓", "已写入配置 · 操作+非视频区画面变化后自动推进")
            return
        if low == "/auto off":
            self.auto_watch = False
            self.av.auto_watch_enabled = False
            self.av.disarm_watch()
            try:
                self._persist_config_patch({"perception.auto_watch": False, "general.auto_watch": False})
            except Exception:
                pass
            self.overlay.show_transient_toast("自动跟进已关闭", f"已写入配置 · 可随时 {self.overlay.summon_label} 推进")
            return
        if low == "/plugins":
            names = ", ".join(m.id for m in self.host.loaded) or "(无)"
            self.overlay.show_transient_toast(f"已加载插件 ({len(self.host.loaded)}): {names}", f"工具数: {len(self.host.tools)}")
            return
        if low.startswith("/provider"):
            parts = text.split(None, 1)
            if len(parts) < 2:
                provs = ", ".join((self.cfg.get("providers") or {}).keys())
                self.overlay.show_transient_toast(f"当前: {self.agent.provider_name}", f"可选: {provs}")
            else:
                try:
                    target_prov = parts[1].strip()
                    info = self.agent.switch_provider(target_prov)
                    try:
                        self._persist_config_patch({"general.default_provider": self.agent.provider_name})
                    except Exception:
                        pass
                    self.overlay.show_transient_toast(f"已切换并保存模型: {info}", f"{self.overlay.summon_label} 继续")
                except Exception as e:
                    self.overlay.show_transient_toast(f"切换失败: {str(e)[:50]}", "")
            return
        if low.startswith("/dsh"):
            raw_msg = text[4:].strip()
            target_sid = ""
            msg = raw_msg
            if raw_msg.startswith("@"):
                parts = raw_msg[1:].split(None, 1)
                target_sid = parts[0].strip() if parts else ""
                msg = parts[1].strip() if len(parts) > 1 else ""
            if not msg:
                bi = self.host.memory.bridge_info() if (self.host.memory and hasattr(self.host.memory, "bridge_info")) else {}
                tgt_hint = target_sid or bi.get("session_title") or bi.get("session_id") or "未绑定（先 /bind）"
                self.overlay.show_transient_toast(
                    "用法: /dsh [@设备名] <消息>",
                    f"目标: {tgt_hint}",
                )
                return
            if self.host.memory is None or not hasattr(self.host.memory, "send_to_dsh"):
                self.overlay.show_transient_toast("未启用记忆/DSH 联动插件", "")
                return
            self.overlay.set_busy(f"📡 正在发送给 {target_sid or '绑定的主控 DSH 会话'}...")

            def _bg_dsh():
                r = self.host.memory.send_to_dsh(msg, target_session=target_sid, mode="queue")
                if r.get("ok"):
                    self.sig.transient_toast.emit(f"✓ 已发给 {target_sid or '绑定的 DSH 会话'}", msg[:68])
                else:
                    self.sig.transient_toast.emit(f"发送失败: {str(r.get('error') or '')[:60]}", "请检查 /bind 与 dsh_bridge 配置")

            threading.Thread(target=_bg_dsh, daemon=True).start()
            return
        if low == "/steer" or low.startswith("/steer "):
            raw_msg = text[6:].strip()
            target_sid = ""
            msg = raw_msg
            if raw_msg.startswith("@"):
                parts = raw_msg[1:].split(None, 1)
                target_sid = parts[0].strip() if parts else ""
                msg = parts[1].strip() if len(parts) > 1 else ""
            if not msg:
                bi = self.host.memory.bridge_info() if (self.host.memory and hasattr(self.host.memory, "bridge_info")) else {}
                tgt_hint = target_sid or bi.get("session_title") or bi.get("session_id") or "未绑定（先 /bind）"
                self.overlay.show_transient_toast(
                    "用法: /steer [@设备名] <插话内容>",
                    f"目标: {tgt_hint}",
                )
                return
            if self.host.memory is None or not hasattr(self.host.memory, "send_to_dsh"):
                self.overlay.show_transient_toast("未启用记忆/DSH 联动插件", "")
                return
            self.overlay.set_busy(f"⚡ 正在向 {target_sid or '绑定 DSH 会话'} 插话...")

            def _bg_steer():
                r = self.host.memory.send_to_dsh(msg, target_session=target_sid, mode="steer")
                if r.get("ok"):
                    self.sig.transient_toast.emit(f"✓ 已插话至 {target_sid or '绑定 DSH 会话'}", msg[:68])
                else:
                    self.sig.transient_toast.emit(f"插话失败: {str(r.get('error') or '')[:60]}", "请检查 /bind 与 dsh_bridge 配置")

            threading.Thread(target=_bg_steer, daemon=True).start()
            return
        if low == "/subagent" or low.startswith("/subagent "):
            task = text[9:].strip()
            if not task:
                self.overlay.show_transient_toast("用法: /subagent <交给绑定会话子代理的任务>", "结果完成后自动送达邮箱")
                return
            if self.host.memory is None or not hasattr(self.host.memory, "spawn_dsh_subagent"):
                self.overlay.show_transient_toast("未启用记忆/DSH 联动插件", "")
                return
            self.overlay.set_busy("🚀 正在启动绑定 DSH 子代理...")

            def _bg_sub():
                r = self.host.memory.spawn_dsh_subagent(task, description=task[:28])
                if r.get("ok"):
                    cname = str(r.get("name") or r.get("childSessionId") or "")[:24]
                    self.sig.transient_toast.emit(f"✓ 已启动子代理: {cname}", "后台运行中，结果完成后自动送达邮箱")
                else:
                    self.sig.transient_toast.emit(f"启动子代理失败: {str(r.get('error') or '')[:60]}", "请检查 /bind 与 dsh_bridge 配置")

            threading.Thread(target=_bg_sub, daemon=True).start()
            return
        if low == "/sessions" or low.startswith("/sessions "):
            q = text[9:].strip()
            if self.host.memory is None or not hasattr(self.host.memory, "list_dsh_sessions"):
                self.overlay.show_transient_toast("未启用记忆/DSH 联动插件", "")
                return
            self.overlay.set_busy("🔍 正在获取活跃 DSH 会话...")

            def _bg_sessions():
                r = self.host.memory.list_dsh_sessions(query=q, limit=12)
                if not r.get("ok", True):
                    self.sig.transient_toast.emit(f"获取会话失败: {str(r.get('error') or '')[:60]}", "")
                    return
                items = list(r.get("sessions") or r.get("items") or [])
                if not q:
                    self._dsh_sessions_cache = (time.monotonic(), items)
                if not items:
                    self.sig.transient_toast.emit("未找到匹配的活跃 DSH 会话", q[:50])
                    return
                cur_sid = str((self.cfg.get("dsh_bridge") or {}).get("session_id") or "")
                lines: list[str] = []
                for s in items[:10]:
                    sid = str(s.get("sessionId") or s.get("id") or "")
                    title = str(s.get("title") or "(无标题)").strip()
                    ws = str(s.get("workspaceTitle") or s.get("cwd") or s.get("workspacePath") or "").strip()
                    ws_short = Path(ws).name if ("/" in ws or "\\" in ws) else ws[:16]
                    dot = "● 运行中" if s.get("running") else "○ 空闲"
                    mark = " [已绑定]" if sid == cur_sid else ""
                    ws_tag = f" · {ws_short}" if ws_short else ""
                    lines.append(f"{dot}  `{sid[:12]}`  {title[:36]}{ws_tag}{mark}")
                lines.append("\n输入 `/bind <id>` 可切换绑定会话")
                head = f"DSH 活跃会话 ({len(items)})" + (f" · 筛选: {q}" if q else "")
                self.sig.peer_present.emit([], head, "\n".join(lines), False)

            threading.Thread(target=_bg_sessions, daemon=True).start()
            return
        if low == "/peers" or low.startswith("/peers "):
            grp = text[6:].strip()
            if self.host.memory is None or not hasattr(self.host.memory, "list_dsh_peers"):
                self.overlay.show_transient_toast("未启用记忆/DSH 联动插件", "")
                return
            self.overlay.set_busy("🔍 正在查询在线设备...")

            def _bg_peers():
                r = self.host.memory.list_dsh_peers(group=grp)
                if not r.get("ok", True):
                    self.sig.transient_toast.emit(f"获取设备失败: {str(r.get('error') or '')[:60]}", "")
                    return
                items = list(r.get("peers") or r.get("mailboxes") or [])
                if not grp:
                    self._dsh_peers_cache = (time.monotonic(), items)
                if not items:
                    self.sig.transient_toast.emit("暂无已注册设备", grp[:40])
                    return
                self_id = str(r.get("selfMailboxId") or self.mailbox.mailbox_id())
                active_id = str(r.get("activeMailboxId") or "")
                lines: list[str] = []
                for m in items[:12]:
                    mid = str(m.get("mailboxId") or "")
                    dot = "● 在线" if m.get("online") else "○ 离线"
                    flags: list[str] = []
                    if m.get("isSelf") or mid == self_id:
                        flags.append("本机")
                    if active_id and mid == active_id:
                        flags.append("活跃")
                    parts = [f"{dot}  `{mid}`" + (f" ({'·'.join(flags)})" if flags else "")]
                    bsid = str(m.get("boundSessionId") or "").strip()
                    if bsid:
                        parts.append(f"会话 `{bsid[:10]}`")
                    act = str(m.get("lastHumanActiveAt") or m.get("lastSeenAt") or "").strip()
                    if act:
                        try:
                            from datetime import datetime as _dt

                            dt_local = _dt.fromisoformat(act.replace("Z", "+00:00")).astimezone()
                            parts.append(dt_local.strftime("%H:%M") if dt_local.strftime("%Y-%m-%d") == time.strftime("%Y-%m-%d") else dt_local.strftime("%m-%d"))
                        except Exception:
                            if len(act) >= 16:
                                parts.append(act[11:16] if act[:10] == time.strftime("%Y-%m-%d") else act[5:10])
                    unread = int(m.get("unreadCount") or 0)
                    if unread > 0:
                        parts.append(f"未读 {unread}")
                    lines.append(" · ".join(parts))
                lines.append("\n输入 `/dsh @<设备名> <消息>` 可向其它设备传话")
                head = f"在线设备 ({sum(1 for x in items if x.get('online'))}/{len(items)})" + (f" · {grp}" if grp else "")
                self.sig.peer_present.emit([], head, "\n".join(lines), False)

            threading.Thread(target=_bg_peers, daemon=True).start()
            return
        if low == "/mail" or low.startswith("/mail "):
            self._handle_slash_mail(text[5:].strip())
            return
        if low.startswith("/bind"):
            arg = text[5:].strip()
            if self.host.memory is None or not hasattr(self.host.memory, "bridge_info"):
                self.overlay.show_transient_toast("未启用记忆/DSH 联动插件", "")
                return
            if not arg:
                bi = self.host.memory.bridge_info()
                st_txt = f"已绑定: {bi.get('session_title') or '(无标题)'} ({bi.get('session_id')})" if bi.get("session_id") else "当前未绑定 DSH 会话"
                self.overlay.show_transient_toast(st_txt, f"总线: {bi.get('bus_url') or '未配置'} · 用法: /bind <session_id>")
                return
            title_found = ""
            for s in self._dsh_sessions_cache[1]:
                if str(s.get("sessionId") or s.get("id") or "") == arg:
                    title_found = str(s.get("title") or "")
                    break
            res = self._peer_handle_bind({"session_id": arg, "session_title": title_found, "enabled": True})
            if res.get("ok"):
                self.overlay.show_transient_toast(f"✓ 已绑定 DSH 会话: {title_found or arg[:16]}", f"ID: {arg} · 现在可用 /dsh 实时通信")
            else:
                self.overlay.show_transient_toast(f"绑定失败: {str(res.get('error') or '')[:60]}", "")
            return
        if low == "/audio" or low.startswith("/audio "):
            arg = text[6:].strip()
            parts = arg.split(None, 1) if arg else []
            sub = parts[0].lower() if parts else "status"
            val = parts[1].strip() if len(parts) > 1 else ""
            if sub in ("status", "list"):
                res = self.manage_audio_config(action="status")
                act = res.get("active") or {}
                out_lines = [f"  [{d['id']}] {d['name']}" for d in (res.get("outputs") or [])[:12]]
                in_lines = [f"  [{d['id']}] {d['name']}" for d in (res.get("inputs") or [])[:12]]
                detail = (
                    f"输出: `{act.get('output_device')}` (音量 {act.get('output_volume')})\n"
                    f"输入: `{act.get('input_device')}` · 语音监听: `{act.get('voice_active_device')}`\n"
                    f"回环: `{act.get('loopback_device')}` (实际 `{act.get('loopback_active_device') or '未就绪'}`)\n"
                    f"\n输出设备:\n" + ("\n".join(out_lines) or "  (无)") +
                    f"\n\n输入设备:\n" + ("\n".join(in_lines) or "  (无)") +
                    "\n\n用法: `/audio out <设备>` · `/audio in <设备>` · `/audio loopback <设备>` · `/audio vol 1.0` · `/audio test [设备]`"
                )
                self._last_banner_title = "🔊 音频输入/输出/回环路由"
                self._last_banner_detail = detail
                self.overlay.set_present([], self._last_banner_title, detail, transient=False)
                return
            if sub == "test":
                self.overlay.set_busy(f"🔊 正在向 {val or '默认输出'} 播放测试音...")

                def _bg_test():
                    r = self.manage_audio_config(action="test_output", device=val, tone_only=True)
                    if r.get("ok"):
                        self.sig.transient_toast.emit(f"✓ 试音完成 ({r.get('device') or 'default'})", "")
                    else:
                        self.sig.transient_toast.emit(f"⚠ 试音失败: {str(r.get('error') or '')[:60]}", "")

                threading.Thread(target=_bg_test, daemon=True).start()
                return
            kwargs: dict[str, Any] = {"action": "set", "persist": True}
            if sub in ("out", "output"):
                kwargs["output_device"] = val or "default"
            elif sub in ("in", "input", "mic"):
                kwargs["input_device"] = val or "default"
            elif sub in ("voice_in", "voice"):
                kwargs["voice_input_device"] = val or "default"
            elif sub in ("loopback", "lb"):
                kwargs["loopback_device"] = val or "default"
            elif sub in ("vol", "volume"):
                try:
                    kwargs["output_volume"] = float(val)
                except Exception:
                    self.overlay.show_transient_toast("用法: /audio vol <0.0..2.0>", "")
                    return
            else:
                self.overlay.show_transient_toast("用法: /audio [status|out|in|voice_in|loopback|vol|test] <值>", "")
                return
            res = self.manage_audio_config(**kwargs)
            if res.get("ok"):
                self.overlay.show_transient_toast("✓ 音频路由已热切换", str(res.get("changed")))
            else:
                self.overlay.show_transient_toast(f"⚠ 切换失败: {str(res.get('error') or '')[:64]}", "")
            return
        if low == "/voice" or low.startswith("/voice "):
            st = self.voice.status()
            sm = self.voice_latency.summarize(limit=15)
            lines = [
                f"麦: `{st.get('active_input_device_name') or st.get('input_device')}` · 动态 VAD: `{'开' if st.get('dynamic_vad') else '关'}`",
                f"实时底噪 RMS: `{st.get('noise_floor_rms', 0):.5f}` · 当前动态阈值: `{st.get('effective_vad_threshold', 0):.5f}` · 静音等待: `{st.get('silence_debounce_sec')}s`",
            ]
            if sm["count"] == 0:
                lines.append("\n尚无语音瀑布记录（落盘路径：`state/voice_latency.jsonl`），正常说话几句后再看 `/voice stats`。")
            else:
                m = sm["metrics"]
                lines.append(f"\n最近 {sm['count']} 轮语音全链路耗时（均值 / P90）：")
                for key, label in (
                    ("eot_wait_ms", "尾静音等待"),
                    ("asr_ms", "ASR 转写"),
                    ("screen_prep_ms", "截屏前处理"),
                    ("llm_total_ms", "LLM 推理"),
                    ("tts_synth_ms", "TTS 合成"),
                    ("first_visual_ms", "闭嘴→首画"),
                    ("first_audio_ms", "闭嘴→首声(TTFA)"),
                ):
                    row = m.get(key) or {}
                    if row:
                        lines.append(f"  - {label}: `{row['avg']}ms` / P90 `{row['p90']}ms` (n={row['n']})")
                lines.append(
                    f"\n平均底噪 RMS: `{sm['avg_noise_floor_rms']:.5f}` · 平均人声峰值: `{sm['avg_rms_max']:.5f}`"
                )
            self._last_banner_title = f"📊 语音全链路瀑布统计（最近 {sm['count']} 轮）"
            self._last_banner_detail = "\n".join(lines)
            self.overlay.set_present([], self._last_banner_title, self._last_banner_detail, transient=False)
            return
        if low.startswith("/wake"):
            arg = text[5:].strip().lower()
            if arg in ("on", "true", "1"):
                blocks = self.voice.set_wake_enabled(True)
                self._persist_audio_blocks(blocks)
                st = self.voice.status()
                self.overlay.show_transient_toast(
                    f"✓ 唤醒词积木已开启 ({', '.join(st.get('wake_phrases') or [])})",
                    f"KWS:{'就绪' if st.get('kws_ready') else (st.get('kws_error') or '未加载')} · 声纹门:{'开' if st.get('voiceprint_gate_enabled') else '关'}",
                )
            elif arg in ("off", "false", "0"):
                blocks = self.voice.set_wake_enabled(False)
                self._persist_audio_blocks(blocks)
                self.overlay.show_transient_toast("✓ 唤醒词积木已关闭", "后台麦克风已停止（0% CPU），仍可用快捷键和麦克风按钮")
            else:
                st = self.voice.status()
                vp = st.get("voiceprint") or {}
                self.overlay.show_transient_toast(
                    f"语音积木 · 唤醒:{'开' if st.get('wake_enabled') else '关'} ({', '.join(st.get('wake_phrases') or [])})",
                    f"防抖:{st.get('silence_debounce_sec')}s · 声纹:{vp.get('sample_count',0)}/{vp.get('recommended_samples',3)} · 快捷键:{self.overlay.voice_label}",
                )
            return
        if low.startswith("/voiceprint"):
            arg = text[len("/voiceprint"):].strip().lower()
            if arg == "enroll":
                self.overlay.set_busy("🎙 请在 4 秒内清晰念出唤醒词（录入声纹）...")
                def _bg_enroll():
                    r = self._ui_voiceprint_enroll({"max_sec": 4.0})
                    if r.get("ok"):
                        self.sig.transient_toast.emit(
                            f"✓ 声纹录入 {r.get('sample_count')}/{r.get('recommended_samples')}（一致性 {int((r.get('consistency') or 1)*100)}%）",
                            "录满 3 遍后声纹门自动开启" if not r.get("ready") else "声纹门已自动开启，可用 /voiceprint test 现场测试",
                        )
                    else:
                        self.sig.transient_toast.emit("⚠ 声纹录入失败", str(r.get("error") or "")[:72])
                threading.Thread(target=_bg_enroll, daemon=True).start()
            elif arg == "test":
                self.overlay.set_busy("🔍 请念一句唤醒词测试声纹...")
                def _bg_test():
                    r = self._ui_voiceprint_test({"max_sec": 4.0})
                    if r.get("ok"):
                        tag = "✓ 声纹通过" if r.get("passed") else "✕ 声纹未通过"
                        self.sig.transient_toast.emit(f"{tag} ({r.get('score')} / 阈值 {r.get('threshold')})", f"时长 {r.get('duration_sec')}s")
                    else:
                        self.sig.transient_toast.emit("⚠ 声纹测试失败", str(r.get("error") or "")[:72])
                threading.Thread(target=_bg_test, daemon=True).start()
            elif arg == "clear":
                self._ui_voiceprint_clear({})
                self.overlay.show_transient_toast("✓ 已清空声纹模板", "声纹门已自动关闭")
            else:
                st = self.voice.status()
                vp = st.get("voiceprint") or {}
                self.overlay.show_transient_toast(
                    f"声纹状态: 已录 {vp.get('sample_count',0)}/{vp.get('recommended_samples',3)} 遍 · 声纹门{'开' if st.get('voiceprint_gate_enabled') else '关'}",
                    "用法: /voiceprint enroll | test | clear，或打开 /ui 在「语音积木与声纹」可视化录入",
                )
            return
        if low.startswith("/handoff"):
            note = text[len("/handoff"):].strip()
            if self.host.memory is None:
                self.overlay.show_transient_toast("未启用记忆/DSH插件", "")
                return
            self.overlay.set_busy("正在同步摘要到 DSH session-bus...")
            def _bg():
                r = self.host.memory.push_to_dsh(self.agent.build_handoff_summary(), note=note)
                if r.get("ok"):
                    self.sig.transient_toast.emit("✓ 已同步摘要至 DSH session-bus", "远程主会话可随时接续")
                else:
                    self.sig.transient_toast.emit(f"同步失败: {r.get('error','')[:55]}", "")
            threading.Thread(target=_bg, daemon=True).start()
            return

        # Restore focus briefly & grab fresh clean desktop (reflects any user ops during Summon mode!)
        self._restore_prev_focus()
        time.sleep(0.06)
        cur_hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else self.prev_hwnd
        cur_title = win32gui.GetWindowText(cur_hwnd) if cur_hwnd else self.prev_title
        bgr = grab_screen_bgr()
        recent_bundle = self.av.drain_recent_bundle("manual_context", max_age_sec=0.0)
        delta_tl = recent_bundle.timeline_text if recent_bundle else ""
        sb_sheets = recent_bundle.storyboards if recent_bundle else []
        stroke_boxes = stroke_bounding_boxes(strokes)
        # Implicit supervision: manual summon shortly after a DROP/HOLD -> FALSE_NEGATIVE + user sketch bbox as spatial attention GT!
        self.telemetry.record_manual_summon_feedback(stroke_boxes=stroke_boxes, user_text=text)

        if not text and not strokes and not pending_audios:
            self._start_turn("manual_next", "", bgr, cur_hwnd, cur_title, [], delta_timeline=delta_tl, storyboards=sb_sheets)
        else:
            ev = "steer" if self.agent.step_count > 0 else "prompt"
            eff_text = text or ("（用户通过原生语音提问，请直接听取附带音频并回应）" if pending_audios else "")
            self._start_turn(
                ev,
                eff_text,
                bgr,
                cur_hwnd,
                cur_title,
                strokes,
                delta_timeline=delta_tl,
                storyboards=sb_sheets,
                user_audios=pending_audios,
                voice_origin=bool(pending_audios),
            )

    def _handle_slash_mail(self, arg: str) -> None:
        raw = (arg or "").strip()
        low = raw.lower()
        today = time.strftime("%Y-%m-%d")

        def _short_ts(ts_val: str) -> str:
            if ts_val.startswith(today) and len(ts_val) >= 16:
                return ts_val[11:16]
            return ts_val[5:10] if len(ts_val) >= 10 else ""

        if low == "ack" or low.startswith("ack "):
            target_id = raw[3:].strip()
            if target_id:
                res = self.mailbox.ack_messages(mail_ids=[target_id], sync_remote_ack=True)
            else:
                res = self.mailbox.ack_messages(all_messages=True, sync_remote_ack=True)
            cnt = int(res.get("acked_count") or 0)
            if res.get("not_found"):
                self.overlay.show_transient_toast(f"未找到邮件: {target_id[:20]}", "")
            elif cnt > 0:
                self.overlay.show_transient_toast(f"✓ 已标记 {cnt} 封邮件已读", "")
            else:
                self.overlay.show_transient_toast("📬 邮箱已是最新，无未读邮件", "")
            return

        if low.startswith("read "):
            mid = raw[5:].strip()
            res = self.mailbox.read_message(mid, mark_read=True, sync_remote_ack=True)
            if not res.get("ok"):
                self.overlay.show_transient_toast(f"读取失败: {str(res.get('error') or '')[:60]}", "")
                return
            mail = res["mail"]
            snd = sender_display(mail)
            subj = str(mail.get("subject") or "").strip()
            origin = "子代理" if mail.get("originKind") == "subagent" else "会话"
            sid_short = short_mail_id(mail["id"])
            head = f"📬 {snd} ({origin})" + (f" · {subj}" if subj else "")
            meta_parts: list[str] = [f"ID: `{sid_short}`", f"时间: {mail.get('ts', '')[:19]}"]
            if mail.get("fromWorkspace"):
                meta_parts.append(f"工作区: {Path(str(mail['fromWorkspace'])).name}")
            if mail.get("parentSessionId"):
                meta_parts.append(f"父会话: `{str(mail['parentSessionId'])[:10]}`")
            body = str(mail.get("text") or "").strip() or "(空正文)"
            footer = f"\n\n---\n{' · '.join(meta_parts)}\n回信: `/mail reply {sid_short} <内容>`"
            detail = body + footer
            self._last_banner_title = head
            self._last_banner_detail = detail
            self.overlay.set_present([], head, detail, transient=False)
            return

        if low == "reply" or low.startswith("reply "):
            parts = raw[5:].strip().split(None, 1)
            if len(parts) < 2:
                self.overlay.show_transient_toast("用法: /mail reply <mail_id> <回信内容>", "自动原路回信给原会话或子代理")
                return
            if self.host.memory is None or not hasattr(self.host.memory, "reply_to_mail"):
                self.overlay.show_transient_toast("未启用记忆/DSH 联动插件", "")
                return
            mid, msg = parts[0].strip(), parts[1].strip()
            self.overlay.set_busy("📮 正在原路回信...")

            def _bg_reply():
                r = self.host.memory.reply_to_mail(mid, msg, mode="queue", target="sender", mailbox=self.mailbox)
                if r.get("ok"):
                    dest = str(r.get("routed_to") or "")[:16]
                    self.sig.transient_toast.emit(f"✓ 已原路回信至 {dest}", msg[:64])
                else:
                    self.sig.transient_toast.emit(f"回信失败: {str(r.get('error') or '')[:60]}", "")

            threading.Thread(target=_bg_reply, daemon=True).start()
            return

        # `/mail` (unread) or `/mail all` (recent)
        show_all = low == "all" or low.startswith("all ")
        items = self.mailbox.list_messages(unread_only=not show_all, limit=12)
        if not items:
            empty_msg = "📬 邮箱为空" if show_all else "📬 暂无未读邮件（输入 /mail all 查看历史）"
            self.overlay.show_transient_toast(empty_msg, "")
            return
        lines: list[str] = []
        for m in items[:10]:
            dot = "●" if not m.get("read") else "○"
            short_id = short_mail_id(m["id"])
            snd = sender_display(m)
            ts_s = _short_ts(str(m.get("ts") or ""))
            prev = mail_preview(m, 56)
            lines.append(f"{dot} `{short_id}`  **{snd}** ({ts_s}) — {prev}")
        lines.append("\n`/mail read <id>` 读全文 · `/mail reply <id> <内容>` 回信 · `/mail ack` 全标已读")
        unread = self.mailbox.unread_count()
        head = f"📬 邮箱（最近 {len(items)} 封，未读 {unread}）" if show_all else f"📬 未读邮件 ({unread})"
        detail = "\n".join(lines)
        self._last_banner_title = head
        self._last_banner_detail = detail
        self.overlay.set_present([], head, detail, transient=False)

    def _on_av_gate_fire(self, bundle: DeltaBundle) -> None:
        routing = self.direct.event_routing_mode()
        no_fast_brain = isinstance(self.agent.provider, NullProvider)
        if routing in ("direct", "both") or no_fast_brain:
            self.direct.record_event(bundle)
        if routing in ("fast_brain", "both") and not no_fast_brain:
            self.sig.gate_fired.emit(bundle)

    def _direct_present_overlay(self, directive: OverlayDirective) -> None:
        if directive.clipboard_text:
            try:
                set_clipboard_text(directive.clipboard_text)
            except Exception:
                pass
        self.sig.peer_present.emit(
            list(directive.annotations or []),
            str(directive.top_toast or ""),
            str(directive.detail_line or ""),
            bool(directive.transient),
        )

    def _direct_refresh_frame(self) -> None:
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        bgr = grab_screen_bgr()
        self.tool_ctx.set_frame(bgr, hwnd)

    def _peer_get_events(
        self,
        drain: bool,
        limit: int,
        include_images: bool,
        wait_sec: float,
        after_seq: int,
    ) -> dict[str, Any]:
        return self.direct.get_events(
            drain=drain,
            limit=limit,
            include_images=include_images,
            wait_sec=wait_sec,
            after_seq=after_seq,
        )

    def _peer_get_camera(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.direct.direct_tools_mode() == "off":
            return {
                "ok": False,
                "error": "Direct camera access is disabled (peer_link.direct_tools='off')",
                "_http_status": 403,
            }
        return self.camera.capture_frame(
            index=params.get("index"),
            width=params.get("width"),
            height=params.get("height"),
            warmup_frames=int(params.get("warmup_frames", 2)),
            quality=int(params.get("quality", 82)),
            max_size=int(params.get("max_size", 1280)),
        )

    def _peer_handle_speak(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.direct.call_tool("speak", dict(body or {}), {"refresh_frame": False})

    def _peer_handle_listen(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.direct.call_tool("listen", dict(body or {}), {"refresh_frame": False})

    def on_auto_advance(self) -> None:
        if self.direct.event_routing_mode() == "direct" or isinstance(self.agent.provider, NullProvider):
            return
        if not self.auto_watch or self.summon_open or self.agent.step_count == 0:
            return
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
        bgr = grab_screen_bgr()
        self._start_turn("auto_advance", "", bgr, hwnd, title, [])

    def on_gate_fired(self, bundle: DeltaBundle) -> None:
        if self.direct.event_routing_mode() == "direct" or isinstance(self.agent.provider, NullProvider):
            return
        if self.summon_open:
            return
        reason = bundle.trigger_reason
        if reason == "auto_advance" and (not self.auto_watch or self.agent.step_count == 0):
            return
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else bundle.hwnd
        title = win32gui.GetWindowText(hwnd) if hwnd else bundle.window_title
        bgr = grab_screen_bgr()
        print(
            f"[Gate->Reactor] reason={reason} events={len(bundle.events)} storyboards={len(bundle.storyboards)}",
            flush=True,
        )
        self._start_turn(
            reason,
            "",
            bgr,
            hwnd,
            title,
            [],
            delta_timeline=bundle.timeline_text,
            storyboard_b64=bundle.storyboard_b64,
            storyboards=bundle.storyboards,
            silent_busy=(reason == "proactive_probe"),
            source_event_id=bundle.event_id,
        )

    def _start_turn(
        self,
        event_type: str,
        user_text: str,
        bgr: np.ndarray,
        hwnd: int,
        title: str,
        user_strokes: list[list[tuple[float, float]]],
        *,
        delta_timeline: str = "",
        storyboard_b64: str = "",
        storyboards: list[dict[str, str]] | None = None,
        silent_busy: bool = False,
        source_event_id: str = "",
        user_audios: list[dict[str, str]] | None = None,
        voice_origin: bool = False,
        voice_trace: dict[str, Any] | None = None,
        voice_stop_reason: str = "",
    ) -> None:
        self.req_gen += 1
        gen = self.req_gen
        self.voice_coord.mark_turn_started(
            gen,
            voice_origin=voice_origin,
            text=user_text,
            audios=user_audios,
            stop_reason=voice_stop_reason,
        )
        self.voice_latency.bind_active_turn(gen, voice_trace)
        self.av.disarm_watch()
        self.av.set_reactor_busy(True)
        if not silent_busy:
            self.overlay.set_busy(f"⏳ {self.agent.provider_name} 正在看屏思考...")

        def worker():
            try:
                t_prep0 = time.perf_counter()
                self.tool_ctx.set_frame(bgr, hwnd)
                win_rect = get_window_norm_rect(hwnd)
                auto_uia = bool((self.cfg.get("general") or {}).get("auto_inject_uia", False))
                uia = self.cua.get_foreground_uia_compact(hwnd) if (auto_uia and self.cua.ready) else []
                img_b64, _ = encode_model_frame(bgr, active_rect=win_rect, user_strokes=user_strokes)
                stroke_boxes = stroke_bounding_boxes(user_strokes)
                screen_prep_ms = int((time.perf_counter() - t_prep0) * 1000)

                def _refresh():
                    nb = grab_screen_bgr()
                    nh = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
                    nt = win32gui.GetWindowText(nh) if nh else ""
                    self.tool_ctx.set_frame(nb, nh)
                    nr = get_window_norm_rect(nh)
                    nu = self.cua.get_foreground_uia_compact(nh) if (auto_uia and self.cua.ready) else []
                    nb64, _ = encode_model_frame(nb, active_rect=nr)
                    return nb64, nt, nr, nu

                vc_now = self.cfg.get("voice") or {}
                sm = str(vc_now.get("speak_mode") or "auto").strip().lower()
                src_tag = "语音输入" if voice_origin else "文字/画面触发"
                if sm == "off":
                    v_hint = f"[语音策略] speak_mode=off（当前静音，除非用户明确要求朗读否则不要调用 speak；来源={src_tag}）"
                elif sm == "always":
                    v_hint = (
                        f"[语音策略] speak_mode=always（允许并鼓励简洁口语回应，可主动调用 speak；"
                        f"speak 已开启分句流式异步播报不阻塞卡片，口播保持 1~2 句约 30~60 字自然说完重点，长细节放文字卡片；来源={src_tag}）"
                    )
                else:
                    v_hint = (
                        f"[语音策略] speak_mode=auto（允许出声：你可根据场景自主决定是否调用 speak 简短开口回应，"
                        f"speak 已开启分句流式异步播报不阻塞卡片，口播保持 1~2 句约 30~60 字说清重点，长细节留给文字卡片；来源={src_tag}）"
                    )

                if gen != self.req_gen:
                    return
                with self._agent_lock:
                    if gen != self.req_gen:
                        return
                    res = self.agent.run_turn(
                        event_type=event_type,
                        user_text=user_text,
                        image_b64=img_b64,
                        active_window=title,
                        active_win_rect=win_rect,
                        screen_size=get_screen_size(),
                        uia_controls=uia,
                        av_summary=self.av.snapshot_summary(),
                        user_stroke_boxes=stroke_boxes,
                        delta_timeline=delta_timeline,
                        storyboard_b64=storyboard_b64,
                        storyboards=storyboards,
                        user_audios=user_audios,
                        voice_hint=v_hint,
                        tool_ctx=self.tool_ctx,
                        on_status=None if silent_busy else (lambda s: self.sig.busy_changed.emit(gen, s)),
                        refresh_screen_cb=_refresh,
                        cancel_check=lambda g=gen: g != self.req_gen,
                    )
                if res.get("cancelled") or gen != self.req_gen:
                    return
                res["_source_event_id"] = source_event_id
                res["_event_type"] = event_type
                res["_user_text"] = user_text
                res["_voice_origin"] = bool(voice_origin)
                res["_voice_trace"] = voice_trace
                res["_screen_prep_ms"] = screen_prep_ms
                self.sig.step_done.emit(gen, res)
            except Exception as e:
                if voice_trace is not None:
                    self.voice_latency.finish_turn(
                        voice_trace,
                        provider=self.agent.provider_name,
                        model=self.agent.provider.model,
                        ok=False,
                        error=str(e),
                    )
                if not silent_busy:
                    self.sig.step_error.emit(gen, str(e), user_text)
                else:
                    print(f"[ProbeError] {e}", flush=True)
                    self.sig.step_done.emit(
                        gen,
                        {"noop": True, "_source_event_id": source_event_id, "_event_type": event_type, "latency_ms": 0},
                    )
            finally:
                self.av.set_reactor_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def on_step_done(self, gen: int, res: dict[str, Any]) -> None:
        if gen != self.req_gen:
            return
        queued_voice = self.voice_coord.on_turn_finished(gen, daemon_capturing=self.voice.is_capturing())
        src_ev = str(res.get("_source_event_id") or "")
        ev_type = str(res.get("_event_type") or "")
        if res.get("noop"):
            self.telemetry.record_llm_outcome(src_ev, outcome="NOOP", reason=ev_type, latency_ms=int(res.get("latency_ms") or 0))
            print(f"[Probe] NOOP ({res.get('latency_ms', 0)}ms, 0 memory mutation)", flush=True)
            if queued_voice is not None:
                QTimer.singleShot(
                    40,
                    lambda q=queued_voice: self._submit_desktop_voice_turn(
                        text=q["text"],
                        audios=q["audios"],
                        voice_trace=q["trace"],
                        inbox_count=q["count"],
                    ),
                )
            return
        ov: OverlayDirective = res["overlay"]
        self.telemetry.record_llm_outcome(src_ev, outcome=ov.status, reason=ev_type, latency_ms=int(res.get("latency_ms") or 0))
        ms = int(res.get("latency_ms") or 0)
        usage = res.get("usage") or {}
        cache_tag = f"·缓{usage.get('cached',0)}" if usage.get("cached") else ""
        detail = ov.detail_line
        if ov.clipboard_text.strip():
            set_clipboard_text(ov.clipboard_text.strip())
            ch = f"📋已复制: {ov.clipboard_text.strip()}"
            detail = f"{ch} · {detail}" if detail else ch

        if ov.status == "guiding" and self.auto_watch:
            hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
            title = win32gui.GetWindowText(hwnd) if hwnd else ""
            self.av.arm_watch(hwnd, title)
            sub = f"👀 自动跟进 · {detail}" if detail else "👀 操作后自动下一步"
        else:
            self.av.disarm_watch()
            sub = detail

        banner = f"{ms/1000:.1f}s{cache_tag} · {ov.top_toast}"
        self._last_banner_title = banner
        self._last_banner_detail = sub
        self._record_reply_history(
            user_text=str(res.get("_user_text") or ""),
            reply=ov.top_toast,
            detail=detail,
        )
        print(
            f"[Turn #{res.get('step')}] {ms}ms tok={usage.get('prompt',0)}(c={usage.get('cached',0)})/{usage.get('output',0)} "
            f"st={ov.status} ann={len(ov.annotations)} toast={ov.top_toast!r}",
            flush=True,
        )
        self.voice.note_reply_finished()
        sm_done = str((self.cfg.get("voice") or {}).get("speak_mode") or "auto").strip().lower()
        already_spoke = "speak" in (res.get("tools_used") or [])
        v_trace = res.get("_voice_trace")
        post_turn_tts = bool(res.get("_voice_origin") and sm_done == "always" and not already_spoke and ov.top_toast.strip())
        if post_turn_tts:
            say_txt = ov.top_toast.strip()
            def _bg_speak():
                self.voice.set_tts_speaking(True)
                try:
                    self.tts.speak(say_txt, wait=True)
                finally:
                    self.voice.set_tts_speaking(False, cooldown_sec=0.6)
                    if v_trace is not None:
                        self.voice_latency.finish_turn(
                            v_trace,
                            provider=str(res.get("provider") or ""),
                            model=str(res.get("model") or ""),
                            screen_prep_ms=int(res.get("_screen_prep_ms") or 0),
                            llm_total_ms=ms,
                            rounds=int(res.get("rounds") or 0),
                            round_timings=list(res.get("round_timings") or []),
                            tools_used=list(res.get("tools_used") or []),
                            ok=True,
                        )
            threading.Thread(target=_bg_speak, name="skyboard-voice-reply-tts", daemon=True).start()
        elif v_trace is not None:
            self.voice_latency.finish_turn(
                v_trace,
                provider=str(res.get("provider") or ""),
                model=str(res.get("model") or ""),
                screen_prep_ms=int(res.get("_screen_prep_ms") or 0),
                llm_total_ms=ms,
                rounds=int(res.get("rounds") or 0),
                round_timings=list(res.get("round_timings") or []),
                tools_used=list(res.get("tools_used") or []),
                ok=True,
            )
        linger_sec = float((self.cfg.get("general") or {}).get("reply_linger_sec", 0) or 0)
        if linger_sec > 0:
            self.overlay.set_present(ov.annotations, banner, sub, transient=True, fade_sec=linger_sec)
        else:
            self.overlay.set_present(ov.annotations, banner, sub, transient=False)
        if queued_voice is not None:
            QTimer.singleShot(
                40,
                lambda q=queued_voice: self._submit_desktop_voice_turn(
                    text=q["text"],
                    audios=q["audios"],
                    voice_trace=q["trace"],
                    inbox_count=q["count"],
                ),
            )

    def _format_error_banner(self, err: str) -> tuple[str, str]:
        raw = (err or "").strip()
        head = raw
        detail = ""
        # Extract readable message from "<provider> HTTP <code>: {json}" API errors
        brace_idx = raw.find("{")
        if brace_idx > 0:
            prefix = raw[:brace_idx].strip().rstrip(":")
            json_part = raw[brace_idx:]
            try:
                obj = json.loads(json_part)
                eobj = obj.get("error") if isinstance(obj, dict) else None
                if isinstance(eobj, dict):
                    msg = str(eobj.get("message") or "").strip()
                    status = str(eobj.get("status") or eobj.get("code") or "").strip()
                    head = f"⚠ 调用出错 · {prefix}" + (f" ({status})" if status and status not in prefix else "")
                    detail = msg or raw[brace_idx:].strip()
                elif isinstance(obj, dict) and obj.get("message"):
                    head = f"⚠ 调用出错 · {prefix}"
                    detail = str(obj.get("message")).strip()
            except Exception:
                pass
        if not detail:
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            first = lines[0] if lines else "未知错误"
            head = f"⚠ 调用出错 · {first[:110]}"
            rest = "\n".join(lines[1:]) if len(lines) > 1 else (first[110:] if len(first) > 110 else "")
            detail = rest.strip()
        hint = f"按 {self.overlay.summon_label} 重试 / ↓ 查历史复制 / {self.overlay.panic_label} 清屏"
        full_detail = f"{detail[:2000]}\n{hint}" if detail else hint
        return head[:200], full_detail

    def on_step_error(self, gen: int, err: str, user_text: str = "") -> None:
        if gen != self.req_gen:
            return
        queued_voice = self.voice_coord.on_turn_finished(gen, daemon_capturing=self.voice.is_capturing())
        print(f"[Error] {err}", flush=True)
        title, detail = self._format_error_banner(err)
        self._last_banner_title = title
        self._last_banner_detail = detail
        self._record_reply_history(user_text=user_text, reply=title, detail=detail)
        # Keep error banner visible (non-transient) so user can read it or summon to inspect/copy!
        self.overlay.set_present(self.overlay.annotations, title, detail, transient=False)
        if queued_voice is not None:
            QTimer.singleShot(
                40,
                lambda q=queued_voice: self._submit_desktop_voice_turn(
                    text=q["text"],
                    audios=q["audios"],
                    voice_trace=q["trace"],
                    inbox_count=q["count"],
                ),
            )

    # --- Peer-Link Server Handlers (DSH session -> Skyboard) ---

    def _on_peer_present(self, annotations: list, title: str, detail: str, transient: bool) -> None:
        self._last_banner_title = title
        self._last_banner_detail = detail
        if transient:
            self.overlay.show_transient_toast(title, detail)
        else:
            linger_sec = float((self.cfg.get("general") or {}).get("reply_linger_sec", 0) or 0)
            if linger_sec > 0:
                self.overlay.set_present(annotations, title, detail, transient=True, fade_sec=linger_sec)
            else:
                self.overlay.set_present(annotations, title, detail, transient=False)

    def _on_peer_command_qt(self, cmd: str, args: dict, box: dict) -> None:
        try:
            if cmd == "reboot":
                reason = str(args.get("reason") or "remote peer_link reboot")
                resume = bool(args.get("resume", False))
                pending = str(args.get("pending_prompt") or "")
                self.tool_ctx.schedule_reboot_233(reason=reason, resume=resume, pending_prompt=pending)
                box["result"] = {"ok": True, "rebooting": True, "exit_code": 233, "resume": resume, "reason": reason}
            elif cmd == "reload":
                new_cfg = load_config(self.config_path)
                self.apply_live_config(new_cfg, notify=True)
                box["result"] = {"ok": True, "reloaded": True}
            elif cmd == "new":
                self.req_gen += 1
                self.av.disarm_watch()
                self.av.cancel_wait_sentinel()
                self.av.clear_deltas()
                old = self.agent.reset_episode()
                self._last_banner_title = ""
                self._last_banner_detail = ""
                self.overlay.show_transient_toast("已由主控 DSH 开启新对话 ✓", "", clear_annotations=True)
                box["result"] = {"ok": True, "old_episode": old, "new_episode": self.agent.episode_id}
            elif cmd == "provider":
                name = str(args.get("name") or args.get("provider") or "").strip()
                info = self.agent.switch_provider(name)
                try:
                    self._persist_config_patch({"general.default_provider": self.agent.provider_name})
                except Exception:
                    pass
                self.overlay.show_transient_toast(f"主控切换并保存模型: {info}", "")
                box["result"] = {"ok": True, "provider": info, "persisted": True}
            elif cmd == "set":
                key = str(args.get("key") or "").strip()
                val = args.get("value")
                new_cfg = patch_config_key(self.cfg, key, val)
                save_config(self.config_path, new_cfg)
                self.apply_live_config(load_config(self.config_path), notify=False)
                box["result"] = {"ok": True, "key": key, "value": val}
            elif cmd == "probe":
                en = bool(args.get("enabled", True))
                new_cfg = patch_config_key(self.cfg, "perception.proactive_probe", en)
                save_config(self.config_path, new_cfg)
                self.apply_live_config(load_config(self.config_path), notify=False)
                box["result"] = {"ok": True, "proactive_probe": en}
            elif cmd == "panic":
                self.on_panic()
                self.overlay.show_transient_toast("主控已清屏 ✓", "", clear_annotations=True)
                box["result"] = {"ok": True, "cleared": True}
            elif cmd == "direct_mode":
                new_cfg = load_config(self.config_path) if self.config_path.exists() else dict(self.cfg)
                routing = str(args.get("routing") or args.get("event_routing") or "").strip().lower()
                if not routing:
                    raise ValueError("direct_mode requires routing='fast_brain' | 'direct' | 'both'")
                if routing not in ("fast_brain", "direct", "both"):
                    raise ValueError("routing must be 'fast_brain', 'direct', or 'both'")
                new_cfg = patch_config_key(new_cfg, "peer_link.event_routing", routing)
                if self.config_path.exists():
                    save_config(self.config_path, new_cfg)
                    new_cfg = load_config(self.config_path)
                self.apply_live_config(new_cfg, notify=False)
                box["result"] = {
                    "ok": True,
                    "event_routing": self.direct.event_routing_mode(),
                    "direct_tools": self.direct.direct_tools_mode(),
                }
            else:
                box["result"] = {"ok": False, "error": f"Unknown command: {cmd}"}
        except Exception as e:
            box["result"] = {"ok": False, "error": str(e)}
        finally:
            ev = box.get("event")
            if ev is not None:
                ev.set()

    def _peer_get_status(self) -> dict[str, Any]:
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
        st = self._runtime_stats()
        st["episode_id"] = self.agent.episode_id
        st["active_window"] = title
        st["last_reply"] = {"title": self._last_banner_title, "detail": self._last_banner_detail}
        st["dsh_bridge"] = (
            self.host.memory.bridge_info()
            if (self.host.memory is not None and hasattr(self.host.memory, "bridge_info"))
            else {}
        )
        st["mailbox"] = self.mailbox.status_info()
        st["direct_control"] = {
            "direct_tools": self.direct.direct_tools_mode(),
            "event_routing": self.direct.event_routing_mode(),
            "authority": self.direct.authority(),
        }
        return st

    def _peer_get_mailbox(self, unread_only: bool, limit: int) -> dict[str, Any]:
        return {
            "ok": True,
            "mailbox_id": self.mailbox.mailbox_id(),
            "unread_count": self.mailbox.unread_count(),
            "total_count": self.mailbox.total_count(),
            "messages": self.mailbox.list_messages(unread_only=unread_only, limit=limit),
        }

    def _peer_handle_mailbox_push(self, body: dict[str, Any]) -> dict[str, Any]:
        """Receive real-time DSH mailbox push: persist + corner toast only (zero agent lock / zero screenshot)."""
        if not isinstance(body, dict):
            return {"ok": False, "error": "Invalid mail payload"}
        raw_mail = body.get("mail") if isinstance(body.get("mail"), dict) else body
        if not isinstance(raw_mail, dict):
            return {"ok": False, "error": "Invalid mail envelope"}
        has_content = bool(
            str(raw_mail.get("text") or raw_mail.get("body") or raw_mail.get("message") or raw_mail.get("subject") or "").strip()
        )
        if not has_content:
            return {"ok": False, "error": "Empty mail envelope (missing mail.text/subject)"}
        env, is_new = self.mailbox.ingest(raw_mail, notify=True)
        return {
            "ok": True,
            "mailboxId": str(body.get("mailboxId") or self.mailbox.mailbox_id()),
            "mail_id": env["id"],
            "duplicate": not is_new,
            "unread_count": self.mailbox.unread_count(),
        }

    def _peer_get_history(self, limit: int) -> dict[str, Any]:
        return {
            "replies": self._reply_history[-limit:],
            "inputs": self._input_history[-limit:],
        }

    def _peer_get_screen(self) -> dict[str, Any]:
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
        try:
            bgr = grab_screen_bgr()
            win_rect = get_window_norm_rect(hwnd)
            b64, nbytes = encode_model_frame(bgr, active_rect=win_rect)
            return {
                "ok": True,
                "active_window": title,
                "active_win_rect": win_rect,
                "screen_size": list(get_screen_size()),
                "bytes": nbytes,
                "image_b64": b64,
            }
        except Exception as e:
            return {
                "ok": False,
                "error": str(e),
                "screen_unavailable": True,
                "active_window": title,
                "screen_size": list(get_screen_size()),
            }

    def _peer_get_clipboard(self, start_line: int, max_lines: int, query: str) -> dict[str, Any]:
        return self.tool_ctx.clipboard_read(
            pull_from_focus=False,
            start_line=start_line,
            max_lines=max_lines,
            query=query,
        )

    def _peer_handle_bind(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            new_cfg = load_config(self.config_path) if self.config_path.exists() else dict(self.cfg)
            if "bus_url" in body and body["bus_url"] is not None:
                new_cfg = patch_config_key(new_cfg, "dsh_bridge.bus_url", str(body["bus_url"]).strip())
            if "session_id" in body and body["session_id"] is not None:
                new_cfg = patch_config_key(new_cfg, "dsh_bridge.session_id", str(body["session_id"]).strip())
            if "session_title" in body and body["session_title"] is not None:
                new_cfg = patch_config_key(new_cfg, "dsh_bridge.session_title", str(body["session_title"]).strip())
            if "peer_label" in body and body["peer_label"] is not None:
                new_cfg = patch_config_key(new_cfg, "dsh_bridge.peer_label", str(body["peer_label"]).strip())
            if "mailbox_poll_sec" in body and body["mailbox_poll_sec"] is not None:
                new_cfg = patch_config_key(new_cfg, "dsh_bridge.mailbox_poll_sec", float(body["mailbox_poll_sec"]))
            if "mailbox_callback_url" in body and body["mailbox_callback_url"] is not None:
                new_cfg = patch_config_key(new_cfg, "dsh_bridge.mailbox_callback_url", str(body["mailbox_callback_url"]).strip())
            if "enabled" in body:
                new_cfg = patch_config_key(new_cfg, "dsh_bridge.enabled", bool(body["enabled"]))
            save_config(self.config_path, new_cfg)
            loaded = load_config(self.config_path)
            if self.host.memory is not None and hasattr(self.host.memory, "apply_config"):
                self.host.memory.apply_config(loaded)
            self.mailbox.apply_config(loaded)
            self.cfg = loaded
            self.tool_ctx.cfg = loaded
            self.agent.cfg = loaded
            if self.config_path.exists():
                try:
                    self._cfg_mtime = self.config_path.stat().st_mtime
                except Exception:
                    pass
            return {"ok": True, "dsh_bridge": dict(loaded.get("dsh_bridge") or {})}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _peer_handle_command(self, cmd: str, args: dict[str, Any]) -> dict[str, Any]:
        ev = threading.Event()
        box: dict[str, Any] = {"event": ev, "result": {"ok": False, "error": "timeout"}}
        self.sig.peer_command.emit(cmd, args, box)
        ev.wait(timeout=8.0)
        return dict(box.get("result") or {"ok": False, "error": "no result"})

    def _peer_handle_message(self, body: dict[str, Any]) -> dict[str, Any]:
        mode = str(body.get("mode") or "chat").strip().lower()
        if mode == "mail":
            raw_mail = body.get("mail") if isinstance(body.get("mail"), dict) else body
            if not isinstance(raw_mail, dict):
                return {"ok": False, "error": "Invalid mail payload"}
            if not str(raw_mail.get("text") or raw_mail.get("body") or raw_mail.get("message") or raw_mail.get("subject") or "").strip():
                return {"ok": False, "error": "Empty mail envelope (missing mail.text/subject)"}
            env, is_new = self.mailbox.ingest(raw_mail, notify=True)
            return {
                "ok": True,
                "mode": "mail",
                "mail_id": env["id"],
                "duplicate": not is_new,
                "unread_count": self.mailbox.unread_count(),
            }

        text = str(body.get("text") or body.get("message") or "").strip()
        if not text:
            return {"ok": False, "error": "Empty message text"}
        sender = str(body.get("from") or "dsh").strip() or "dsh"
        silent = bool(body.get("silent", False))
        sync = bool(body.get("sync", True))
        reply_to_dsh = bool(body.get("reply_to_dsh", not sync))

        if mode == "notify":
            detail = str(body.get("detail") or "").strip()
            self.sig.peer_present.emit([], f"📡 {sender} · {text}", detail, bool(body.get("transient", False)))
            return {"ok": True, "mode": "notify", "shown": True}

        def _run_peer_turn() -> dict[str, Any]:
            self.av.set_reactor_busy(True)
            try:
                hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
                title = win32gui.GetWindowText(hwnd) if hwnd else ""
                win_rect = get_window_norm_rect(hwnd) if hwnd else None
                auto_uia = bool((self.cfg.get("general") or {}).get("auto_inject_uia", False))
                uia = self.cua.get_foreground_uia_compact(hwnd) if (auto_uia and hwnd and self.cua.ready) else []
                img_b64 = ""
                screen_note = ""
                try:
                    bgr = grab_screen_bgr()
                    self.tool_ctx.set_frame(bgr, hwnd)
                    img_b64, _ = encode_model_frame(bgr, active_rect=win_rect)
                except Exception as cap_err:
                    screen_note = f"\n[系统提示: 当前桌面可能处于锁屏或远程桌面最小化/断开状态，暂时无法截屏 ({cap_err})，请直接文字回复或通过剪贴板/本机工具协助]"

                def _refresh():
                    nh = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
                    nt = win32gui.GetWindowText(nh) if nh else ""
                    nr = get_window_norm_rect(nh) if nh else None
                    nu = self.cua.get_foreground_uia_compact(nh) if (auto_uia and nh and self.cua.ready) else []
                    try:
                        nb = grab_screen_bgr()
                        self.tool_ctx.set_frame(nb, nh)
                        nb64, _ = encode_model_frame(nb, active_rect=nr)
                    except Exception:
                        nb64 = ""
                    return nb64, nt, nr, nu

                with self._agent_lock:
                    res = self.agent.run_turn(
                        event_type="dsh_message",
                        user_text=f"[来自主控 {sender}] {text}{screen_note}",
                        image_b64=img_b64,
                        active_window=title,
                        active_win_rect=win_rect,
                        screen_size=get_screen_size(),
                        uia_controls=uia,
                        av_summary=self.av.snapshot_summary(),
                        user_stroke_boxes=[],
                        tool_ctx=self.tool_ctx,
                        on_status=None,
                        refresh_screen_cb=_refresh,
                    )
                ov: OverlayDirective = res["overlay"]
                ms = int(res.get("latency_ms") or 0)
                banner = f"📡 {ms / 1000:.1f}s · {ov.top_toast}"
                self._record_reply_history(user_text=f"[{sender}] {text}", reply=ov.top_toast, detail=ov.detail_line)
                if not silent or ov.annotations:
                    self.sig.peer_present.emit(ov.annotations, banner, ov.detail_line, False)
                out = {
                    "ok": True,
                    "episode_id": res.get("episode_id"),
                    "step": res.get("step"),
                    "provider": res.get("provider"),
                    "model": res.get("model"),
                    "latency_ms": ms,
                    "status": ov.status,
                    "top_toast": ov.top_toast,
                    "detail_line": ov.detail_line,
                    "text": res.get("text") or "",
                    "annotations": ov.annotations,
                    "tools_used": res.get("tools_used") or [],
                }
                if reply_to_dsh and self.host.memory is not None and hasattr(self.host.memory, "send_to_dsh"):
                    rep_body = f"{ov.top_toast}\n{ov.detail_line}".strip() if ov.detail_line else ov.top_toast
                    out["dsh_callback"] = self.host.memory.send_to_dsh(rep_body, reply_to=str(body.get("reply_to") or ""))
                return out
            except Exception as e:
                return {"ok": False, "error": str(e)}
            finally:
                self.av.set_reactor_busy(False)

        if sync:
            return _run_peer_turn()
        threading.Thread(target=_run_peer_turn, daemon=True).start()
        return {"ok": True, "queued": True, "reply_to_dsh": reply_to_dsh}

    def shutdown(self) -> None:
        self._cfg_timer.stop()
        self.overlay.stop_hooks()
        self.overlay.uninstall_wheel_hook()
        self.voice.stop()
        self.mailbox.stop()
        self.peer_link.stop()
        self.config_ui.stop()
        self.tts.cancel()
        self.audio_in.stop()
        self.av.stop()
        self.telemetry.close()
        self.cua.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Skyboard Worker")
    parser.add_argument("--config", type=str, default="", help="Path to skyboard.toml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = Path(args.config) if args.config else (root / "skyboard.toml")
    if not cfg_path.exists():
        example = root / "skyboard.example.toml"
        if example.exists():
            cfg_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"[Skyboard] created default {cfg_path} from skyboard.example.toml", flush=True)

    app = QApplication(sys.argv)
    print(f"=== Skyboard v0.1.0 ({root}) ===", flush=True)
    ctrl = SkyboardController(root, cfg_path)
    ctrl.boot()

    hotkey_id = 9425
    flt = None
    if hasattr(ctypes, "windll"):
        ctypes.windll.user32.RegisterHotKey(None, hotkey_id, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_SPACE)
        flt = HotkeyFilter(hotkey_id, ctrl.on_double_rctrl)
        app.installNativeEventFilter(flt)

    try:
        app.exec()
    finally:
        if hasattr(ctypes, "windll"):
            ctypes.windll.user32.UnregisterHotKey(None, hotkey_id)
        ctrl.shutdown()
    return ctrl.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
