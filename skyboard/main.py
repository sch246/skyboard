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
from skyboard.config_ui import OnDemandConfigServer
from skyboard.drivers.av_ring import AVRingWatcher, DeltaBundle
from skyboard.drivers.cua_bridge import CuaBridge, send_key_combo, send_system_click
from skyboard.drivers.screen import (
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
from skyboard.plugins import PluginHost, load_enabled_plugins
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
    step_error = pyqtSignal(int, str)
    busy_changed = pyqtSignal(int, str)
    auto_advance_fired = pyqtSignal()
    gate_fired = pyqtSignal(object)
    config_reloaded = pyqtSignal(dict)
    reboot_requested = pyqtSignal(int)
    transient_toast = pyqtSignal(str, str)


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

    def cua_click(self, x: int, y: int, double: bool, right: bool) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'; use draw_overlay instead of clicking"}
        send_system_click(x, y, double=double, right=right)
        return {"ok": True, "clicked": [x, y]}

    def cua_type(self, text: str, enter: bool) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'; use draw_overlay + clipboard_text"}
        set_clipboard_text(text)
        send_key_combo("v", ["ctrl"])
        if enter:
            time.sleep(0.06)
            send_key_combo("enter")
        return {"ok": True, "typed_len": len(text)}

    def cua_key(self, key: str, modifiers: list[str]) -> dict[str, Any]:
        if (self.cfg.get("general") or {}).get("authority") != "full":
            return {"ok": False, "error": "authority is 'guide'"}
        send_key_combo(key, modifiers)
        return {"ok": True, "key": key, "modifiers": modifiers}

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
        timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        return self.ctrl.av.set_wait_sentinel(
            mode=mode,
            window_contains=window_contains,
            text=text,
            gone=gone,
            region=region,
            timeout_sec=timeout_sec,
            cur_bgr=self.cur_bgr,
        )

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

        # Telemetry & Multi-Timescale Fast/Slow Gate Learner
        self.telemetry = TelemetryLogger(root, self.cfg)

        # Drivers
        self.cua = CuaBridge(gen.get("cua_helper_path"))
        self.av = AVRingWatcher(self.cfg, telemetry=self.telemetry)
        self.overlay = ColorKeyOverlay(
            summon_key=str(hk.get("summon") or "double_rctrl"),
            panic_key=str(hk.get("panic") or "double_rshift"),
            double_tap_ms=int(hk.get("double_tap_window_ms") or hk.get("double_rctrl_window_ms") or 420),
            default_fade_ms=int(gen.get("toast_fade_ms") or 1800),
        )
        self.catcher = SketchCatcher()
        self.palette = CommandPalette()
        self.palette.set_hotkey_labels(self.overlay.summon_label)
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

        # Plugins & Agent
        self.tool_ctx = _ToolRuntimeContext(self)
        self.host = PluginHost(root, self.cfg, self.tool_ctx)
        load_enabled_plugins(self.host)
        self.agent = SkyboardAgent(root, self.cfg, self.host)
        self.av.set_episode_provider(lambda: self.agent.episode_id)

        # On-demand localhost Schema Config UI (`/ui`) — zero resident overhead
        self.config_ui = OnDemandConfigServer(
            root,
            config_path,
            on_applied=lambda new_cfg: self.sig.config_reloaded.emit(new_cfg),
            get_runtime_stats=self._runtime_stats,
        )

        # Lightweight TOML mtime watcher for Ctrl+S hot-reload
        self._cfg_timer = QTimer()
        self._cfg_timer.timeout.connect(self._poll_config_file)

        # Wiring
        self.av.on_gate_fire = lambda bundle: self.sig.gate_fired.emit(bundle)
        self.av.on_auto_advance = lambda: self.sig.auto_advance_fired.emit()
        self.overlay.double_rctrl.connect(self.on_double_rctrl)
        self.overlay.single_esc.connect(self.cancel_summon)
        self.overlay.panic_cleared.connect(self.on_panic)
        self.overlay.human_action.connect(self.av.notify_human_action)
        self.overlay.alt_state_changed.connect(self.on_alt_changed)

        self.catcher.stroke_started.connect(self.overlay.add_stroke_start)
        self.catcher.stroke_moved.connect(self.overlay.add_stroke_point)
        self.catcher.stroke_ended.connect(self.palette.ensure_focus)
        self.catcher.undo_requested.connect(self.on_undo_stroke)

        self.palette.submitted.connect(self.on_command_submitted)
        self.palette.cancelled.connect(self.cancel_summon)
        self.palette.sketch_toggled.connect(self.on_sketch_toggled)
        self.palette.clear_strokes_clicked.connect(self.overlay.clear_user_strokes)
        self.palette.reply_previewed.connect(self._on_reply_previewed)
        self.palette.reply_copied.connect(lambda txt: set_clipboard_text(txt))

        self.sig.auto_advance_fired.connect(self.on_auto_advance)
        self.sig.gate_fired.connect(self.on_gate_fired)
        self.sig.config_reloaded.connect(lambda c: self.apply_live_config(c, notify=True))
        self.sig.step_done.connect(self.on_step_done)
        self.sig.step_error.connect(self.on_step_error)
        self.sig.busy_changed.connect(self.on_busy_changed)
        self.sig.reboot_requested.connect(self.on_reboot_requested)
        self.sig.transient_toast.connect(lambda t, d: self.overlay.show_transient_toast(t, d))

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
                for ln in self._history_path.read_text(encoding="utf-8", errors="ignore").splitlines():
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
                for ln in self._reply_history_path.read_text(encoding="utf-8", errors="ignore").splitlines():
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
            "user": (user_text or "").strip()[:160],
            "reply": rep[:200],
            "detail": (detail or "").strip()[:300],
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
            return
        self.overlay.set_banner_text(title, detail)
        if self.palette.isVisible():
            geo = QApplication.primaryScreen().geometry()
            min_y = geo.y() + self.overlay.banner_bottom_y()
            if self.palette.y() < min_y:
                self.palette.move(self.palette.x(), min_y)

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
            ("/status", "查看模型、KV 缓存命中、感知流与门控学习状态", True),
            ("/set ", "热改任意配置键：/set <键> <值>", False),
            ("/probe ", "开关 L1 静默主动探针：on / off", False),
            ("/provider ", "秒切模型服务商（无需重启）", False),
            ("/auto ", "开关收集流自动跟进：on / off", False),
            ("/toml", "打开 skyboard.toml（Ctrl+S 自动热更新）", True),
            ("/new", "开启全新对话并清空标注", True),
            ("/reboot", "233 优雅自我重启", True),
            ("/handoff ", "同步摘要到 DSH session-bus（可附备注）", False),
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

        # Level 2: /probe & /auto
        if cmd_low in ("/probe", "/auto"):
            arg_q = rest.strip().lower()
            opts = (
                [("on", "开启 L1 静默主动探针"), ("off", "关闭 L1 静默主动探针")]
                if cmd_low == "/probe"
                else [("on", "开启收集流自动跟进"), ("off", "关闭自动跟进")]
            )
            return [
                {"insert": f"{cmd_low} {o}", "label": f"{cmd_low} {o}", "desc": d, "submit": True}
                for o, d in opts
                if not arg_q or o.startswith(arg_q)
            ]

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
        self.overlay.apply_hotkey_config(
            summon_key=str(hk.get("summon") or "double_rctrl"),
            panic_key=str(hk.get("panic") or "double_rshift"),
            double_tap_ms=int(hk.get("double_tap_window_ms") or 420),
            default_fade_ms=int(gen.get("toast_fade_ms") or 1800),
        )
        self.palette.set_hotkey_labels(self.overlay.summon_label)

        want_prov = str(gen.get("default_provider") or self.agent.provider_name)
        if want_prov in (new_cfg.get("providers") or {}):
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
                f"召唤:{self.overlay.summon_label} · 清屏:{self.overlay.panic_label} · 主动探针:{'开' if self.av.proactive_probe_enabled else '关'}",
            )

    def boot(self) -> None:
        self.overlay.show_and_cloak()
        threading.Thread(target=self.cua.start, daemon=True).start()
        self.av.start()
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
                self.overlay.show_transient_toast("Skyboard 重启完成 ✓", f"{self.overlay.summon_label} 召唤或圈画 · /ui 可视化配置")
            return

        self.overlay.show_transient_toast(
            f"Skyboard 就绪 · {self.agent.provider_name} ({self.agent.provider.model})",
            f"{self.overlay.summon_label} 召唤/圈屏 · {self.overlay.panic_label} 清屏 · /ui 配置",
        )

    def _continue_after_reboot(self, env: dict[str, Any]) -> None:
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
        bgr = grab_screen_bgr()
        pending = str(env.get("pending_prompt") or "")
        self._start_turn("reboot_resume", pending, bgr, hwnd, title, [])

    def on_double_rctrl(self) -> None:
        if self.summon_open:
            # 2nd Double-tap Right Ctrl submits immediately (even if user switched window to operate!)
            self.palette.trigger_submit()
        else:
            self.open_summon()

    def open_summon(self) -> None:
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

        cua_s = "CUA在线" if self.cua.ready else "CUA离线"
        soft_k = int((self.cfg.get("general") or {}).get("context_soft_limit_tokens") or 65536) / 1000.0
        tok_s = (
            f"tok {self.agent.last_prompt_tokens / 1000:.1f}k/{soft_k:.0f}k · 缓{int(self.agent.total_cached_tokens * 100 / max(1, self.agent.total_prompt_tokens))}%"
            if self.agent.total_prompt_tokens
            else f"新对话(上限{soft_k:.0f}k)"
        )
        st = (
            f"{self.agent.provider_name}({self.agent.provider.model}) · {cua_s} · {tok_s} · "
            f"↓回答历史 · ↑输入历史 · /命令补全 · {self.overlay.panic_label}清屏"
        )
        self.catcher.activate_catcher()
        self.palette.summon(st, anchor_y=self.overlay.banner_bottom_y())

    def cancel_summon(self) -> None:
        if not self.summon_open:
            return
        if self.palette.dismiss_popup_if_open():
            return
        self.summon_open = False
        self.av.set_summon_open(False)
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
        self.catcher.deactivate_catcher()
        self.palette.hide()
        self.overlay.set_summon_active(False)
        self.av.disarm_watch()
        self.av.cancel_wait_sentinel()
        self.telemetry.record_panic_feedback()
        threading.Thread(target=self.cua.release_held_inputs, daemon=True).start()

    def on_busy_changed(self, gen: int, text: str) -> None:
        if gen == self.req_gen:
            self.overlay.set_busy(text)

    def on_reboot_requested(self, code: int) -> None:
        self.exit_code = code
        self.overlay.set_busy("🔄 正在执行 233 自我重启，马上回来接续...")
        QTimer.singleShot(350, QApplication.quit)

    def on_command_submitted(self, text: str) -> None:
        self.summon_open = False
        self.av.set_summon_open(False)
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
            self.overlay.show_transient_toast(
                f"{st['provider']}({st['model']}) · tok {st['last_prompt_tokens']/1000:.1f}k/{st['soft_limit_tokens']/1000:.0f}k · 缓{st['cache_hit_pct']}% · 压缩{st['compactions']}次",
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
            self.av.disarm_watch()
            self.av.cancel_wait_sentinel()
            self.agent.reset_episode()
            self._last_banner_title = ""
            self._last_banner_detail = ""
            self.overlay.show_transient_toast("已开启全新对话 ✓", f"{self.overlay.summon_label} 说出新目标或圈画", clear_annotations=True)
            return
        if low == "/auto on":
            self.auto_watch = True
            self.av.auto_watch_enabled = True
            self.overlay.show_transient_toast("智能自动跟进已开启 ✓", "操作+非视频区画面变化后自动推进")
            return
        if low == "/auto off":
            self.auto_watch = False
            self.av.auto_watch_enabled = False
            self.av.disarm_watch()
            self.overlay.show_transient_toast("自动跟进已关闭", f"可随时 {self.overlay.summon_label} 推进")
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
                    info = self.agent.switch_provider(parts[1].strip())
                    self.overlay.show_transient_toast(f"已切换模型: {info}", f"{self.overlay.summon_label} 继续")
                except Exception as e:
                    self.overlay.show_transient_toast(f"切换失败: {str(e)[:50]}", "")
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
        recent_bundle = self.av.drain_recent_bundle("manual_context", max_age_sec=10.0)
        delta_tl = recent_bundle.timeline_text if recent_bundle else ""
        sb_b64 = recent_bundle.storyboard_b64 if recent_bundle else ""
        stroke_boxes = stroke_bounding_boxes(strokes)
        # Implicit supervision: manual summon shortly after a DROP/HOLD -> FALSE_NEGATIVE + user sketch bbox as spatial attention GT!
        self.telemetry.record_manual_summon_feedback(stroke_boxes=stroke_boxes, user_text=text)

        if not text and not strokes:
            self._start_turn("manual_next", "", bgr, cur_hwnd, cur_title, [], delta_timeline=delta_tl, storyboard_b64=sb_b64)
        else:
            ev = "steer" if self.agent.step_count > 0 else "prompt"
            self._start_turn(ev, text, bgr, cur_hwnd, cur_title, strokes, delta_timeline=delta_tl, storyboard_b64=sb_b64)

    def on_auto_advance(self) -> None:
        if not self.auto_watch or self.summon_open or self.agent.step_count == 0:
            return
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
        bgr = grab_screen_bgr()
        self._start_turn("auto_advance", "", bgr, hwnd, title, [])

    def on_gate_fired(self, bundle: DeltaBundle) -> None:
        if self.summon_open:
            return
        reason = bundle.trigger_reason
        if reason == "auto_advance" and (not self.auto_watch or self.agent.step_count == 0):
            return
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else bundle.hwnd
        title = win32gui.GetWindowText(hwnd) if hwnd else bundle.window_title
        bgr = grab_screen_bgr()
        print(
            f"[Gate->Reactor] reason={reason} events={len(bundle.events)} storyboard={'yes' if bundle.storyboard_b64 else 'no'}",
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
        silent_busy: bool = False,
        source_event_id: str = "",
    ) -> None:
        self.req_gen += 1
        gen = self.req_gen
        self.av.disarm_watch()
        self.av.set_reactor_busy(True)
        if not silent_busy:
            self.overlay.set_busy(f"⏳ {self.agent.provider_name} 正在看屏与读 UIA...")

        def worker():
            try:
                self.tool_ctx.set_frame(bgr, hwnd)
                win_rect = get_window_norm_rect(hwnd)
                uia = self.cua.get_foreground_uia_compact(hwnd) if self.cua.ready else []
                img_b64, _ = encode_model_frame(bgr, active_rect=win_rect, user_strokes=user_strokes)
                stroke_boxes = stroke_bounding_boxes(user_strokes)

                def _refresh():
                    nb = grab_screen_bgr()
                    nh = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
                    nt = win32gui.GetWindowText(nh) if nh else ""
                    self.tool_ctx.set_frame(nb, nh)
                    nr = get_window_norm_rect(nh)
                    nu = self.cua.get_foreground_uia_compact(nh) if self.cua.ready else []
                    nb64, _ = encode_model_frame(nb, active_rect=nr)
                    return nb64, nt, nr, nu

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
                    tool_ctx=self.tool_ctx,
                    on_status=None if silent_busy else (lambda s: self.sig.busy_changed.emit(gen, s)),
                    refresh_screen_cb=_refresh,
                )
                res["_source_event_id"] = source_event_id
                res["_event_type"] = event_type
                res["_user_text"] = user_text
                self.sig.step_done.emit(gen, res)
            except Exception as e:
                if not silent_busy:
                    self.sig.step_error.emit(gen, str(e))
                else:
                    print(f"[ProbeError] {e}", flush=True)
            finally:
                self.av.set_reactor_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def on_step_done(self, gen: int, res: dict[str, Any]) -> None:
        if gen != self.req_gen:
            return
        src_ev = str(res.get("_source_event_id") or "")
        ev_type = str(res.get("_event_type") or "")
        if res.get("noop"):
            self.telemetry.record_llm_outcome(src_ev, outcome="NOOP", reason=ev_type, latency_ms=int(res.get("latency_ms") or 0))
            print(f"[Probe] NOOP ({res.get('latency_ms', 0)}ms, 0 memory mutation)", flush=True)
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
            hint = f"👀 操作后自动下一步 · {self.overlay.summon_label}插话/圈画 · {self.overlay.panic_label}清屏"
        elif ov.status == "done":
            self.av.disarm_watch()
            hint = f"✓ 完成 · {self.overlay.summon_label}新任务 · {self.overlay.panic_label}清屏"
        else:
            self.av.disarm_watch()
            hint = f"{self.overlay.summon_label}回复或圈画 · {self.overlay.panic_label}清屏"

        sub = f"{detail} | {hint}" if detail else hint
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
        linger_sec = float((self.cfg.get("general") or {}).get("reply_linger_sec", 0) or 0)
        if linger_sec > 0:
            self.overlay.set_present(ov.annotations, banner, sub, transient=True, fade_sec=linger_sec)
        else:
            self.overlay.set_present(ov.annotations, banner, sub, transient=False)

    def on_step_error(self, gen: int, err: str) -> None:
        if gen != self.req_gen:
            return
        print(f"[Error] {err}", flush=True)
        self.overlay.show_transient_toast(f"调用出错: {err[:64]}", f"可 {self.overlay.summon_label} 重试或 /provider 切换模型")

    def shutdown(self) -> None:
        self._cfg_timer.stop()
        self.config_ui.stop()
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
