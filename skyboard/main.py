# -*- coding: utf-8 -*-
"""
Skyboard Main Worker Application.
Boots config, plugins, CUA UIA bridge, 30s AV ring, bidirectional Win10 canvas,
consumes any Yuzu-style 233 reboot continuation envelope, and runs the Qt event loop.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication

from skyboard.agent import OverlayDirective, SkyboardAgent
from skyboard.config import load_config, snapshot_last_good
from skyboard.drivers.av_ring import AVRingWatcher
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
)
from skyboard.plugins import PluginHost, load_enabled_plugins
from skyboard.state import consume_reboot_envelope, consume_recovery_notice, write_reboot_envelope

if hasattr(ctypes, "windll"):
    import win32gui


class _Signals(QObject):
    step_done = pyqtSignal(int, dict)
    step_error = pyqtSignal(int, str)
    busy_changed = pyqtSignal(int, str)
    auto_advance_fired = pyqtSignal()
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
        self.auto_watch = bool(gen.get("auto_watch", True))
        self.req_gen = 0
        self.summon_open = False
        self.prev_hwnd = 0
        self.prev_title = ""

        # Drivers
        self.cua = CuaBridge(gen.get("cua_helper_path"))
        self.av = AVRingWatcher()
        self.overlay = ColorKeyOverlay(
            double_rctrl_ms=int(hk.get("double_rctrl_window_ms") or 420),
            default_fade_ms=int(gen.get("toast_fade_ms") or 1800),
        )
        self.catcher = SketchCatcher()
        self.palette = CommandPalette()

        # Plugins & Agent
        self.tool_ctx = _ToolRuntimeContext(self)
        self.host = PluginHost(root, self.cfg, self.tool_ctx)
        load_enabled_plugins(self.host)
        self.agent = SkyboardAgent(root, self.cfg, self.host)

        # Wiring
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

        self.sig.auto_advance_fired.connect(self.on_auto_advance)
        self.sig.step_done.connect(self.on_step_done)
        self.sig.step_error.connect(self.on_step_error)
        self.sig.busy_changed.connect(self.on_busy_changed)
        self.sig.reboot_requested.connect(self.on_reboot_requested)
        self.sig.transient_toast.connect(lambda t, d: self.overlay.show_transient_toast(t, d))

    def boot(self) -> None:
        self.overlay.show_and_cloak()
        threading.Thread(target=self.cua.start, daemon=True).start()
        self.av.start()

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
                self.overlay.show_transient_toast("Skyboard 重启完成 ✓", "双击右 Ctrl 召唤或圈画")
            return

        self.overlay.show_transient_toast(
            f"Skyboard 就绪 · {self.agent.provider_name} ({self.agent.provider.model})",
            "双击右 Ctrl 输入或画笔圈屏 · 双击 Esc 急停清屏",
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
        self.summon_open = True
        self.prev_hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        self.prev_title = win32gui.GetWindowText(self.prev_hwnd) if self.prev_hwnd else ""
        self.overlay.clear_user_strokes()
        self.overlay.set_summon_active(True)

        cua_s = "CUA在线" if self.cua.ready else "CUA离线"
        cache_s = (
            f"缓存{int(self.agent.total_cached_tokens * 100 / max(1, self.agent.total_prompt_tokens))}%"
            if self.agent.total_prompt_tokens
            else "新对话"
        )
        st = (
            f"{self.agent.provider_name}({self.agent.provider.model}) · {cua_s} · {cache_s} · "
            f"自动跟进:{'开' if self.auto_watch else '关'} · /provider /plugins /handoff /reboot /new /shot /quit"
        )
        self.catcher.activate_catcher()
        self.palette.summon(st)

    def cancel_summon(self) -> None:
        if not self.summon_open:
            return
        self.summon_open = False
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
        self.catcher.deactivate_catcher()
        self.palette.hide()
        self.overlay.set_summon_active(False)
        self.av.disarm_watch()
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
        self.catcher.deactivate_catcher()
        strokes = [list(s) for s in self.overlay.user_strokes]
        self.overlay.set_summon_active(False)

        low = text.lower().strip()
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
            self.agent.reset_episode()
            self.overlay.show_transient_toast("已开启全新对话 ✓", "双击右 Ctrl 说出新目标或圈画", clear_annotations=True)
            return
        if low == "/auto on":
            self.auto_watch = True
            self.overlay.show_transient_toast("智能自动跟进已开启 ✓", "操作+非视频区画面变化后自动推进")
            return
        if low == "/auto off":
            self.auto_watch = False
            self.av.disarm_watch()
            self.overlay.show_transient_toast("自动跟进已关闭", "可随时双击右 Ctrl 推进")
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
                    self.overlay.show_transient_toast(f"已切换模型: {info}", "双击右 Ctrl 继续")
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

        if not text and not strokes:
            self._start_turn("manual_next", "", bgr, cur_hwnd, cur_title, [])
        else:
            ev = "steer" if self.agent.step_count > 0 else "prompt"
            self._start_turn(ev, text, bgr, cur_hwnd, cur_title, strokes)

    def on_auto_advance(self) -> None:
        if not self.auto_watch or self.summon_open or self.agent.step_count == 0:
            return
        hwnd = win32gui.GetForegroundWindow() if hasattr(ctypes, "windll") else 0
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
        bgr = grab_screen_bgr()
        self._start_turn("auto_advance", "", bgr, hwnd, title, [])

    def _start_turn(
        self,
        event_type: str,
        user_text: str,
        bgr: np.ndarray,
        hwnd: int,
        title: str,
        user_strokes: list[list[tuple[float, float]]],
    ) -> None:
        self.req_gen += 1
        gen = self.req_gen
        self.av.disarm_watch()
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
                    tool_ctx=self.tool_ctx,
                    on_status=lambda s: self.sig.busy_changed.emit(gen, s),
                    refresh_screen_cb=_refresh,
                )
                self.sig.step_done.emit(gen, res)
            except Exception as e:
                self.sig.step_error.emit(gen, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def on_step_done(self, gen: int, res: dict[str, Any]) -> None:
        if gen != self.req_gen:
            return
        ov: OverlayDirective = res["overlay"]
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
            hint = "👀 操作后自动下一步 · 双击右Ctrl插话/圈画 · 双击Esc清屏"
        elif ov.status == "done":
            self.av.disarm_watch()
            hint = "✓ 完成 · 双击右Ctrl新任务 · 双击Esc清屏"
        else:
            self.av.disarm_watch()
            hint = "双击右Ctrl回复或圈画 · 双击Esc清屏"

        sub = f"{detail} | {hint}" if detail else hint
        banner = f"{ms/1000:.1f}s{cache_tag} · {ov.top_toast}"
        print(
            f"[Turn #{res.get('step')}] {ms}ms tok={usage.get('prompt',0)}(c={usage.get('cached',0)})/{usage.get('output',0)} "
            f"st={ov.status} ann={len(ov.annotations)} toast={ov.top_toast!r}",
            flush=True,
        )
        self.overlay.set_present(ov.annotations, banner, sub, transient=ov.transient)

    def on_step_error(self, gen: int, err: str) -> None:
        if gen != self.req_gen:
            return
        print(f"[Error] {err}", flush=True)
        self.overlay.show_transient_toast(f"调用出错: {err[:64]}", "可双击右 Ctrl 重试或 /provider 切换模型")

    def shutdown(self) -> None:
        self.av.stop()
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
