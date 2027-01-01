# -*- coding: utf-8 -*-
"""Yuzu-style self-configuration, self-update, plugin install, and 233 reboot continuation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from skyboard.config import patch_config_key, redacted_config, save_config
from skyboard.plugins import discover_manifests, install_plugin_from_git


def register(host) -> None:
    def _get_config(_args: dict[str, Any], ctx: Any) -> dict[str, Any]:
        return {
            "ok": True,
            "config_path": str(ctx.config_path),
            "active_provider": ctx.active_provider_name(),
            "config": redacted_config(ctx.cfg),
        }

    def _patch_config(args: dict[str, Any], ctx: Any) -> dict[str, Any]:
        key = str(args.get("key") or "").strip()
        raw_val = args.get("value_json")
        if isinstance(raw_val, str):
            val = json.loads(raw_val)
        else:
            val = raw_val
        if hasattr(ctx, "manage_config"):
            res = ctx.manage_config(action="set", key=key, value=val, has_value=True, persist=True)
            if res.get("ok"):
                return {"ok": True, "patched": key, "value": val, "hot_reloaded": True}
            return res
        new_cfg = patch_config_key(ctx.cfg, key, val)
        save_config(ctx.config_path, new_cfg)
        ctx.cfg.clear()
        ctx.cfg.update(new_cfg)
        return {
            "ok": True,
            "patched": key,
            "value": val,
            "note": "Config validated and saved. Call reboot_and_resume if a restart is needed to apply.",
        }

    def _unified_config(args: dict[str, Any], ctx: Any) -> dict[str, Any]:
        action = str(args.get("action") or "get").strip().lower()
        key = str(args.get("key") or "").strip()
        has_val = "value" in args or "value_json" in args
        val = args.get("value")
        if "value" not in args and "value_json" in args:
            raw_vj = args.get("value_json")
            val = json.loads(raw_vj) if isinstance(raw_vj, str) else raw_vj
        patch = args.get("patch") if isinstance(args.get("patch"), dict) else None
        persist = bool(args.get("persist", True))

        if hasattr(ctx, "manage_config"):
            return ctx.manage_config(
                action=action,
                key=key,
                value=val,
                has_value=has_val,
                patch=patch,
                persist=persist,
                devices=args.get("devices"),
                query=str(args.get("query") or ""),
                duration_sec=float(args["duration_sec"]) if args.get("duration_sec") is not None else 0.6,
                max_devices=int(args["max_devices"]) if args.get("max_devices") is not None else 8,
                device=str(args.get("device") or ""),
                volume=float(args["volume"]) if args.get("volume") is not None else None,
                text=str(args.get("text") or ""),
                tone_only=bool(args.get("tone_only", False)),
            )

        # Standalone fallback for lightweight unit-test contexts without SkyboardController
        if action in ("get", "status", "read"):
            red = redacted_config(ctx.cfg)
            if key:
                cur: Any = red
                for part in key.split("."):
                    if isinstance(cur, dict) and part in cur:
                        cur = cur[part]
                    else:
                        return {"ok": False, "error": f"Config key not found: '{key}'"}
                return {"ok": True, "key": key, "value": cur}
            return {"ok": True, "config_path": str(ctx.config_path), "active_provider": ctx.active_provider_name(), "config": red}
        if action == "set":
            updates = dict(patch or {})
            if key and has_val:
                updates[key] = val
            if not updates:
                return {"ok": False, "error": "Provide key+value or patch={...}"}
            new_cfg = ctx.cfg
            for k, v in updates.items():
                new_cfg = patch_config_key(new_cfg, k, v)
            if persist:
                save_config(ctx.config_path, new_cfg)
            ctx.cfg.clear()
            ctx.cfg.update(new_cfg)
            return {"ok": True, "updated": updates, "persisted": persist}
        return {"ok": False, "error": f"Unsupported standalone config action '{action}'"}

    def _list_plugins(_args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        mfs = discover_manifests(host.root, host.cfg)
        return {
            "ok": True,
            "loaded": [m.id for m in host.loaded],
            "errors": host.errors,
            "available": [
                {"id": m.id, "version": m.version, "source": m.source, "description": m.description}
                for m in mfs
            ],
        }

    def _install_plugin(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        url = str(args.get("repo_url") or "").strip()
        pid = str(args.get("plugin_id") or "").strip()
        return install_plugin_from_git(host.root, host.cfg, url, pid)

    def _self_update(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        remote = str(args.get("remote") or "origin")
        branch = str(args.get("branch") or "").strip()
        cmd = ["git", "-C", str(host.root), "pull", "--ff-only", remote]
        if branch:
            cmd.append(branch)
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if cp.returncode != 0:
            return {"ok": False, "error": (cp.stderr or cp.stdout)[:500]}
        chk = subprocess.run(
            [sys.executable, str(host.root / "supervisor.py"), "--check"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return {
            "ok": chk.returncode == 0,
            "git_output": (cp.stdout or "").strip()[:400],
            "check_ok": chk.returncode == 0,
            "check_output": (chk.stdout + "\n" + chk.stderr).strip()[:400],
            "note": "Call reboot_and_resume to restart into the updated version.",
        }

    def _reboot_and_resume(args: dict[str, Any], ctx: Any) -> dict[str, Any]:
        chk = subprocess.run(
            [sys.executable, str(host.root / "supervisor.py"), "--check"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if chk.returncode != 0:
            return {
                "ok": False,
                "error": "Preflight --check failed; aborting 233 reboot to keep current process alive.",
                "details": (chk.stdout + "\n" + chk.stderr).strip()[:500],
            }
        reason = str(args.get("reason") or "apply config/update")
        pending = str(args.get("pending_prompt") or "")
        resume = bool(args.get("resume", True))
        ctx.schedule_reboot_233(reason=reason, resume=resume, pending_prompt=pending)
        return {"ok": True, "rebooting": True, "exit_code": 233, "resume": resume}

    host.register_tool(
        name="config",
        description=(
            "统一读取、热修改 Skyboard 全部运行配置与音视频设备路由（无需重启，修改即校验、热生效并可选写回 skyboard.toml）：\n"
            "- action='get'：读取脱敏后的完整配置或指定点路径 key（如 'voice.speak_mode'、'hotkey.summon'）；\n"
            "- action='set'：传 key+value 或批量 patch={...} 热改任意设置（模型、快捷键、voice.speak_mode、voice.audio_passthrough、tts.default_device/default_volume、asr.default_input_device/loopback_device、voice.input_device 等）；\n"
            "- action='devices'：列出当前可用的扬声器/耳机、麦克风、系统回环通道与摄像头及生效路由；\n"
            "- action='probe_audio'：批量短采候选麦克风 RMS 电平找出真实有声通道；\n"
            "- action='test_audio'：向指定扬声器/耳机播放试音（tone_only=true 秒播提示音）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get", "set", "devices", "probe_audio", "test_audio"],
                    "description": "操作类型（默认 get）",
                },
                "key": {"type": "string", "description": "点分隔配置键路径（如 'voice.speak_mode'、'tts.default_device'、'general.default_provider'）"},
                "value": {"description": "action='set' 时的新值（支持字符串/数字/布尔/数组/对象）"},
                "patch": {"type": "object", "description": "action='set' 时一次性批量热改多个点路径键值对"},
                "persist": {"type": "boolean", "description": "action='set' 时是否写回 skyboard.toml（默认 true）"},
                "devices": {"type": "array", "items": {"type": "string"}, "description": "action='probe_audio' 时指定候选麦克风列表"},
                "query": {"type": "string", "description": "action='probe_audio' 时按关键字筛选候选麦克风"},
                "duration_sec": {"type": "number", "description": "action='probe_audio' 时每通道探测秒数（默认 0.6）"},
                "max_devices": {"type": "integer", "description": "action='probe_audio' 时最多探测数（默认 8）"},
                "device": {"type": "string", "description": "action='test_audio' 时目标输出设备关键字或编号"},
                "volume": {"type": "number", "description": "action='test_audio' 时试音音量 0.0..2.0"},
                "text": {"type": "string", "description": "action='test_audio' 时试音文字"},
                "tone_only": {"type": "boolean", "description": "action='test_audio' 时是否直接放提示音"},
            },
        },
        handler=_unified_config,
        plugin_id="self_ops",
    )

    host.register_tool(
        name="get_config",
        description="读取当前 Skyboard 配置（密钥已自动脱敏）。",
        parameters={"type": "object", "properties": {}},
        handler=_get_config,
        plugin_id="self_ops",
        hidden=True,
    )

    host.register_tool(
        name="patch_config",
        description="修改并校验保存 skyboard.toml 中的任意配置项（点路径如 'general.default_provider'、'general.toast_fade_ms'、'providers.deepseek.model'、'dsh_bridge.bus_url'）。",
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "点分隔配置键路径"},
                "value_json": {"type": "string", "description": "JSON 编码的新值（如 '\"deepseek-chat\"'、'true'、'1800'）"},
            },
            "required": ["key", "value_json"],
        },
        handler=_patch_config,
        plugin_id="self_ops",
        hidden=True,
    )

    host.register_tool(
        name="list_plugins",
        description="列出已加载和可发现的内置/用户插件。",
        parameters={"type": "object", "properties": {}},
        handler=_list_plugins,
        plugin_id="self_ops",
    )

    host.register_tool(
        name="install_plugin",
        description="从 Git 仓库 URL 拉取并预检一个 Skyboard 插件到 user_plugins/（随后可调 reboot_and_resume 挂载）。",
        parameters={
            "type": "object",
            "properties": {
                "repo_url": {"type": "string"},
                "plugin_id": {"type": "string"},
            },
            "required": ["repo_url"],
        },
        handler=_install_plugin,
        plugin_id="self_ops",
    )

    host.register_tool(
        name="self_update",
        description="拉取 Skyboard 仓库最新版本（git pull --ff-only）并自动跑 --check 语法与配置预检。",
        parameters={
            "type": "object",
            "properties": {
                "remote": {"type": "string"},
                "branch": {"type": "string"},
            },
        },
        handler=_self_update,
        plugin_id="self_ops",
    )

    host.register_tool(
        name="reboot_and_resume",
        description="先跑 --check 预检，写跨进程接续信封，再以退出码 233 优雅重启并自动接续当前任务（柚子式重启）。",
        parameters={
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "重启原因"},
                "resume": {"type": "boolean", "description": "重启后是否自动续话（自改后默认 true）"},
                "pending_prompt": {"type": "string", "description": "重启后希望继续做的事"},
            },
            "required": ["reason"],
        },
        handler=_reboot_and_resume,
        plugin_id="self_ops",
    )
