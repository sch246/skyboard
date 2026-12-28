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
        name="get_config",
        description="读取当前 Skyboard 配置（密钥已自动脱敏）。",
        parameters={"type": "object", "properties": {}},
        handler=_get_config,
        plugin_id="self_ops",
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
