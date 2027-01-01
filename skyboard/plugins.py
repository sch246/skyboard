# -*- coding: utf-8 -*-
"""
Thin Plugin Registry & Discovery for Skyboard.

A plugin is any folder under `plugins/<id>/` (built-in) or `user_plugins/<id>/` (installed)
containing a `plugin.json` manifest and an entry Python file exposing `register(host)`.
"""

from __future__ import annotations

import importlib.util
import json
import py_compile
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], Any], dict[str, Any]]
    plugin_id: str = ""
    modifies_desktop: bool = False
    hidden: bool = False


@dataclass
class PluginManifest:
    id: str
    name: str
    version: str
    description: str
    entry: str
    root_dir: Path
    source: str = "builtin"  # builtin | user
    capabilities: list[str] = field(default_factory=list)


class PluginHost:
    """Thin capability bus handed to each plugin's `register(host)`."""

    def __init__(self, root: Path, cfg: dict[str, Any], runtime_ctx: Any):
        self.root = root
        self.cfg = cfg
        self.runtime = runtime_ctx
        self.tools: dict[str, ToolSpec] = {}
        self.commands: dict[str, Callable[[str], str | None]] = {}
        self.loaded: list[PluginManifest] = []
        self.errors: dict[str, str] = {}
        self.memory: Any = None  # registered by memory plugin
        self.mailbox: Any = None  # local persistent mailbox service

    def register_mailbox(self, mailbox: Any) -> None:
        self.mailbox = mailbox

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any], Any], dict[str, Any]],
        *,
        plugin_id: str = "",
        modifies_desktop: bool = False,
        hidden: bool = False,
    ) -> None:
        self.tools[name] = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            plugin_id=plugin_id,
            modifies_desktop=modifies_desktop,
            hidden=hidden,
        )

    def register_command(self, slash_cmd: str, handler: Callable[[str], str | None]) -> None:
        self.commands[slash_cmd.lower()] = handler

    def register_memory(self, backend: Any) -> None:
        self.memory = backend

    def tool_schemas(self, *, include_hidden: bool = False) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self.tools.values()
            if include_hidden or not t.hidden
        ]


def discover_manifests(root: Path, cfg: dict[str, Any]) -> list[PluginManifest]:
    found: list[PluginManifest] = []
    user_rel = (cfg.get("plugins") or {}).get("user_plugins_dir") or "user_plugins"
    roots = [(root / "plugins", "builtin"), (root / user_rel, "user")]
    for base, src in roots:
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            mf = child / "plugin.json"
            if not mf.exists():
                continue
            data = json.loads(mf.read_text(encoding="utf-8"))
            found.append(
                PluginManifest(
                    id=str(data.get("id") or child.name),
                    name=str(data.get("name") or child.name),
                    version=str(data.get("version") or "0.1.0"),
                    description=str(data.get("description") or ""),
                    entry=str(data.get("entry") or "__init__.py"),
                    root_dir=child,
                    source=src,
                    capabilities=list(data.get("capabilities") or []),
                )
            )
    return found


def load_enabled_plugins(host: PluginHost) -> None:
    enabled = set((host.cfg.get("plugins") or {}).get("enabled") or [])
    manifests = discover_manifests(host.root, host.cfg)
    for m in manifests:
        # User plugins auto-load unless explicitly disabled; built-ins follow enabled list
        if m.source == "builtin" and enabled and m.id not in enabled:
            continue
        entry_path = m.root_dir / m.entry
        try:
            mod_name = f"skyboard_plugin_{m.id}"
            spec = importlib.util.spec_from_file_location(mod_name, str(entry_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load module spec for {entry_path}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            if hasattr(mod, "register"):
                mod.register(host)
            host.loaded.append(m)
            print(f"[Plugin] loaded {m.id}@{m.version} ({m.source})", flush=True)
        except Exception as e:
            host.errors[m.id] = str(e)
            print(f"[Plugin] WARN failed {m.id}: {e}", flush=True)


def install_plugin_from_git(root: Path, cfg: dict[str, Any], repo_url: str, plugin_id: str = "") -> dict[str, Any]:
    """Clone a plugin into user_plugins/, validate plugin.json & Python syntax before activation."""
    user_rel = (cfg.get("plugins") or {}).get("user_plugins_dir") or "user_plugins"
    base = root / user_rel
    base.mkdir(parents=True, exist_ok=True)
    slug = plugin_id.strip() or repo_url.rstrip("/").split("/")[-1].removesuffix(".git")
    target = base / slug
    if target.exists():
        cp = subprocess.run(["git", "-C", str(target), "pull", "--ff-only"], capture_output=True, text=True, timeout=30)
    else:
        cp = subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target)], capture_output=True, text=True, timeout=45)
    if cp.returncode != 0:
        return {"ok": False, "error": (cp.stderr or cp.stdout)[:400]}
    mf = target / "plugin.json"
    if not mf.exists():
        return {"ok": False, "error": f"Missing plugin.json in {slug}"}
    meta = json.loads(mf.read_text(encoding="utf-8"))
    for pf in target.rglob("*.py"):
        py_compile.compile(str(pf), doraise=True)
    return {
        "ok": True,
        "plugin_id": meta.get("id") or slug,
        "version": meta.get("version") or "0.1.0",
        "path": str(target),
        "note": "Call reboot_and_resume to activate the new plugin safely.",
    }
