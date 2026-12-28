# -*- coding: utf-8 -*-
"""TOML configuration loader, validator, dot-path patcher, and last_good snapshotter."""

from __future__ import annotations

import copy
import json
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "general": {
        "default_provider": "deepseek",
        "authority": "full",
        "auto_watch": True,
        "toast_fade_ms": 1800,
        "max_tool_rounds": 4,
        "max_history_turns": 16,
        "cua_helper_path": "",
    },
    "hotkey": {
        "double_rctrl_window_ms": 420,
        "fallback_combo": "ctrl+alt+space",
    },
    "providers": {
        "deepseek": {
            "kind": "openai_compat",
            "base_url": "https://api.deepseek.com/v1",
            "api_key_env": "DEEPSEEK_API_KEY",
            "model": "deepseek-flash",
            "thinking": "disabled",
            "supports_vision": True,
            "proxy": "",
            "temperature": 0.1,
            "max_tokens": 1400,
        },
        "gemini_flash": {
            "kind": "gemini",
            "base_url": "https://generativelanguage.googleapis.com/v1beta",
            "api_key_env": "GEMINI_API_KEY",
            "model": "gemini-3-flash-preview",
            "supports_vision": True,
            "thinking_level": "MINIMAL",
            "proxy": "",
            "temperature": 0.1,
            "max_tokens": 1400,
        },
    },
    "memory": {
        "backend": "local",
        "local_dir": "state/memory",
    },
    "dsh_bridge": {
        "enabled": False,
        "bus_url": "",
        "session_id": "",
        "auth_token_env": "",
    },
    "plugins": {
        "enabled": ["memory_intent", "desktop_tools", "self_ops"],
        "user_plugins_dir": "user_plugins",
        "registry_url": "",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    # For providers, preserve user-defined providers cleanly without forcing unused defaults
    merged = _deep_merge(DEFAULT_CONFIG, raw)
    if "providers" in raw and isinstance(raw["providers"], dict) and raw["providers"]:
        merged["providers"] = copy.deepcopy(raw["providers"])
    return merged


def validate_config(cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(cfg, dict):
        return ["root config must be a table"]
    gen = cfg.get("general")
    if not isinstance(gen, dict):
        errs.append("missing [general] table")
    else:
        if gen.get("authority") not in ("full", "guide"):
            errs.append("general.authority must be 'full' or 'guide'")
        fade = gen.get("toast_fade_ms", 1800)
        if not isinstance(fade, (int, float)) or fade < 200 or fade > 15000:
            errs.append("general.toast_fade_ms must be between 200 and 15000")

    provs = cfg.get("providers")
    if not isinstance(provs, dict) or not provs:
        errs.append("missing [providers.*] definitions")
    else:
        default_p = (gen or {}).get("default_provider")
        if default_p and default_p not in provs:
            errs.append(f"general.default_provider='{default_p}' not found in [providers]")
        for name, p in provs.items():
            if not isinstance(p, dict):
                errs.append(f"providers.{name} must be a table")
                continue
            if p.get("kind") not in ("openai_compat", "gemini", "relay"):
                errs.append(f"providers.{name}.kind must be 'openai_compat', 'gemini', or 'relay'")
            if not p.get("base_url"):
                errs.append(f"providers.{name}.base_url is required")
            if p.get("kind") != "relay" and not p.get("model"):
                errs.append(f"providers.{name}.model is required")
    return errs


def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    return json.dumps(str(v), ensure_ascii=False)


def dumps_toml(data: dict[str, Any]) -> str:
    """Zero-dependency TOML serializer (uses tomli_w when available)."""
    try:
        import tomli_w  # type: ignore

        return tomli_w.dumps(data)
    except Exception:
        pass

    lines: list[str] = []

    def emit_table(prefix: str, tbl: dict[str, Any]):
        scalars = [(k, v) for k, v in tbl.items() if not isinstance(v, dict)]
        subtables = [(k, v) for k, v in tbl.items() if isinstance(v, dict)]
        if prefix and scalars:
            lines.append(f"[{prefix}]")
        for k, v in scalars:
            lines.append(f"{k} = {_toml_val(v)}")
        if prefix and scalars:
            lines.append("")
        for k, v in subtables:
            sub = f"{prefix}.{k}" if prefix else k
            emit_table(sub, v)

    emit_table("", data)
    return "\n".join(lines).rstrip() + "\n"


def save_config(path: Path, cfg: dict[str, Any]) -> None:
    errs = validate_config(cfg)
    if errs:
        raise ValueError("Invalid config: " + "; ".join(errs))
    text = dumps_toml(cfg)
    # Round-trip parse verification before replacing file
    tomllib.loads(text)
    tmp = path.with_suffix(".toml.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def snapshot_last_good(config_path: Path, state_dir: Path) -> None:
    if config_path.exists():
        state_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config_path, state_dir / "last_good_config.toml")


def patch_config_key(cfg: dict[str, Any], dotted_key: str, value: Any) -> dict[str, Any]:
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if not parts:
        raise ValueError("Empty config key")
    new_cfg = copy.deepcopy(cfg)
    cur: Any = new_cfg
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value
    errs = validate_config(new_cfg)
    if errs:
        raise ValueError("; ".join(errs))
    return new_cfg


def resolve_api_key(prov: dict[str, Any], root: Path | None = None) -> str:
    direct = str(prov.get("api_key") or "").strip()
    if direct:
        return direct
    env_name = str(prov.get("api_key_env") or "").strip()
    key_file = str(prov.get("api_key_file") or "").strip()
    candidates: list[Path] = []
    if key_file:
        p = Path(os.path.expandvars(key_file)).expanduser()
        if not p.is_absolute() and root:
            p = root / p
        candidates.append(p)
    if root and (root / ".env").exists():
        candidates.append(root / ".env")
    for p in candidates:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            if "=" in s:
                k, v = s.split("=", 1)
                if env_name and k.strip() == env_name:
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
            elif not env_name or "GEMINI" in env_name.upper():
                if s.startswith("AIza"):
                    return s
    if env_name:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return ""


def redacted_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of config with raw api_key values masked for safe LLM/user inspection."""
    out = copy.deepcopy(cfg)
    for prov in (out.get("providers") or {}).values():
        if isinstance(prov, dict) and prov.get("api_key"):
            raw = str(prov["api_key"])
            prov["api_key"] = (raw[:4] + "***") if len(raw) > 6 else "***"
    return out
