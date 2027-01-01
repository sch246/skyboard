# -*- coding: utf-8 -*-
"""TOML configuration loader, validator, dot-path patcher, and last_good snapshotter."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import socket
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "general": {
        "default_provider": "deepseek",
        "authority": "full",
        "auto_watch": True,
        "auto_inject_uia": False,
        "context_soft_limit_tokens": 65536,
        "context_compact_target_ratio": 0.65,
        "reply_linger_sec": 0,
        "toast_fade_ms": 1800,
        "max_tool_rounds": 6,
        "max_history_turns": 64,
        "cua_helper_path": "",
    },
    "overlay": {
        "annotation_auto_fade_sec": 0,
        "draw_animation_ms": 280,
        "default_arrow_color": "#FF453A",
    },
    "hotkey": {
        "summon": "ctrl+space",
        "summon_when_open": "close",
        "voice": "rctrl+space",
        "panic": "double_rshift",
        "double_tap_window_ms": 420,
        "voice_hold_threshold_ms": 320,
        "fallback_combo": "ctrl+alt+space",
    },
    "perception": {
        "auto_watch": True,
        "proactive_probe": False,
        "proactive_max_calls_per_hour": 30,
        "surprise_threshold": 5.0,
        "buffer_ttl_sec": 60.0,
        "delta_buffer_max": 75,
        "storyboard_max_sheets": 2,
        "settle_ms": 650,
        "self_action_mute_ms": 1200,
    },
    "telemetry": {
        "enabled": True,
        "save_lowres_keyframes": True,
        "redact_sensitive_windows": False,
        "max_keyframe_mb": 200,
        "drop_sample_sec": 4.0,
        "fast_weight_half_life_sec": 180.0,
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
        "session_title": "",
        "auth_token_env": "",
        "peer_label": "skyboard",
        "mailbox_group": "skyboard",
        "mailbox_poll_sec": 12.0,
        "mailbox_callback_url": "",
    },
    "peer_link": {
        "enabled": True,
        "host": "127.0.0.1",
        "port": 18765,
        "auth_token_env": "SKYBOARD_PEER_TOKEN",
        "direct_tools": "desktop",
        "event_routing": "fast_brain",
        "direct_event_buffer_max": 40,
    },
    "media": {
        "camera_index": 0,
        "camera_width": 1280,
        "camera_height": 720,
    },
    "tts": {
        "backend": "gpt_sovits_v2",
        "server_url": "http://127.0.0.1:19881",
        "ref_audio_path": "",
        "prompt_text": "",
        "prompt_lang": "zh",
        "text_lang": "zh",
        "speed_factor": 1.0,
        "sample_steps": 32,
        "text_split_method": "cut5",
        "timeout_sec": 90.0,
        "fallback_sapi": True,
        "stream_sentences": True,
        "default_device": "",
        "default_volume": 1.0,
        "hachimic_url": "http://127.0.0.1:8794",
        "hachimic_voice": "kimi",
        "openai_base_url": "",
        "openai_api_key_env": "",
        "openai_model": "tts-1",
        "openai_voice": "alloy",
    },
    "asr": {
        "backend": "hachimic",
        "hachimic_url": "http://127.0.0.1:8794",
        "openai_base_url": "",
        "openai_api_key_env": "",
        "openai_model": "whisper-1",
        "language": "zh",
        "default_input_device": "",
        "loopback_device": "",
        "timeout_sec": 45.0,
    },
    "voice": {
        "enabled": True,
        "input_device": "",
        "hotkey_mode": "hybrid",
        "auto_submit_desktop": True,
        "auto_submit_palette": False,
        "max_record_sec": 30.0,
        "utterance_merge_sec": 0.0,
        "continuation_window_sec": 4.5,
        "speak_mode": "auto",
        "audio_passthrough": "auto",
        "kws_model_dir": "",
        "voiceprint_model_path": "",
        "voiceprint_file": "state/voiceprint.json",
        "neural_vad": "auto",
        "neural_eot": "auto",
        "vad_model_path": "",
        "eot_model_path": "",
        "eot_stats_log": True,
        "attention_blocks": [
            {
                "kind": "audio_wake_word",
                "name": "wake_word",
                "enabled": True,
                "phrases": ["哈基米"],
                "cooldown_s": 1.8,
                "boost_score": 1.5,
                "threshold": 0.25,
            },
            {
                "kind": "audio_voiceprint_gate",
                "name": "voiceprint_gate",
                "enabled": False,
                "threshold": 0.58,
                "require_enrolled": False,
            },
            {
                "kind": "audio_end_of_turn",
                "name": "end_of_turn",
                "enabled": True,
                "silence_debounce_sec": 0.8,
                "min_speech_sec": 0.25,
                "vad_threshold": 0.012,
                "adaptive": True,
            },
            {
                "kind": "audio_attention_boost",
                "name": "audio_attention_boost",
                "enabled": False,
                "gain": 1.6,
                "half_life_s": 10.0,
                "allow_followup_without_wake": False,
            },
        ],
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
    # Legacy alias compatibility
    hk = merged.get("hotkey") or {}
    if "double_rctrl_window_ms" in hk and "double_tap_window_ms" not in (raw.get("hotkey") or {}):
        hk["double_tap_window_ms"] = hk["double_rctrl_window_ms"]
    if "auto_watch" in (raw.get("general") or {}) and "auto_watch" not in (raw.get("perception") or {}):
        merged.setdefault("perception", {})["auto_watch"] = bool(raw["general"]["auto_watch"])
    raw_vc = raw.get("voice") or {}
    if "speak_reply" in raw_vc and "speak_mode" not in raw_vc:
        merged.setdefault("voice", {})["speak_mode"] = "always" if bool(raw_vc.get("speak_reply")) else "auto"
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
    default_p = (gen or {}).get("default_provider")
    if default_p != "none":
        if not isinstance(provs, dict) or not provs:
            errs.append("missing [providers.*] definitions")
        else:
            if default_p and default_p not in provs:
                errs.append(f"general.default_provider='{default_p}' not found in [providers]")
    if isinstance(provs, dict):
        for name, p in provs.items():
            if not isinstance(p, dict):
                errs.append(f"providers.{name} must be a table")
                continue
            if p.get("kind") not in ("openai_compat", "gemini", "relay", "none"):
                errs.append(f"providers.{name}.kind must be 'openai_compat', 'gemini', 'relay', or 'none'")
            if p.get("kind") != "none" and not p.get("base_url"):
                errs.append(f"providers.{name}.base_url is required")
            if p.get("kind") not in ("relay", "none") and not p.get("model"):
                errs.append(f"providers.{name}.model is required")

    pl = cfg.get("peer_link")
    if isinstance(pl, dict):
        dt = pl.get("direct_tools", "desktop")
        if dt not in ("off", "desktop", "all"):
            errs.append("peer_link.direct_tools must be 'off', 'desktop', or 'all'")
        er = pl.get("event_routing", "fast_brain")
        if er not in ("fast_brain", "direct", "both"):
            errs.append("peer_link.event_routing must be 'fast_brain', 'direct', or 'both'")

    dsh = cfg.get("dsh_bridge")
    if isinstance(dsh, dict) and "mailbox_poll_sec" in dsh:
        poll = dsh.get("mailbox_poll_sec")
        if isinstance(poll, bool) or not isinstance(poll, (int, float)) or poll < 0 or poll > 600:
            errs.append("dsh_bridge.mailbox_poll_sec must be between 0 and 600")

    hk = cfg.get("hotkey")
    if isinstance(hk, dict):
        swo = str(hk.get("summon_when_open") or "close").strip().lower()
        if swo not in ("close", "submit"):
            errs.append("hotkey.summon_when_open must be 'close' or 'submit'")

    tts = cfg.get("tts")
    if isinstance(tts, dict) and "default_volume" in tts:
        dv = tts.get("default_volume")
        if isinstance(dv, bool) or not isinstance(dv, (int, float)) or dv < 0.0 or dv > 2.0:
            errs.append("tts.default_volume must be between 0.0 and 2.0")

    vc = cfg.get("voice")
    if isinstance(vc, dict):
        hm = str(vc.get("hotkey_mode") or "hybrid").strip().lower()
        if hm not in ("hybrid", "hold", "toggle"):
            errs.append("voice.hotkey_mode must be 'hybrid', 'hold', or 'toggle'")
        sm = str(vc.get("speak_mode") or "auto").strip().lower()
        if sm not in ("auto", "always", "off"):
            errs.append("voice.speak_mode must be 'auto', 'always', or 'off'")
        ap = str(vc.get("audio_passthrough") or "auto").strip().lower()
        if ap not in ("off", "auto", "always"):
            errs.append("voice.audio_passthrough must be 'off', 'auto', or 'always'")
        mrec = vc.get("max_record_sec", 30.0)
        if isinstance(mrec, bool) or not isinstance(mrec, (int, float)) or mrec < 1.0 or mrec > 120.0:
            errs.append("voice.max_record_sec must be between 1 and 120")
        um = vc.get("utterance_merge_sec", 0.0)
        if isinstance(um, bool) or not isinstance(um, (int, float)) or um < 0.0 or um > 5.0:
            errs.append("voice.utterance_merge_sec must be between 0 and 5")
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
        scalars = [
            (k, v)
            for k, v in tbl.items()
            if not isinstance(v, dict)
            and not (isinstance(v, list) and v and all(isinstance(x, dict) for x in v))
        ]
        table_arrays = [
            (k, v)
            for k, v in tbl.items()
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)
        ]
        subtables = [(k, v) for k, v in tbl.items() if isinstance(v, dict)]
        if prefix and scalars:
            lines.append(f"[{prefix}]")
        for k, v in scalars:
            lines.append(f"{k} = {_toml_val(v)}")
        if prefix and scalars:
            lines.append("")
        for k, items in table_arrays:
            arr_hdr = f"{prefix}.{k}" if prefix else k
            for item in items:
                lines.append(f"[[{arr_hdr}]]")
                for ik, iv in item.items():
                    lines.append(f"{ik} = {_toml_val(iv)}")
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


def resolve_env_secret(env_name: str, root: Path | None = None) -> str:
    """Resolve an API key or auth token from project `.env` first, then process environment."""
    name = (env_name or "").strip()
    if not name:
        return ""
    if root and (root / ".env").exists():
        for ln in (root / ".env").read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            if "=" in s:
                k, v = s.split("=", 1)
                if k.strip() == name:
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
    return os.environ.get(name, "").strip()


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


def resolve_peer_label(cfg: dict[str, Any], hostname: str | None = None) -> str:
    """Resolve stable collision-free Skyboard peer label / mailbox ID.

    - Explicit concrete labels (e.g. ``skyboard-laptop``) are preserved verbatim.
    - Empty or generic ``"skyboard"`` (case-insensitive) derives ``skyboard-<sanitized-hostname>``.
    """
    dsh = (cfg or {}).get("dsh_bridge") or {}
    raw = str(dsh.get("peer_label") or "").strip()
    if raw and raw.lower() != "skyboard":
        return raw
    host = (hostname if hostname is not None else socket.gethostname() or "").strip()
    sanitized = re.sub(r"[^a-z0-9]+", "-", host.lower()).strip("-")
    if len(sanitized) > 24:
        sanitized = sanitized[:24].rstrip("-")
    if not sanitized:
        sanitized = "local"
    return f"skyboard-{sanitized}"


def resolve_mailbox_group(cfg: dict[str, Any]) -> str:
    """Return normalized logical mailbox group name (defaults to ``"skyboard"``)."""
    dsh = (cfg or {}).get("dsh_bridge") or {}
    grp = str(dsh.get("mailbox_group") or "").strip()
    return grp or "skyboard"


def get_config_key(cfg: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for p in [x.strip() for x in dotted_key.split(".") if x.strip()]:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur


def load_merged_schema(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Load core `config_schema.json` and append any plugin-declared `config_schema` fields."""
    core_path = Path(__file__).resolve().parent / "config_schema.json"
    schema = json.loads(core_path.read_text(encoding="utf-8")) if core_path.exists() else {"version": 1, "groups": [], "fields": []}
    groups = list(schema.get("groups") or [])
    fields = list(schema.get("fields") or [])
    group_ids = {g.get("id") for g in groups}

    user_rel = (cfg.get("plugins") or {}).get("user_plugins_dir") or "user_plugins"
    for base in (root / "plugins", root / user_rel):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            mf = child / "plugin.json"
            if not mf.exists():
                continue
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
                p_fields = meta.get("config_schema") or []
                if p_fields:
                    gid = f"plugin_{meta.get('id') or child.name}"
                    if gid not in group_ids:
                        groups.append({
                            "id": gid,
                            "title": f"插件 · {meta.get('name') or child.name}",
                            "description": str(meta.get("description") or ""),
                        })
                        group_ids.add(gid)
                    for pf in p_fields:
                        if isinstance(pf, dict) and pf.get("key"):
                            item = dict(pf)
                            item.setdefault("group", gid)
                            fields.append(item)
            except Exception:
                continue
    return {"version": schema.get("version", 1), "groups": groups, "fields": fields}


def redacted_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of config with raw api_key values masked for safe LLM/user inspection."""
    out = copy.deepcopy(cfg)
    for prov in (out.get("providers") or {}).values():
        if isinstance(prov, dict) and prov.get("api_key"):
            raw = str(prov["api_key"])
            prov["api_key"] = (raw[:4] + "***") if len(raw) > 6 else "***"
    return out
