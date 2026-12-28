# -*- coding: utf-8 -*-
"""Cross-process reboot continuation envelope (Yuzu-style) & recovery notices."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def write_reboot_envelope(
    state_dir: Path,
    *,
    resume: bool,
    reason: str,
    episode_id: str | None = None,
    goal: str = "",
    handoff: str = "",
    pending_prompt: str = "",
    provider: str = "",
) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    p = state_dir / "reboot_resume.json"
    payload = {
        "ts": time.time(),
        "resume": bool(resume),
        "reason": reason,
        "episode_id": episode_id,
        "goal": goal,
        "handoff": handoff,
        "pending_prompt": pending_prompt,
        "provider": provider,
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def consume_reboot_envelope(state_dir: Path) -> dict[str, Any] | None:
    p = state_dir / "reboot_resume.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        data = None
    try:
        p.unlink(missing_ok=True)
    except Exception:
        pass
    return data if isinstance(data, dict) else None


def consume_recovery_notice(state_dir: Path) -> str | None:
    p = state_dir / "recovery_notice.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        msg = str(data.get("message") or "")
    except Exception:
        msg = "已自动恢复上一次正常配置"
    try:
        p.unlink(missing_ok=True)
    except Exception:
        pass
    return msg or None
