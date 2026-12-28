# -*- coding: utf-8 -*-
"""Pluggable Memory / Intent Tree + optional local/remote DSH Session-Bus bridge."""

from __future__ import annotations

import json
import os
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any


class IntentMemoryStore:
    def __init__(self, root: Path, cfg: dict[str, Any]):
        self.root = root
        self.cfg = cfg
        mem_cfg = cfg.get("memory") or {}
        rel = str(mem_cfg.get("local_dir") or "state/memory")
        self.mem_dir = (root / rel) if not Path(rel).is_absolute() else Path(rel)
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        self.tree_path = self.mem_dir / "intents.json"
        self.events_path = self.mem_dir / "events.jsonl"
        self.dsh_cfg = cfg.get("dsh_bridge") or {}

    def _load(self) -> dict[str, Any]:
        if not self.tree_path.exists():
            return {"nodes": [], "notes": []}
        try:
            data = json.loads(self.tree_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("nodes", [])
                data.setdefault("notes", [])
                return data
        except Exception:
            pass
        return {"nodes": [], "notes": []}

    def _save(self, data: dict[str, Any], event: dict[str, Any]) -> None:
        tmp = self.tree_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.tree_path)
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}, ensure_ascii=False) + "\n")

    def brief_context(self) -> str:
        data = self._load()
        lines: list[str] = []
        active = [n for n in data["nodes"] if n.get("status") in ("running", "debt", "open")][-6:]
        for n in active:
            lines.append(f"- [{n.get('status')}] ({n.get('id')}) {n.get('title')}: {n.get('summary','')[:90]}")
        for note in data["notes"][-4:]:
            lines.append(f"- [note] {note.get('text','')[:100]}")
        return "\n".join(lines)

    def read_all(self, query: str = "") -> dict[str, Any]:
        data = self._load()
        q = query.strip().lower()
        nodes = data["nodes"]
        notes = data["notes"]
        if q:
            nodes = [n for n in nodes if q in json.dumps(n, ensure_ascii=False).lower()]
            notes = [n for n in notes if q in json.dumps(n, ensure_ascii=False).lower()]
        return {"ok": True, "nodes": nodes[-15:], "notes": notes[-15:]}

    def record(
        self,
        *,
        kind: str = "intent",
        node_id: str = "",
        title: str = "",
        summary: str = "",
        status: str = "running",
        user_quote: str = "",
    ) -> dict[str, Any]:
        data = self._load()
        if kind == "note":
            item = {"id": f"M-{uuid.uuid4().hex[:6]}", "text": summary or title, "ts": time.time()}
            data["notes"].append(item)
            self._save(data, {"op": "note", **item})
            return {"ok": True, "saved": item}

        if node_id:
            for n in data["nodes"]:
                if n.get("id") == node_id:
                    if title:
                        n["title"] = title
                    if summary:
                        n["summary"] = summary
                    if status:
                        n["status"] = status
                    n["updated_at"] = time.time()
                    self._save(data, {"op": "update", "id": node_id, "status": status, "summary": summary})
                    return {"ok": True, "updated": n}

        nid = f"I-{uuid.uuid4().hex[:6]}"
        node = {
            "id": nid,
            "title": title or (summary[:16] if summary else "未命名任务"),
            "summary": summary,
            "status": status or "running",
            "user_quote": user_quote,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        data["nodes"].append(node)
        self._save(data, {"op": "create", **node})
        return {"ok": True, "created": node}

    def push_to_dsh(self, summary: str, note: str = "", target_session: str = "") -> dict[str, Any]:
        if not self.dsh_cfg.get("enabled") or not self.dsh_cfg.get("bus_url"):
            return {"ok": False, "error": "dsh_bridge is not enabled in skyboard.toml"}
        base = str(self.dsh_cfg["bus_url"]).rstrip("/")
        sid = target_session or str(self.dsh_cfg.get("session_id") or "")
        body = {"summary": f"{summary}\n附言: {note}".strip() if note else summary, "tags": ["skyboard"]}
        if sid:
            body["sessionId"] = sid
        headers = {"Content-Type": "application/json"}
        tok_env = str(self.dsh_cfg.get("auth_token_env") or "").strip()
        if tok_env and os.environ.get(tok_env):
            headers["Authorization"] = f"Bearer {os.environ[tok_env].strip()}"
        req = urllib.request.Request(
            f"{base}/summary",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                return {"ok": True, "sessionId": sid, "dsh": json.loads(r.read().decode("utf-8"))}
        except Exception as e:
            return {"ok": False, "error": str(e)}


def register(host) -> None:
    store = IntentMemoryStore(host.root, host.cfg)
    host.register_memory(store)

    host.register_tool(
        name="memory_read",
        description="读取长期记忆库与本地意图树（查看未完成长任务、历史笔记和约定）。",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "可选过滤关键词"}},
        },
        handler=lambda args, _ctx: store.read_all(str(args.get("query") or "")),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="memory_record",
        description="写入或更新长期记忆/意图树节点（跨重启、跨会话持续跟踪长任务进度或用户偏好）。",
        parameters={
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["intent", "note"]},
                "node_id": {"type": "string", "description": "更新已有节点时填入 ID"},
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "status": {"type": "string", "enum": ["running", "done", "debt", "open"]},
                "user_quote": {"type": "string"},
            },
            "required": ["summary"],
        },
        handler=lambda args, _ctx: store.record(
            kind=str(args.get("kind") or "intent"),
            node_id=str(args.get("node_id") or ""),
            title=str(args.get("title") or ""),
            summary=str(args.get("summary") or ""),
            status=str(args.get("status") or "running"),
            user_quote=str(args.get("user_quote") or ""),
        ),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_handoff",
        description="把当前任务摘要或需要深思考的重活推送给本地或远程 DSH session-bus。",
        parameters={
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "清晰的任务进展或交接摘要"},
                "note": {"type": "string", "description": "可选附言"},
                "session_id": {"type": "string", "description": "可选目标 DSH 会话 ID"},
            },
            "required": ["summary"],
        },
        handler=lambda args, _ctx: store.push_to_dsh(
            str(args.get("summary") or ""),
            str(args.get("note") or ""),
            str(args.get("session_id") or ""),
        ),
        plugin_id="memory_intent",
    )
