# -*- coding: utf-8 -*-
"""Pluggable Memory / Intent Tree + Bidirectional DSH Session-Bus Bridge (Fast-Brain <-> Slow-Brain)."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from skyboard.config import resolve_env_secret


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
        self.dsh_cfg: dict[str, Any] = dict(cfg.get("dsh_bridge") or {})

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.dsh_cfg = dict(cfg.get("dsh_bridge") or {})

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
        if self.dsh_cfg.get("enabled") and self.dsh_cfg.get("bus_url") and self.dsh_cfg.get("session_id"):
            stitle = str(self.dsh_cfg.get("session_title") or "").strip()
            sid = str(self.dsh_cfg.get("session_id") or "")
            lbl = f"{stitle} ({sid})" if stitle else sid
            lines.append(f"- [慢脑绑定] 已双向连接 DSH 会话: {lbl}，复杂代码/长任务可调 dsh_send 委派")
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

    # --- Bidirectional DSH Session-Bus HTTP Client ---

    def bridge_info(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.dsh_cfg.get("enabled")),
            "bus_url": str(self.dsh_cfg.get("bus_url") or ""),
            "session_id": str(self.dsh_cfg.get("session_id") or ""),
            "session_title": str(self.dsh_cfg.get("session_title") or ""),
            "peer_label": str(self.dsh_cfg.get("peer_label") or "skyboard"),
        }

    def _dsh_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        tok_env = str(self.dsh_cfg.get("auth_token_env") or "").strip()
        if tok_env:
            tok = resolve_env_secret(tok_env, self.root)
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        return headers

    def _dsh_base_url(self) -> str:
        if not self.dsh_cfg.get("enabled") or not self.dsh_cfg.get("bus_url"):
            raise RuntimeError("dsh_bridge is not enabled or bus_url is empty in skyboard.toml")
        return str(self.dsh_cfg["bus_url"]).rstrip("/")

    def _dsh_request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
        base = self._dsh_base_url()
        url = f"{base}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=self._dsh_headers(), method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": True}

    def list_dsh_sessions(self, *, query: str = "", limit: int = 20) -> dict[str, Any]:
        try:
            params: dict[str, Any] = {"limit": max(1, min(50, int(limit))), "archived": "false"}
            if query.strip():
                params["query"] = query.strip()
            qs = urllib.parse.urlencode(params)
            res = self._dsh_request("GET", f"/sessions?{qs}", timeout=8.0)
            return res if isinstance(res, dict) else {"ok": True, "sessions": []}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def read_dsh_digest(self, *, target_session: str = "", limit_turns: int = 6) -> dict[str, Any]:
        sid = (target_session or str(self.dsh_cfg.get("session_id") or "")).strip()
        if not sid:
            return {"ok": False, "error": "No DSH session_id bound; use /bind or set dsh_bridge.session_id"}
        try:
            qs = urllib.parse.urlencode({"sessionId": sid, "limitTurns": max(1, min(20, int(limit_turns)))})
            return self._dsh_request("GET", f"/digest?{qs}", timeout=8.0)
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def send_to_dsh(
        self,
        text: str,
        *,
        target_session: str = "",
        reply_to: str = "",
        context_note: str = "",
    ) -> dict[str, Any]:
        """Queue a real-time message directly into the bound DSH session (wakes slow-brain immediately)."""
        sid = (target_session or str(self.dsh_cfg.get("session_id") or "")).strip()
        if not sid:
            return {"ok": False, "error": "No DSH session_id bound; use /bind or set dsh_bridge.session_id"}
        msg = (text or "").strip()
        if not msg:
            return {"ok": False, "error": "Empty message text"}
        label = str(self.dsh_cfg.get("peer_label") or "skyboard").strip() or "skyboard"
        full_text = f"[{label} 快脑来信]\n{msg}"
        if context_note.strip():
            full_text += f"\n\n[桌面现场上下文]\n{context_note.strip()}"
        payload: dict[str, Any] = {
            "targetSessionId": sid,
            "text": full_text,
            "fromTitle": label,
            "fromSessionId": label,
        }
        if reply_to.strip():
            payload["replyTo"] = reply_to.strip()
        try:
            res = self._dsh_request("POST", "/send", body=payload, timeout=10.0)
            return {"ok": bool(res.get("ok", True)), "sessionId": sid, "dsh": res}
        except Exception as e:
            return {"ok": False, "sessionId": sid, "error": str(e)}

    def push_to_dsh(self, summary: str, note: str = "", target_session: str = "") -> dict[str, Any]:
        """Save a session summary on DSH session-bus (and optionally notify bound session)."""
        sid = (target_session or str(self.dsh_cfg.get("session_id") or "")).strip()
        body: dict[str, Any] = {
            "summary": f"{summary}\n附言: {note}".strip() if note else summary,
            "tags": ["skyboard"],
        }
        if sid:
            body["sessionId"] = sid
        try:
            res = self._dsh_request("POST", "/summary", body=body, timeout=8.0)
            return {"ok": True, "sessionId": sid, "dsh": res}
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

    def _dsh_send(args: dict[str, Any], ctx: Any) -> dict[str, Any]:
        ctx_note = ""
        if args.get("include_clipboard") and hasattr(ctx, "clipboard_read"):
            cr = ctx.clipboard_read(pull_from_focus=False, start_line=1, max_lines=40, query="")
            if cr.get("kind") == "text" and cr.get("content"):
                ctx_note = f"剪贴板前40行:\n{str(cr['content'])[:1800]}"
        return store.send_to_dsh(
            str(args.get("text") or ""),
            target_session=str(args.get("session_id") or ""),
            reply_to=str(args.get("reply_to") or ""),
            context_note=ctx_note,
        )

    host.register_tool(
        name="dsh_send",
        description=(
            "直接向绑定的主控 DSH 慢脑会话发送实时消息（自动入队唤醒，零轮询）。"
            "遇到重活、复杂改码、跨机任务、或需要向主控会话汇报桌面进度/结果时立刻使用！"
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "发给绑定 DSH 会话的消息、汇报或求助内容"},
                "include_clipboard": {"type": "boolean", "description": "可选：是否顺带附上当前剪贴板文本片段"},
                "session_id": {"type": "string", "description": "可选覆盖目标 DSH 会话 ID（默认发给已绑定会话）"},
                "reply_to": {"type": "string", "description": "可选回复标记"},
            },
            "required": ["text"],
        },
        handler=_dsh_send,
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_read_digest",
        description="读取绑定 DSH 慢脑会话的最近几轮进展摘要，用于对齐双脑上下文。",
        parameters={
            "type": "object",
            "properties": {
                "limit_turns": {"type": "integer", "description": "拉取最近几轮（默认 6）"},
                "session_id": {"type": "string", "description": "可选指定会话 ID"},
            },
        },
        handler=lambda args, _ctx: store.read_dsh_digest(
            target_session=str(args.get("session_id") or ""),
            limit_turns=int(args.get("limit_turns") or 6),
        ),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_handoff",
        description="把当前任务摘要归档写入 DSH session-bus 摘要库（若要实时发消息唤醒慢脑，优先用 dsh_send）。",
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
