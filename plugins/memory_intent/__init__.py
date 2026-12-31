# -*- coding: utf-8 -*-
"""Pluggable Memory / Intent Tree + Bidirectional DSH Session-Bus, Subagent & Mailbox Bridge."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from skyboard.config import resolve_env_secret, resolve_mailbox_group, resolve_peer_label
from skyboard.mailbox import mail_preview

_VALID_SEND_MODES = ("queue", "steer", "inject")
_VALID_SUBAGENT_PROVIDERS = ("spawn", "fork")
_VALID_SUBAGENT_MODES = ("steer", "queue")


class IntentMemoryStore:
    def __init__(self, root: Path, cfg: dict[str, Any], mailbox: Any = None):
        self.root = root
        self.cfg = cfg
        self.mailbox = mailbox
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
            lines.append(
                f"- [DSH 联动] 已绑定 DSH 会话: {lbl}，可用 dsh_send(mode=queue|steer|inject) / dsh_spawn_subagent / dsh_list_sessions 协作"
            )
        if self.mailbox is not None:
            try:
                unread = int(self.mailbox.unread_count())
                if unread > 0:
                    lines.append(f"- [邮箱] 当前有 {unread} 封未读邮件，按需调 mail_list / mail_read 查收")
            except Exception:
                pass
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
            "peer_label": self._peer_label(),
            "mailbox_group": self._mailbox_group(),
            "mailbox_poll_sec": float(self.dsh_cfg.get("mailbox_poll_sec", 12.0)),
            "mailbox_callback_url": str(self.dsh_cfg.get("mailbox_callback_url") or ""),
        }

    def _peer_label(self) -> str:
        return resolve_peer_label(self.cfg)

    def _mailbox_group(self) -> str:
        return resolve_mailbox_group(self.cfg)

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
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {"ok": True}
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                err_raw = e.read().decode("utf-8", errors="replace")
                err_obj = json.loads(err_raw) if err_raw.strip() else {}
                if isinstance(err_obj, dict):
                    detail = str(err_obj.get("error") or err_obj.get("message") or err_raw[:200])
                else:
                    detail = err_raw[:200]
            except Exception:
                detail = str(e)
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e

    def list_dsh_sessions(
        self,
        *,
        query: str = "",
        workspace: str = "",
        running_only: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        try:
            params: dict[str, Any] = {"limit": max(1, min(50, int(limit or 20))), "archived": "false"}
            if query.strip():
                params["query"] = query.strip()
            if workspace.strip():
                params["workspace"] = workspace.strip()
            if running_only:
                params["running"] = "true"
            qs = urllib.parse.urlencode(params)
            res = self._dsh_request("GET", f"/sessions?{qs}", timeout=8.0)
            if not isinstance(res, dict):
                return {"ok": True, "sessions": []}
            return res
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def list_dsh_peers(self, *, group: str = "") -> dict[str, Any]:
        """List registered peer mailboxes (all or filtered by logical group), tagging self."""
        grp = (group or "").strip()
        try:
            path = "/mailboxes"
            if grp:
                path += "?" + urllib.parse.urlencode({"group": grp})
            res = self._dsh_request("GET", path, timeout=8.0)
            if not isinstance(res, dict):
                res = {"ok": True, "mailboxes": []}
            raw_items = res.get("mailboxes")
            if not isinstance(raw_items, list):
                raw_items = []
            self_id = self._peer_label()
            self_group = self._mailbox_group()
            peers: list[dict[str, Any]] = []
            for m in raw_items:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("mailboxId") or m.get("id") or "").strip()
                item = {
                    "mailboxId": mid,
                    "label": str(m.get("label") or mid),
                    "group": str(m.get("group") or ""),
                    "online": bool(m.get("online", False)),
                    "isSelf": bool(mid and mid == self_id),
                    "lastHumanActiveAt": str(m.get("lastHumanActiveAt") or ""),
                    "lastSeenAt": str(m.get("lastSeenAt") or ""),
                    "boundSessionId": str(m.get("boundSessionId") or ""),
                    "unreadCount": int(m.get("unreadCount") or 0),
                    "meta": dict(m.get("meta")) if isinstance(m.get("meta"), dict) else {},
                }
                peers.append(item)
            groups = res.get("groups") if isinstance(res.get("groups"), dict) else {}
            target_grp = grp or self_group
            grp_info = groups.get(target_grp) if isinstance(groups.get(target_grp), dict) else {}
            return {
                "ok": bool(res.get("ok", True)),
                "selfMailboxId": self_id,
                "selfGroup": self_group,
                "groupFilter": grp,
                "activeMailboxId": str(grp_info.get("activeMailboxId") or ""),
                "peers": peers,
                "mailboxes": peers,
                "groups": groups,
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def list_dsh_workspaces(self) -> dict[str, Any]:
        try:
            res = self._dsh_request("GET", "/workspaces", timeout=8.0)
            return res if isinstance(res, dict) else {"ok": True, "workspaces": []}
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
        thread_id: str = "",
        mode: str = "queue",
        context_note: str = "",
    ) -> dict[str, Any]:
        """Send a message to any DSH session (default: bound session) with mode queue|steer|inject."""
        sid = (target_session or str(self.dsh_cfg.get("session_id") or "")).strip()
        if not sid:
            return {"ok": False, "error": "No DSH session_id bound; pass session_id or bind one via /bind"}
        msg = (text or "").strip()
        if not msg:
            return {"ok": False, "error": "Empty message text"}
        mode_norm = (mode or "queue").strip().lower()
        if mode_norm not in _VALID_SEND_MODES:
            return {"ok": False, "error": f"Invalid mode '{mode}'; expected one of {', '.join(_VALID_SEND_MODES)}"}
        label = self._peer_label()
        full_text = f"[{label}]\n{msg}"
        if context_note.strip():
            full_text += f"\n\n[桌面现场上下文]\n{context_note.strip()}"
        payload: dict[str, Any] = {
            "targetSessionId": sid,
            "text": full_text,
            "fromTitle": label,
            "fromSessionId": label,
            "fromMailbox": label,
            "mode": mode_norm,
        }
        if reply_to.strip():
            payload["replyTo"] = reply_to.strip()
        if thread_id.strip():
            payload["threadId"] = thread_id.strip()
        try:
            res = self._dsh_request("POST", "/send", body=payload, timeout=10.0)
            return {"ok": bool(res.get("ok", True)), "sessionId": sid, "mode": mode_norm, "dsh": res}
        except Exception as e:
            return {"ok": False, "sessionId": sid, "mode": mode_norm, "error": str(e)}

    def spawn_dsh_subagent(
        self,
        prompt: str,
        *,
        description: str = "",
        target_session: str = "",
        provider: str = "spawn",
        notify_parent: bool = True,
        name: str = "",
        agent_preset: str = "",
        cwd: str = "",
        thread_id: str = "",
    ) -> dict[str, Any]:
        """Asynchronously start a DSH subagent bound to a parent session; result lands in Skyboard's mailbox."""
        parent_sid = (target_session or str(self.dsh_cfg.get("session_id") or "")).strip()
        if not parent_sid:
            return {"ok": False, "error": "No DSH parent session_id bound; pass session_id or bind one via /bind"}
        prompt_s = (prompt or "").strip()
        if not prompt_s:
            return {"ok": False, "error": "Empty subagent prompt"}
        prov = (provider or "spawn").strip().lower()
        if prov not in _VALID_SUBAGENT_PROVIDERS:
            return {"ok": False, "error": f"Invalid provider '{provider}'; expected 'spawn' or 'fork'"}
        label = self._peer_label()
        payload: dict[str, Any] = {
            "parentSessionId": parent_sid,
            "prompt": prompt_s,
            "provider": prov,
            "notifyParent": bool(notify_parent),
            "replyMailboxId": label,
            "fromPeer": label,
        }
        if description.strip():
            payload["description"] = description.strip()
        if name.strip():
            payload["name"] = name.strip()
        if agent_preset.strip():
            payload["agentPreset"] = agent_preset.strip()
        if cwd.strip():
            payload["cwd"] = cwd.strip()
        if thread_id.strip():
            payload["threadId"] = thread_id.strip()
        try:
            res = self._dsh_request("POST", "/subagents/start", body=payload, timeout=12.0)
            if isinstance(res, dict):
                return res
            return {"ok": True, "dsh": res}
        except Exception as e:
            return {"ok": False, "parentSessionId": parent_sid, "error": str(e)}

    def list_dsh_subagents(self, *, target_session: str = "") -> dict[str, Any]:
        root_sid = (target_session or str(self.dsh_cfg.get("session_id") or "")).strip()
        if not root_sid:
            return {"ok": False, "error": "No DSH session_id bound; pass session_id or bind one via /bind"}
        try:
            qs = urllib.parse.urlencode({"rootSessionId": root_sid})
            res = self._dsh_request("GET", f"/subagents?{qs}", timeout=8.0)
            return res if isinstance(res, dict) else {"ok": True, "rootSessionId": root_sid, "items": []}
        except Exception as e:
            return {"ok": False, "rootSessionId": root_sid, "error": str(e)}

    def message_dsh_subagent(
        self,
        child_session_id: str,
        message: str,
        *,
        mode: str = "queue",
        thread_id: str = "",
        reply_to: str = "",
    ) -> dict[str, Any]:
        cid = (child_session_id or "").strip()
        txt = (message or "").strip()
        if not cid:
            return {"ok": False, "error": "child_session_id is required"}
        if not txt:
            return {"ok": False, "error": "Empty message"}
        mode_norm = (mode or "queue").strip().lower()
        if mode_norm not in _VALID_SUBAGENT_MODES:
            return {"ok": False, "error": f"Invalid mode '{mode}'; expected 'steer' or 'queue'"}
        label = self._peer_label()
        body: dict[str, Any] = {
            "childSessionId": cid,
            "text": txt,
            "mode": mode_norm,
            "fromMailbox": label,
            "fromTitle": label,
        }
        if thread_id.strip():
            body["threadId"] = thread_id.strip()
        if reply_to.strip():
            body["replyTo"] = reply_to.strip()
        try:
            res = self._dsh_request("POST", "/subagents/prompt", body=body, timeout=10.0)
            return {"ok": bool(res.get("ok", True)), "childSessionId": cid, "mode": mode_norm, "dsh": res}
        except Exception as e:
            return {"ok": False, "childSessionId": cid, "mode": mode_norm, "error": str(e)}

    def interrupt_dsh_subagent(self, child_session_id: str) -> dict[str, Any]:
        cid = (child_session_id or "").strip()
        if not cid:
            return {"ok": False, "error": "child_session_id is required"}
        try:
            res = self._dsh_request(
                "POST",
                "/subagents/interrupt",
                body={"childSessionId": cid},
                timeout=8.0,
            )
            return {"ok": bool(res.get("ok", True)), "childSessionId": cid, "dsh": res}
        except Exception as e:
            return {"ok": False, "childSessionId": cid, "error": str(e)}

    def reply_to_mail(
        self,
        mail_id: str,
        message: str,
        *,
        mode: str = "queue",
        target: str = "sender",
        mailbox: Any = None,
    ) -> dict[str, Any]:
        """Route a reply accurately back to the original DSH session or bound subagent from the mail envelope."""
        mb = mailbox or self.mailbox
        if mb is None:
            return {"ok": False, "error": "Mailbox service is not initialized"}
        msg = (message or "").strip()
        if not msg:
            return {"ok": False, "error": "Empty reply message"}
        mode_norm = (mode or "queue").strip().lower()
        if mode_norm not in _VALID_SUBAGENT_MODES:
            return {"ok": False, "error": f"Invalid mode '{mode}'; expected 'queue' or 'steer'"}
        target_norm = (target or "sender").strip().lower()
        if target_norm not in ("sender", "parent"):
            return {"ok": False, "error": f"Invalid target '{target}'; expected 'sender' or 'parent'"}

        mail, err = mb.resolve_message(mail_id)
        if mail is None:
            return {"ok": False, "error": err}

        from_sid = str(mail.get("fromSessionId") or "").strip()
        parent_sid = str(mail.get("parentSessionId") or "").strip()
        origin_kind = str(mail.get("originKind") or "").strip().lower()
        kind = str(mail.get("kind") or "").strip().lower()
        thread_id = str(mail.get("threadId") or "").strip()

        if target_norm == "parent":
            if not parent_sid:
                return {"ok": False, "error": "该邮件没有 parentSessionId，可改用 target='sender' 回复原发件会话"}
            route_kind = "parent_session"
            routed_to = parent_sid
            send_res = self.send_to_dsh(
                msg,
                target_session=parent_sid,
                reply_to=mail["id"],
                thread_id=thread_id,
                mode=mode_norm,
            )
        elif (origin_kind == "subagent" or kind == "subagent_result") and from_sid:
            route_kind = "subagent"
            routed_to = from_sid
            label = self._peer_label()
            tagged = msg if msg.startswith(f"[{label}]") else f"[{label}]\n{msg}"
            send_res = self.message_dsh_subagent(
                from_sid,
                tagged,
                mode=mode_norm,
                thread_id=thread_id,
                reply_to=mail["id"],
            )
        else:
            dest_sid = from_sid or parent_sid
            if not dest_sid:
                return {"ok": False, "error": "该邮件缺少可回信的 fromSessionId / parentSessionId"}
            route_kind = "session"
            routed_to = dest_sid
            send_res = self.send_to_dsh(
                msg,
                target_session=dest_sid,
                reply_to=mail["id"],
                thread_id=thread_id,
                mode=mode_norm,
            )

        if not send_res.get("ok"):
            return {
                "ok": False,
                "mail_id": mail["id"],
                "route_kind": route_kind,
                "routed_to": routed_to,
                "mode": mode_norm,
                "error": send_res.get("error") or "Reply delivery failed",
                "dsh": send_res,
            }

        mb.ack_messages(mail_ids=[mail["id"]], sync_remote_ack=True)
        return {
            "ok": True,
            "mail_id": mail["id"],
            "route_kind": route_kind,
            "routed_to": routed_to,
            "mode": mode_norm,
            "threadId": thread_id,
            "dsh": send_res,
        }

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
    store = IntentMemoryStore(host.root, host.cfg, mailbox=getattr(host, "mailbox", None))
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
            thread_id=str(args.get("thread_id") or ""),
            mode=str(args.get("mode") or "queue"),
            context_note=ctx_note,
        )

    host.register_tool(
        name="dsh_send",
        description=(
            "向 DSH 会话或其它 Skyboard 设备发送消息（默认已绑定会话），自动携带本机来源以便对方原路回信。"
            "session_id 可填任意 DSH 会话 ID、对端设备邮箱 ID（如 skyboard-desktop）、当前最活跃设备（active:skyboard）或广播全组（group:skyboard）。"
            "支持 mode: 'queue'（排队等当前轮结束，默认）、'steer'（运行中下一 step 插话，不打断当前步）、'inject'（静默注入上下文）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "发给目标 DSH 会话或对端 Skyboard 的消息、汇报或指令"},
                "mode": {
                    "type": "string",
                    "enum": ["queue", "steer", "inject"],
                    "description": "投递模式：queue=排队(默认)，steer=运行中下一 step 插话不打断当前步，inject=静默注入",
                },
                "session_id": {
                    "type": "string",
                    "description": "可选：目标 DSH 会话 ID、具体 Skyboard 邮箱 ID（如 skyboard-desktop）、active:skyboard（最近活跃设备）或 group:skyboard（广播全组）；省略则发给已绑定会话",
                },
                "reply_to": {"type": "string", "description": "可选回复关联 ID"},
                "thread_id": {"type": "string", "description": "可选会话主题线索 ID"},
                "include_clipboard": {"type": "boolean", "description": "可选：是否顺带附上当前剪贴板文本片段"},
            },
            "required": ["text"],
        },
        handler=_dsh_send,
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_list_peers",
        description="列出同组或全部已注册 Skyboard 设备（标清本机、在线态、最后活跃时间、当前绑定会话与未读数）。",
        parameters={
            "type": "object",
            "properties": {
                "group": {"type": "string", "description": "可选逻辑分组名（如 skyboard）；留空列出全部"},
            },
        },
        handler=lambda args, _ctx: store.list_dsh_peers(group=str(args.get("group") or "")),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_list_sessions",
        description="列出活跃的 DSH 会话（含工作区、标题与 running 运行状态），用于发现其它会话或判断对方是否正忙。",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "可选关键词过滤（匹配标题/工作区/ID）"},
                "workspace": {"type": "string", "description": "可选按工作区路径过滤"},
                "running_only": {"type": "boolean", "description": "仅列出当前正在运行的会话"},
                "limit": {"type": "integer", "description": "最多返回条数（默认 20）"},
            },
        },
        handler=lambda args, _ctx: store.list_dsh_sessions(
            query=str(args.get("query") or ""),
            workspace=str(args.get("workspace") or ""),
            running_only=bool(args.get("running_only", False)),
            limit=int(args.get("limit") or 20),
        ),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_read_digest",
        description="读取指定或绑定 DSH 会话的最近几轮进展摘要，用于对齐上下文。",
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
        description="把当前任务摘要归档写入 DSH session-bus 摘要库（若要实时发消息通知对方，优先用 dsh_send）。",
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

    host.register_tool(
        name="dsh_spawn_subagent",
        description=(
            "异步启动一个挂载在绑定（或指定）DSH 会话下的子代理（秒返不阻塞），"
            "完成后结果自动投递到 Skyboard 邮箱。当主会话正忙或有独立长任务时优先使用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "交给子代理的清晰目标与必要上下文"},
                "description": {"type": "string", "description": "可选短标题（3-8 字）"},
                "session_id": {"type": "string", "description": "可选父 DSH 会话 ID（默认当前绑定会话）"},
                "provider": {"type": "string", "enum": ["spawn", "fork"], "description": "spawn=干净子代理(默认)，fork=继承父会话历史"},
                "notify_parent": {"type": "boolean", "description": "完成后是否同时通知父会话（默认 true）"},
                "name": {"type": "string", "description": "可选子代理短名（小写字母/数字/连字符）"},
                "agent_preset": {"type": "string", "description": "可选预设（如 standard/ptc/minimal）"},
                "thread_id": {"type": "string", "description": "可选线索 ID"},
            },
            "required": ["prompt"],
        },
        handler=lambda args, _ctx: store.spawn_dsh_subagent(
            str(args.get("prompt") or ""),
            description=str(args.get("description") or ""),
            target_session=str(args.get("session_id") or ""),
            provider=str(args.get("provider") or "spawn"),
            notify_parent=bool(args.get("notify_parent", True)),
            name=str(args.get("name") or ""),
            agent_preset=str(args.get("agent_preset") or ""),
            thread_id=str(args.get("thread_id") or ""),
        ),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_list_subagents",
        description="查看指定或当前绑定 DSH 会话下所有挂载的子代理及其运行状态。",
        parameters={
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "可选父 DSH 会话 ID（默认当前绑定会话）"},
            },
        },
        handler=lambda args, _ctx: store.list_dsh_subagents(
            target_session=str(args.get("session_id") or ""),
        ),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_subagent_message",
        description="向正在运行或已暂停的绑定 DSH 子代理发送续聊或插话消息。",
        parameters={
            "type": "object",
            "properties": {
                "child_session_id": {"type": "string", "description": "目标子代理的 childSessionId"},
                "message": {"type": "string", "description": "消息内容"},
                "mode": {"type": "string", "enum": ["steer", "queue"], "description": "steer=运行中插话，queue=排队/续聊(默认)"},
            },
            "required": ["child_session_id", "message"],
        },
        handler=lambda args, _ctx: store.message_dsh_subagent(
            str(args.get("child_session_id") or ""),
            str(args.get("message") or ""),
            mode=str(args.get("mode") or "queue"),
        ),
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="dsh_subagent_interrupt",
        description="中止指定绑定 DSH 子代理的当前执行轮次。",
        parameters={
            "type": "object",
            "properties": {
                "child_session_id": {"type": "string", "description": "要中止的子代理 childSessionId"},
            },
            "required": ["child_session_id"],
        },
        handler=lambda args, _ctx: store.interrupt_dsh_subagent(
            str(args.get("child_session_id") or ""),
        ),
        plugin_id="memory_intent",
    )

    # --- Local Persistent Mailbox Tools ---

    def _mail_list(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        mb = store.mailbox or getattr(host, "mailbox", None)
        if mb is None:
            return {"ok": False, "error": "Mailbox service is not initialized"}
        unread_only = bool(args.get("unread_only", True))
        limit = int(args.get("limit") or 20)
        from_session = str(args.get("from_session") or "")
        rows = mb.list_messages(unread_only=unread_only, limit=limit, from_session=from_session)
        compact = [
            {
                "id": m["id"],
                "ts": m["ts"],
                "kind": m["kind"],
                "originKind": m["originKind"],
                "fromSessionId": m["fromSessionId"],
                "fromTitle": m["fromTitle"],
                "parentSessionId": m["parentSessionId"],
                "threadId": m["threadId"],
                "subject": m["subject"],
                "preview": mail_preview(m, 140),
                "read": m["read"],
                "acked": m["acked"],
            }
            for m in rows
        ]
        return {
            "ok": True,
            "unread_count": mb.unread_count(),
            "total_count": mb.total_count(),
            "count": len(compact),
            "messages": compact,
        }

    def _mail_read(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        mb = store.mailbox or getattr(host, "mailbox", None)
        if mb is None:
            return {"ok": False, "error": "Mailbox service is not initialized"}
        return mb.read_message(
            str(args.get("mail_id") or ""),
            mark_read=bool(args.get("mark_read", True)),
            sync_remote_ack=True,
        )

    def _mail_reply(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        mb = store.mailbox or getattr(host, "mailbox", None)
        return store.reply_to_mail(
            str(args.get("mail_id") or ""),
            str(args.get("message") or ""),
            mode=str(args.get("mode") or "queue"),
            target=str(args.get("target") or "sender"),
            mailbox=mb,
        )

    def _mail_ack(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        mb = store.mailbox or getattr(host, "mailbox", None)
        if mb is None:
            return {"ok": False, "error": "Mailbox service is not initialized"}
        raw_ids = args.get("mail_ids")
        mail_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else []
        return mb.ack_messages(
            mail_ids=mail_ids,
            all_messages=bool(args.get("all", False)),
            sync_remote_ack=True,
        )

    host.register_tool(
        name="mail_list",
        description="列出 Skyboard 本地邮箱中的未读或最近邮件（默认仅未读），返回发件人、来源与预览。",
        parameters={
            "type": "object",
            "properties": {
                "unread_only": {"type": "boolean", "description": "仅看未读邮件（默认 true）"},
                "limit": {"type": "integer", "description": "最多返回条数（默认 20）"},
                "from_session": {"type": "string", "description": "可选按发件会话 ID 或标题过滤"},
            },
        },
        handler=_mail_list,
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="mail_read",
        description="按 mail_id（支持唯一短前缀）读取完整邮件正文与路由信封，默认标为已读并同步 ack DSH。",
        parameters={
            "type": "object",
            "properties": {
                "mail_id": {"type": "string", "description": "邮件 ID 或唯一短前缀"},
                "mark_read": {"type": "boolean", "description": "是否标记已读并 ack（默认 true）"},
            },
            "required": ["mail_id"],
        },
        handler=_mail_read,
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="mail_reply",
        description="按邮件原信封自动精准回信给原 DSH 会话或原绑定子代理（绝不串线），回复后自动标已读。",
        parameters={
            "type": "object",
            "properties": {
                "mail_id": {"type": "string", "description": "要回复的邮件 ID 或唯一短前缀"},
                "message": {"type": "string", "description": "回信正文"},
                "mode": {"type": "string", "enum": ["queue", "steer"], "description": "queue=排队(默认)，steer=运行中插话"},
                "target": {"type": "string", "enum": ["sender", "parent"], "description": "sender=原发件会话/子代理(默认)，parent=子代理所属父会话"},
            },
            "required": ["mail_id", "message"],
        },
        handler=_mail_reply,
        plugin_id="memory_intent",
    )

    host.register_tool(
        name="mail_ack",
        description="将指定邮件或全部未读邮件标记为已读并同步 ack DSH 邮箱。",
        parameters={
            "type": "object",
            "properties": {
                "mail_ids": {"type": "array", "items": {"type": "string"}, "description": "要确认的邮件 ID 列表"},
                "all": {"type": "boolean", "description": "为 true 时确认全部未读邮件"},
            },
        },
        handler=_mail_ack,
        plugin_id="memory_intent",
    )
