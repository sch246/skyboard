# -*- coding: utf-8 -*-
"""
Skyboard Local Persistent Mailbox & Push/Pull Dual-Track Sync with DSH Session-Bus.

Design invariants:
- Persists envelopes to `state/mailbox/messages.jsonl` + read/ack metadata to `state/mailbox/state.json`.
- Idempotent deduplication by `mail.id` across both real-time Peer-Link push and background DSH pull.
- Non-intrusive: ingesting mail NEVER grabs `_agent_lock`, NEVER triggers screenshots, NEVER mutates
  the active LLM context prefix, and NEVER overwrites the top HUD main banner.
"""

from __future__ import annotations

import ctypes
import ipaddress
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from skyboard.config import resolve_env_secret, resolve_mailbox_group, resolve_peer_label

_VALID_KINDS = ("message", "subagent_result", "system")
_VALID_ORIGIN_KINDS = ("session", "subagent", "external")
_MAX_MESSAGES_BEFORE_COMPACT = 2000
_COMPACT_KEEP_COUNT = 1500


def _format_ts(val: Any) -> str:
    if isinstance(val, (int, float)) and val > 0:
        sec = val / 1000.0 if val > 1e11 else float(val)
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
        except Exception:
            pass
    if isinstance(val, str) and val.strip():
        return val.strip()
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize_envelope(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize incoming mail dict (camelCase or snake_case) into canonical MailEnvelope."""
    if not isinstance(raw, dict):
        raw = {"text": str(raw)}

    mail_id = str(raw.get("id") or raw.get("mailId") or raw.get("mail_id") or "").strip()
    if not mail_id:
        mail_id = f"mail-{uuid.uuid4().hex[:12]}"

    kind = str(raw.get("kind") or "message").strip().lower()
    if kind not in _VALID_KINDS:
        kind = "message"

    from_sid = str(raw.get("fromSessionId") or raw.get("from_session_id") or "").strip()
    from_title = str(
        raw.get("fromTitle")
        or raw.get("from_title")
        or raw.get("from")
        or raw.get("sender")
        or ""
    ).strip()
    from_ws = str(raw.get("fromWorkspace") or raw.get("from_workspace") or "").strip()
    parent_sid = str(raw.get("parentSessionId") or raw.get("parent_session_id") or "").strip()

    origin_kind = str(raw.get("originKind") or raw.get("origin_kind") or "").strip().lower()
    if origin_kind not in _VALID_ORIGIN_KINDS:
        if kind == "subagent_result":
            origin_kind = "subagent"
        elif from_sid:
            origin_kind = "session"
        else:
            origin_kind = "external"

    thread_id = str(raw.get("threadId") or raw.get("thread_id") or "").strip()
    reply_to = str(raw.get("replyTo") or raw.get("reply_to") or "").strip()
    subject = str(raw.get("subject") or "").strip()
    text = str(raw.get("text") if raw.get("text") is not None else (raw.get("body") or raw.get("message") or ""))
    meta = dict(raw["meta"]) if isinstance(raw.get("meta"), dict) else {}

    read_flag = bool(raw.get("read", False))
    acked_flag = bool(raw.get("acked", False))
    if acked_flag:
        read_flag = True

    ts = _format_ts(raw.get("ts") or raw.get("createdAt") or raw.get("created_at"))

    return {
        "id": mail_id,
        "ts": ts,
        "kind": kind,
        "fromSessionId": from_sid,
        "fromTitle": from_title,
        "fromWorkspace": from_ws,
        "parentSessionId": parent_sid,
        "originKind": origin_kind,
        "threadId": thread_id,
        "replyTo": reply_to,
        "subject": subject,
        "text": text,
        "meta": meta,
        "read": read_flag,
        "acked": acked_flag,
    }


def short_mail_id(mail_id: str) -> str:
    """Return a compact, collision-resistant display ID (prefers trailing random suffix for DSH `mail_<ts>_<hex>`)."""
    mid = (mail_id or "").strip()
    if len(mid) <= 10:
        return mid
    if "_" in mid:
        tail = mid.rsplit("_", 1)[-1]
        if len(tail) >= 6:
            return tail[:10]
    return mid[-8:]


def sender_display(mail: dict[str, Any]) -> str:
    """Concise human-readable sender label for toasts and palette rows."""
    title = str(mail.get("fromTitle") or "").strip()
    sid = str(mail.get("fromSessionId") or "").strip()
    if title:
        return title[:24]
    if sid:
        return sid[:14]
    return "DSH"


def mail_preview(mail: dict[str, Any], max_len: int = 80) -> str:
    """Single-line compact preview prioritizing subject or first non-empty text line."""
    subj = str(mail.get("subject") or "").strip()
    body = str(mail.get("text") or "").strip()
    first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
    raw = f"{subj}: {first_line}" if (subj and first_line and subj not in first_line) else (subj or first_line or "(空内容)")
    raw = " ".join(raw.split())
    if len(raw) > max_len:
        return raw[: max(1, max_len - 1)] + "…"
    return raw


_HEARTBEAT_INTERVAL_SEC = 30.0
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_PRIVATE_V4_NETS = (
    _TAILSCALE_CGNAT,
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def _is_loopback_host(host: str) -> bool:
    return (host or "").strip().lower() in ("127.0.0.1", "localhost", "::1")


def _is_wildcard_host(host: str) -> bool:
    return (host or "").strip().lower() in ("0.0.0.0", "::", "[::]")


def _is_tailscale_or_private_ipv4(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address((ip_str or "").strip())
    except ValueError:
        return False
    if ip.version != 4 or ip.is_loopback:
        return False
    return any(ip in net for net in _PRIVATE_V4_NETS)


def _probe_route_ipv4(bus_host: str, bus_port: int) -> str:
    """Zero-packet OS routing table probe to find the local egress IPv4 toward bus_host."""
    host = (bus_host or "").strip()
    if not host:
        return ""
    sock: socket.socket | None = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect((host, max(1, min(65535, int(bus_port or 80)))))
        local_ip = str(sock.getsockname()[0] or "").strip()
        return local_ip if _is_tailscale_or_private_ipv4(local_ip) else ""
    except Exception:
        return ""
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def _probe_tailscale_ipv4(timeout: float = 1.5) -> str:
    """Lightweight one-shot `tailscale ip -4` fallback (silently ignored when absent)."""
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "check": False,
        }
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if no_win:
            kwargs["creationflags"] = no_win
        proc = subprocess.run(["tailscale", "ip", "-4"], **kwargs)
        if proc.returncode != 0:
            return ""
        for ln in (proc.stdout or "").splitlines():
            cand = ln.strip()
            if _is_tailscale_or_private_ipv4(cand):
                return cand
    except Exception:
        return ""
    return ""


def _windows_last_input_ts() -> float:
    """Return system-wide last keyboard/mouse input unix timestamp on Windows (0.0 elsewhere)."""
    if os.name != "nt" or not hasattr(ctypes, "windll"):
        return 0.0
    try:
        import ctypes.wintypes as wt

        class _LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", wt.UINT), ("dwTime", wt.DWORD)]

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
        user32.GetLastInputInfo.restype = wt.BOOL
        kernel32.GetTickCount.argtypes = []
        kernel32.GetTickCount.restype = wt.DWORD

        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(lii)):
            return 0.0
        now_tick = int(kernel32.GetTickCount()) & 0xFFFFFFFF
        idle_ms = (now_tick - int(lii.dwTime)) & 0xFFFFFFFF
        return time.time() - (idle_ms / 1000.0)
    except Exception:
        return 0.0


def _to_iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class MailboxService:
    """Thread-safe local JSONL mailbox store + optional background DSH push/pull syncer."""

    def __init__(
        self,
        root: Path,
        cfg: dict[str, Any],
        *,
        on_new_mail: Callable[[dict[str, Any], int, int], None] | None = None,
        on_unread_changed: Callable[[int], None] | None = None,
    ):
        self.root = root
        self.cfg = cfg
        self._on_new_mail = on_new_mail
        self._on_unread_changed = on_unread_changed

        self.mailbox_dir = root / "state" / "mailbox"
        self.mailbox_dir.mkdir(parents=True, exist_ok=True)
        self.messages_path = self.mailbox_dir / "messages.jsonl"
        self.state_path = self.mailbox_dir / "state.json"

        self._lock = threading.RLock()
        self._messages: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self._read_ids: set[str] = set()
        self._acked_ids: set[str] = set()
        self._load_from_disk()

        # Background sync & human-activity state
        self._stop_ev = threading.Event()
        self._wake_ev = threading.Event()
        self._sync_thread: threading.Thread | None = None
        self._registered_key: tuple[str, str, str, str] | None = None
        self._tailscale_ip_cache: str | None = None
        self._tailscale_ip_probe_ts: float = 0.0
        self._last_human_active_ts: float = 0.0
        self._last_heartbeat_ts: float = 0.0
        self._last_pull_ts: float = 0.0
        self._consecutive_failures = 0
        self._last_sync_error: str = ""
        self._last_sync_ts: float = 0.0

    # --- Persistence ---

    def _load_from_disk(self) -> None:
        with self._lock:
            self._messages = []
            self._by_id = {}
            self._read_ids = set()
            self._acked_ids = set()

            if self.state_path.exists():
                try:
                    st = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
                    if isinstance(st, dict):
                        self._read_ids = {str(x) for x in (st.get("read") or []) if x}
                        self._acked_ids = {str(x) for x in (st.get("acked") or []) if x}
                        self._read_ids.update(self._acked_ids)
                except Exception:
                    pass

            if self.messages_path.exists():
                try:
                    for ln in self.messages_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            raw = json.loads(ln)
                        except Exception:
                            continue
                        if not isinstance(raw, dict):
                            continue
                        env = normalize_envelope(raw)
                        mid = env["id"]
                        if mid in self._by_id:
                            # Merge read/acked monotonicity if duplicated on disk
                            existing = self._by_id[mid]
                            if env["read"]:
                                existing["read"] = True
                                self._read_ids.add(mid)
                            if env["acked"]:
                                existing["acked"] = True
                                existing["read"] = True
                                self._acked_ids.add(mid)
                                self._read_ids.add(mid)
                            continue
                        if mid in self._acked_ids or env["acked"]:
                            env["acked"] = True
                            env["read"] = True
                            self._acked_ids.add(mid)
                            self._read_ids.add(mid)
                        elif mid in self._read_ids or env["read"]:
                            env["read"] = True
                            self._read_ids.add(mid)
                        self._by_id[mid] = env
                        self._messages.append(env)
                except Exception:
                    pass

    def _save_state_locked(self) -> None:
        self.mailbox_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "read": sorted(self._read_ids),
            "acked": sorted(self._acked_ids),
            "updated_at": time.time(),
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _append_message_locked(self, env: dict[str, Any]) -> None:
        self.mailbox_dir.mkdir(parents=True, exist_ok=True)
        with self.messages_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(env, ensure_ascii=False) + "\n")
        if len(self._messages) > _MAX_MESSAGES_BEFORE_COMPACT:
            self._compact_locked()

    def _compact_locked(self) -> None:
        self._messages = self._messages[-_COMPACT_KEEP_COUNT:]
        keep_ids = {m["id"] for m in self._messages}
        self._by_id = {m["id"]: m for m in self._messages}
        self._read_ids.intersection_update(keep_ids)
        self._acked_ids.intersection_update(keep_ids)
        tmp = self.messages_path.with_suffix(".jsonl.tmp")
        tmp.write_text(
            "\n".join(json.dumps(m, ensure_ascii=False) for m in self._messages) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.messages_path)
        self._save_state_locked()

    # --- Local Operations ---

    def unread_count(self) -> int:
        with self._lock:
            return sum(1 for m in self._messages if not m.get("read"))

    def total_count(self) -> int:
        with self._lock:
            return len(self._messages)

    def status_info(self) -> dict[str, Any]:
        return {
            "mailbox_id": self.mailbox_id(),
            "group": self.mailbox_group(),
            "bound_session_id": self.bound_session_id(),
            "last_human_active_at": self.get_last_human_active_iso(),
            "unread": self.unread_count(),
            "total": self.total_count(),
            "registered": self._registered_key is not None,
            "last_sync_ts": self._last_sync_ts,
            "last_sync_error": self._last_sync_error,
        }

    def ingest(self, raw: dict[str, Any], *, notify: bool = True) -> tuple[dict[str, Any], bool]:
        """Idempotently ingest a single mail envelope. Returns `(envelope, is_new)`."""
        env = normalize_envelope(raw)
        mid = env["id"]
        with self._lock:
            if mid in self._by_id:
                return dict(self._by_id[mid]), False
            if mid in self._acked_ids or env["acked"]:
                env["acked"] = True
                env["read"] = True
                self._acked_ids.add(mid)
                self._read_ids.add(mid)
            elif mid in self._read_ids or env["read"]:
                env["read"] = True
                self._read_ids.add(mid)
            self._by_id[mid] = env
            self._messages.append(env)
            self._append_message_locked(env)
            if env["read"] or env["acked"]:
                self._save_state_locked()
            unread = sum(1 for m in self._messages if not m.get("read"))
            snapshot = dict(env)

        if notify:
            if self._on_unread_changed is not None:
                try:
                    self._on_unread_changed(unread)
                except Exception:
                    pass
            if not snapshot.get("read") and self._on_new_mail is not None:
                try:
                    self._on_new_mail(snapshot, unread, 1)
                except Exception:
                    pass
        return snapshot, True

    def ingest_batch(self, raw_items: list[dict[str, Any]], *, notify: bool = True) -> list[dict[str, Any]]:
        """Idempotently ingest multiple envelopes and fire at most one UI toast for the batch."""
        newly_added: list[dict[str, Any]] = []
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            env, is_new = self.ingest(raw, notify=False)
            if is_new:
                newly_added.append(env)
        if not newly_added:
            return []
        unread = self.unread_count()
        if notify:
            if self._on_unread_changed is not None:
                try:
                    self._on_unread_changed(unread)
                except Exception:
                    pass
            unread_new = [m for m in newly_added if not m.get("read")]
            if unread_new and self._on_new_mail is not None:
                try:
                    self._on_new_mail(unread_new[-1], unread, len(unread_new))
                except Exception:
                    pass
        return newly_added

    def list_messages(
        self,
        *,
        unread_only: bool = False,
        limit: int = 20,
        from_session: str = "",
    ) -> list[dict[str, Any]]:
        lim = max(1, min(100, int(limit or 20)))
        fs_q = (from_session or "").strip().lower()
        with self._lock:
            out: list[dict[str, Any]] = []
            for m in reversed(self._messages):
                if unread_only and m.get("read"):
                    continue
                if fs_q:
                    hay = " ".join([
                        str(m.get("fromSessionId") or ""),
                        str(m.get("parentSessionId") or ""),
                        str(m.get("fromTitle") or ""),
                    ]).lower()
                    if fs_q not in hay:
                        continue
                out.append(dict(m))
                if len(out) >= lim:
                    break
            return out

    def resolve_message(self, mail_id: str) -> tuple[dict[str, Any] | None, str]:
        """Resolve exact mail ID or unique prefix/suffix (case-insensitive). Returns (mail, error)."""
        q = (mail_id or "").strip()
        if not q:
            return None, "mail_id is required"
        with self._lock:
            if q in self._by_id:
                return dict(self._by_id[q]), ""
            q_low = q.lower()
            matches = [
                m for m in reversed(self._messages)
                if m["id"].lower().startswith(q_low) or m["id"].lower().endswith(q_low)
            ]
            if len(matches) == 1:
                return dict(matches[0]), ""
            if len(matches) > 1:
                sample = ", ".join(short_mail_id(m["id"]) for m in matches[:4])
                return None, f"Ambiguous mail_id '{q}' matches {len(matches)} messages (try suffix/full ID: {sample})"
            return None, f"Mail not found: {q}"

    def read_message(self, mail_id: str, *, mark_read: bool = True, sync_remote_ack: bool = True) -> dict[str, Any]:
        mail, err = self.resolve_message(mail_id)
        if mail is None:
            return {"ok": False, "error": err}
        mid = mail["id"]
        if mark_read:
            changed = False
            unread = 0
            with self._lock:
                rec = self._by_id.get(mid)
                if rec is not None:
                    if not rec.get("read") or not rec.get("acked"):
                        rec["read"] = True
                        rec["acked"] = True
                        self._read_ids.add(mid)
                        self._acked_ids.add(mid)
                        self._save_state_locked()
                        changed = True
                    mail = dict(rec)
                unread = sum(1 for m in self._messages if not m.get("read"))
            if changed:
                if self._on_unread_changed is not None:
                    try:
                        self._on_unread_changed(unread)
                    except Exception:
                        pass
                if sync_remote_ack:
                    self.ack_remote_async(mail_ids=[mid])
        return {"ok": True, "mail": mail, "unread_count": self.unread_count()}

    def ack_messages(
        self,
        *,
        mail_ids: list[str] | None = None,
        all_messages: bool = False,
        sync_remote_ack: bool = True,
    ) -> dict[str, Any]:
        acked_now: list[str] = []
        not_found: list[str] = []
        with self._lock:
            if all_messages:
                for m in self._messages:
                    if not m.get("read") or not m.get("acked"):
                        m["read"] = True
                        m["acked"] = True
                        self._read_ids.add(m["id"])
                        self._acked_ids.add(m["id"])
                        acked_now.append(m["id"])
            else:
                for raw_id in (mail_ids or []):
                    q = str(raw_id or "").strip()
                    if not q:
                        continue
                    target = self._by_id.get(q)
                    if target is None:
                        q_low = q.lower()
                        cands = [
                            m for m in reversed(self._messages)
                            if m["id"].lower().startswith(q_low) or m["id"].lower().endswith(q_low)
                        ]
                        if len(cands) == 1:
                            target = cands[0]
                    if target is None:
                        not_found.append(q)
                        continue
                    if not target.get("read") or not target.get("acked"):
                        target["read"] = True
                        target["acked"] = True
                        self._read_ids.add(target["id"])
                        self._acked_ids.add(target["id"])
                        acked_now.append(target["id"])
            if acked_now:
                self._save_state_locked()
            unread = sum(1 for m in self._messages if not m.get("read"))

        if acked_now and self._on_unread_changed is not None:
            try:
                self._on_unread_changed(unread)
            except Exception:
                pass

        if sync_remote_ack and (all_messages or acked_now):
            self.ack_remote_async(mail_ids=None if all_messages else acked_now, all_messages=all_messages)

        res: dict[str, Any] = {
            "ok": True,
            "acked_ids": acked_now,
            "acked_count": len(acked_now),
            "unread_count": unread,
        }
        if not_found:
            res["not_found"] = not_found
        return res

    # --- DSH Bridge Config & HTTP Sync ---

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self._registered_key = None
        self._tailscale_ip_cache = None
        self._consecutive_failures = 0
        self._wake_ev.set()

    def mailbox_id(self) -> str:
        return resolve_peer_label(self.cfg)

    def mailbox_group(self) -> str:
        return resolve_mailbox_group(self.cfg)

    def bound_session_id(self) -> str:
        dsh = self.cfg.get("dsh_bridge") or {}
        return str(dsh.get("session_id") or "").strip()

    def mark_human_active(self, ts: float | None = None) -> None:
        val = float(ts if ts is not None else time.time())
        with self._lock:
            if val > self._last_human_active_ts:
                self._last_human_active_ts = val

    def get_last_human_active_iso(self) -> str:
        with self._lock:
            local_ts = self._last_human_active_ts
        sys_ts = _windows_last_input_ts()
        best = max(local_ts, sys_ts)
        if best <= 0.0:
            return ""
        return _to_iso_utc(best)

    def _dsh_enabled(self) -> bool:
        dsh = self.cfg.get("dsh_bridge") or {}
        return bool(dsh.get("enabled")) and bool(str(dsh.get("bus_url") or "").strip())

    def _dsh_base_url(self) -> str:
        dsh = self.cfg.get("dsh_bridge") or {}
        return str(dsh.get("bus_url") or "").strip().rstrip("/")

    def _poll_interval_sec(self) -> float:
        dsh = self.cfg.get("dsh_bridge") or {}
        raw = dsh.get("mailbox_poll_sec", 12.0)
        try:
            val = float(raw)
        except Exception:
            val = 12.0
        if val <= 0:
            return 0.0
        return max(3.0, min(600.0, val))

    def _peer_token(self) -> str:
        pl = self.cfg.get("peer_link") or {}
        tok_env = str(pl.get("auth_token_env") or "SKYBOARD_PEER_TOKEN").strip()
        tok = resolve_env_secret(tok_env, self.root) if tok_env else ""
        if not tok:
            tok = str(pl.get("auth_token") or "").strip()
        return tok

    def _cached_tailscale_ip(self) -> str:
        now = time.time()
        if self._tailscale_ip_cache:
            return self._tailscale_ip_cache
        if self._tailscale_ip_cache is None or (now - self._tailscale_ip_probe_ts) >= 60.0:
            self._tailscale_ip_probe_ts = now
            self._tailscale_ip_cache = _probe_tailscale_ipv4(timeout=1.5)
        return self._tailscale_ip_cache

    def _resolve_callback(self) -> tuple[str, str]:
        """Return (callbackUrl, callbackToken). Auto-discovers loopback or Tailscale/LAN IP safely."""
        dsh = self.cfg.get("dsh_bridge") or {}
        pl = self.cfg.get("peer_link") or {}
        explicit = str(dsh.get("mailbox_callback_url") or "").strip()
        tok = self._peer_token()

        cb_url = explicit
        if not cb_url and bool(pl.get("enabled", True)):
            pl_host = str(pl.get("host") or "127.0.0.1").strip()
            pl_port = max(1024, min(65535, int(pl.get("port") or 18765)))
            parsed_bus = urllib.parse.urlparse(self._dsh_base_url())
            bus_host = (parsed_bus.hostname or "").strip()
            bus_port = parsed_bus.port or (443 if parsed_bus.scheme == "https" else 80)

            if _is_loopback_host(bus_host) and (_is_loopback_host(pl_host) or _is_wildcard_host(pl_host)):
                cb_url = f"http://127.0.0.1:{pl_port}/api/mailbox/push"
            elif _is_tailscale_or_private_ipv4(pl_host) and bus_host and tok:
                cb_url = f"http://{pl_host}:{pl_port}/api/mailbox/push"
            elif _is_wildcard_host(pl_host) and bus_host and not _is_loopback_host(bus_host) and tok:
                ip = _probe_route_ipv4(bus_host, bus_port)
                if not ip:
                    ip = self._cached_tailscale_ip()
                if ip and _is_tailscale_or_private_ipv4(ip):
                    cb_url = f"http://{ip}:{pl_port}/api/mailbox/push"

        if not cb_url:
            return "", ""
        return cb_url, tok

    def _dsh_headers(self) -> dict[str, str]:
        dsh = self.cfg.get("dsh_bridge") or {}
        headers = {"Content-Type": "application/json"}
        tok_env = str(dsh.get("auth_token_env") or "").strip()
        if tok_env:
            tok = resolve_env_secret(tok_env, self.root)
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        return headers

    def _dsh_request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 8.0) -> dict[str, Any]:
        base = self._dsh_base_url()
        if not base:
            raise RuntimeError("dsh_bridge.bus_url is empty")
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
                detail = str(err_obj.get("error") or err_raw[:160]) if isinstance(err_obj, dict) else err_raw[:160]
            except Exception:
                detail = str(e)
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e

    def register_remote(self) -> dict[str, Any]:
        if not self._dsh_enabled():
            return {"ok": False, "error": "dsh_bridge disabled"}
        mid = self.mailbox_id()
        grp = self.mailbox_group()
        cb_url, cb_tok = self._resolve_callback()
        # Always pass callbackUrl & callbackToken explicitly (null when disabled) so DSH clears stale webhooks!
        active_iso = self.get_last_human_active_iso()
        payload: dict[str, Any] = {
            "mailboxId": mid,
            "label": mid,
            "group": grp,
            "boundSessionId": self.bound_session_id(),
            "callbackUrl": cb_url or None,
            "callbackToken": (cb_tok or None) if cb_url else None,
            "meta": {"client": "skyboard"},
        }
        if active_iso:
            payload["lastHumanActiveAt"] = active_iso
        res = self._dsh_request("POST", "/mailboxes/register", body=payload, timeout=8.0)
        self._registered_key = (self._dsh_base_url(), mid, grp, cb_url)
        self._last_heartbeat_ts = time.time()
        return res

    def heartbeat_remote(self) -> dict[str, Any]:
        if not self._dsh_enabled():
            return {"ok": False, "error": "dsh_bridge disabled"}
        mid = self.mailbox_id()
        grp = self.mailbox_group()
        cb_url, cb_tok = self._resolve_callback()
        quoted = urllib.parse.quote(mid, safe="")
        active_iso = self.get_last_human_active_iso()
        payload: dict[str, Any] = {
            "group": grp,
            "label": mid,
            "boundSessionId": self.bound_session_id(),
            "callbackUrl": cb_url or None,
            "callbackToken": (cb_tok or None) if cb_url else None,
            "meta": {"client": "skyboard"},
        }
        if active_iso:
            payload["lastHumanActiveAt"] = active_iso
        try:
            res = self._dsh_request("POST", f"/mailboxes/{quoted}/heartbeat", body=payload, timeout=6.0)
        except RuntimeError as e:
            if "HTTP 404" in str(e):
                return self.register_remote()
            raise
        self._registered_key = (self._dsh_base_url(), mid, grp, cb_url)
        self._last_heartbeat_ts = time.time()
        return res

    def pull_remote(self, *, notify: bool = True, limit: int = 50) -> dict[str, Any]:
        if not self._dsh_enabled():
            return {"ok": False, "error": "dsh_bridge disabled"}
        mid = self.mailbox_id()
        quoted = urllib.parse.quote(mid, safe="")
        params: dict[str, Any] = {
            "unreadOnly": "true",
            "limit": max(1, min(100, int(limit))),
        }
        active_iso = self.get_last_human_active_iso()
        if active_iso:
            params["humanActiveAt"] = active_iso
        bsid = self.bound_session_id()
        if bsid:
            params["boundSessionId"] = bsid
        qs = urllib.parse.urlencode(params)
        res = self._dsh_request("GET", f"/mailboxes/{quoted}/messages?{qs}", timeout=8.0)
        msgs = res.get("messages") if isinstance(res, dict) else []
        if not isinstance(msgs, list):
            msgs = []
        added = self.ingest_batch(msgs, notify=notify)
        now = time.time()
        self._last_sync_ts = now
        self._last_pull_ts = now
        self._last_heartbeat_ts = now
        return {"ok": True, "pulled": len(msgs), "added": len(added), "unread_count": self.unread_count()}

    def ack_remote(self, *, mail_ids: list[str] | None = None, all_messages: bool = False) -> dict[str, Any]:
        if not self._dsh_enabled():
            return {"ok": False, "error": "dsh_bridge disabled"}
        mid = self.mailbox_id()
        quoted = urllib.parse.quote(mid, safe="")
        body: dict[str, Any] = {"all": True} if all_messages else {"mailIds": list(mail_ids or [])}
        if not all_messages and not body["mailIds"]:
            return {"ok": True, "skipped": True}
        return self._dsh_request("POST", f"/mailboxes/{quoted}/ack", body=body, timeout=6.0)

    def ack_remote_async(self, *, mail_ids: list[str] | None = None, all_messages: bool = False) -> None:
        if not self._dsh_enabled():
            return
        ids_copy = list(mail_ids) if mail_ids else None

        def _worker():
            try:
                self.ack_remote(mail_ids=ids_copy, all_messages=all_messages)
            except Exception as e:
                print(f"[Mailbox] remote ack skipped: {e}", flush=True)

        threading.Thread(target=_worker, daemon=True, name="skyboard-mailbox-ack").start()

    def sync_once(self, *, notify: bool = True) -> dict[str, Any]:
        """Register mailbox if needed, then pull unread messages from DSH."""
        if not self._dsh_enabled():
            return {"ok": False, "error": "dsh_bridge disabled"}
        mid = self.mailbox_id()
        grp = self.mailbox_group()
        cb_url, _ = self._resolve_callback()
        want_key = (self._dsh_base_url(), mid, grp, cb_url)
        if self._registered_key != want_key:
            self.register_remote()
        return self.pull_remote(notify=notify)

    def start(self) -> None:
        if self._sync_thread is not None and self._sync_thread.is_alive():
            self._wake_ev.set()
            return
        self._stop_ev.clear()
        self._sync_thread = threading.Thread(target=self._sync_loop, daemon=True, name="skyboard-mailbox-sync")
        self._sync_thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        self._wake_ev.set()

    def _sync_loop(self) -> None:
        # Short initial delay so Peer-Link server is bound before registering callback
        if self._stop_ev.wait(0.6):
            return
        while not self._stop_ev.is_set():
            self._wake_ev.clear()
            interval = self._poll_interval_sec()
            if not self._dsh_enabled():
                self._wake_ev.wait(timeout=15.0)
                continue
            now = time.time()
            mid = self.mailbox_id()
            grp = self.mailbox_group()
            cb_url, _ = self._resolve_callback()
            want_key = (self._dsh_base_url(), mid, grp, cb_url)

            if interval <= 0:
                # Push-only mode: register + ~30s lightweight heartbeat to keep online/humanActiveAt fresh!
                need_register = self._registered_key != want_key
                hb_elapsed = now - self._last_heartbeat_ts
                if not need_register and hb_elapsed < _HEARTBEAT_INTERVAL_SEC:
                    self._wake_ev.wait(timeout=max(1.0, _HEARTBEAT_INTERVAL_SEC - hb_elapsed))
                    continue
                try:
                    if need_register:
                        self.register_remote()
                    else:
                        self.heartbeat_remote()
                    if self._consecutive_failures > 0:
                        print(f"[Mailbox] DSH push-only sync recovered (mailbox={mid})", flush=True)
                    self._consecutive_failures = 0
                    self._last_sync_error = ""
                    wait_sec = _HEARTBEAT_INTERVAL_SEC
                except Exception as e:
                    self._consecutive_failures += 1
                    self._last_sync_error = str(e)
                    if self._consecutive_failures == 1:
                        print(f"[Mailbox] DSH register/heartbeat error (will back off quietly): {e}", flush=True)
                    wait_sec = min(120.0, 12.0 * (2 ** min(4, self._consecutive_failures - 1)))
                self._wake_ev.wait(timeout=wait_sec)
                continue

            # Pull mode: if poll interval > 30s, interleave lightweight heartbeats every ~30s
            need_register = self._registered_key != want_key
            pull_due = need_register or (now - self._last_pull_ts) >= interval or interval <= _HEARTBEAT_INTERVAL_SEC
            try:
                if pull_due:
                    res = self.sync_once(notify=True)
                    if res.get("added"):
                        print(
                            f"[Mailbox] pulled {res['added']} new mail(s), unread={res.get('unread_count', 0)}",
                            flush=True,
                        )
                    wait_sec = min(interval, _HEARTBEAT_INTERVAL_SEC)
                else:
                    hb_elapsed = now - self._last_heartbeat_ts
                    if hb_elapsed >= _HEARTBEAT_INTERVAL_SEC:
                        self.heartbeat_remote()
                    pull_rem = max(1.0, interval - (time.time() - self._last_pull_ts))
                    hb_rem = max(1.0, _HEARTBEAT_INTERVAL_SEC - (time.time() - self._last_heartbeat_ts))
                    wait_sec = min(pull_rem, hb_rem)
                if self._consecutive_failures > 0:
                    print(f"[Mailbox] DSH sync recovered (mailbox={mid})", flush=True)
                self._consecutive_failures = 0
                self._last_sync_error = ""
            except Exception as e:
                self._consecutive_failures += 1
                self._last_sync_error = str(e)
                if self._consecutive_failures == 1:
                    print(f"[Mailbox] DSH sync error (will back off quietly): {e}", flush=True)
                wait_sec = min(120.0, interval * (2 ** min(4, self._consecutive_failures - 1)))
            self._wake_ev.wait(timeout=wait_sec)
