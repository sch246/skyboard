# -*- coding: utf-8 -*-
"""
Skyboard Peer-Link HTTP Server (Zero-Dependency Bidirectional DSH Bridge).

Enables true event-driven bidirectional communication between a remote/local DSH session
(such as a bound DSH session over Tailscale or localhost) and this live Skyboard worker:
  - GET  /api/status            : runtime health, provider/model, KV cache, bound DSH session, last reply
  - GET  /api/history?limit=20  : recent assistant replies & user inputs
  - GET  /api/screen            : fresh cloaked desktop screenshot (JPEG b64) + active window
  - GET  /api/camera            : on-demand webcam snapshot (JPEG b64)
  - GET  /api/clipboard         : current clipboard snapshot (text/files/image)
  - GET  /api/tools             : list direct-control tools & current policy
  - POST /api/tool              : invoke a Skyboard tool directly (bypasses fast-brain LLM!)
  - GET  /api/events            : poll/drain AV-ring & watch_blocks/wait_screen events (supports wait_sec long-poll)
  - POST /api/speak             : synthesize TTS & play to speaker / virtual audio device directly
  - POST /api/listen            : record microphone (with VAD) or slice 30s system loopback ring + optional ASR
  - POST /api/message           : chat/instruct/notify/mail Skyboard directly (sync reply, async callback, or non-intrusive mailbox)
  - POST /api/mailbox/push      : receive real-time DSH mailbox push envelopes (persisted without interrupting desktop)
  - GET  /api/mailbox           : inspect local mailbox unread/recent messages
  - POST /api/command           : remote control (reboot [233], reload, new, provider, set, probe, panic, direct_mode)
  - POST /api/bind              : dynamically bind/unbind a DSH session (persisted to skyboard.toml)

Security:
  - Always checks `Authorization: Bearer <token>` (or `X-Skyboard-Token`) when a token is configured.
  - When bound to a non-loopback address (e.g. `0.0.0.0` for Tailscale), refuses requests if no token is set!
"""

from __future__ import annotations

import hmac
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from skyboard.config import resolve_env_secret


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class PeerLinkServer:
    """Lightweight authenticated HTTP control & messaging server running inside skyboard.main."""

    def __init__(
        self,
        root: Path,
        cfg: dict[str, Any],
        *,
        get_status: Callable[[], dict[str, Any]],
        get_history: Callable[[int], dict[str, Any]],
        get_screen: Callable[[], dict[str, Any]],
        get_clipboard: Callable[[int, int, str], dict[str, Any]],
        handle_message: Callable[[dict[str, Any]], dict[str, Any]],
        handle_command: Callable[[str, dict[str, Any]], dict[str, Any]],
        handle_bind: Callable[[dict[str, Any]], dict[str, Any]],
        handle_mailbox_push: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        get_mailbox: Callable[[bool, int], dict[str, Any]] | None = None,
        get_tools: Callable[[], dict[str, Any]] | None = None,
        handle_tool: Callable[[str, dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
        get_events: Callable[[bool, int, bool, float, int], dict[str, Any]] | None = None,
        get_camera: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        handle_speak: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        handle_listen: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.root = root
        self.cfg = cfg
        self.get_status = get_status
        self.get_history = get_history
        self.get_screen = get_screen
        self.get_clipboard = get_clipboard
        self.handle_message = handle_message
        self.handle_command = handle_command
        self.handle_bind = handle_bind
        self.handle_mailbox_push = handle_mailbox_push
        self.get_mailbox = get_mailbox
        self.get_tools = get_tools
        self.handle_tool = handle_tool
        self.get_events = get_events
        self.get_camera = get_camera
        self.handle_speak = handle_speak
        self.handle_listen = handle_listen

        self._lock = threading.Lock()
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.host: str = ""
        self.port: int = 0
        self.token: str = ""
        self.enabled: bool = False

    def _is_loopback(self, host: str) -> bool:
        return host.strip().lower() in ("127.0.0.1", "localhost", "::1")

    def _resolve_settings(self, cfg: dict[str, Any]) -> tuple[bool, str, int, str]:
        pl = cfg.get("peer_link") or {}
        enabled = bool(pl.get("enabled", True))
        host = str(pl.get("host") or "127.0.0.1").strip() or "127.0.0.1"
        port = max(1024, min(65535, int(pl.get("port") or 18765)))
        tok_env = str(pl.get("auth_token_env") or "SKYBOARD_PEER_TOKEN").strip()
        tok = resolve_env_secret(tok_env, self.root) if tok_env else ""
        if not tok:
            tok = str(pl.get("auth_token") or "").strip()
        return enabled, host, port, tok

    def start(self, cfg: dict[str, Any] | None = None) -> bool:
        if cfg is not None:
            self.cfg = cfg
        enabled, host, port, tok = self._resolve_settings(self.cfg)
        with self._lock:
            self.enabled = enabled
            self.token = tok
            if not enabled:
                self._stop_locked()
                return False
            if self._server is not None and self.host == host and self.port == port:
                return True
            self._stop_locked()
            try:
                srv = _ReusableThreadingHTTPServer((host, port), self._make_handler())
            except Exception as e:
                print(f"[PeerLink] failed to bind {host}:{port}: {e}", flush=True)
                return False
            self._server = srv
            self.host = host
            self.port = int(srv.server_address[1])
            self._thread = threading.Thread(target=srv.serve_forever, daemon=True, name="skyboard-peer-link")
            self._thread.start()
            auth_s = "bearer-token" if tok else ("loopback-open" if self._is_loopback(host) else "LOCKED(no token)")
            print(f"[PeerLink] listening on http://{self.host}:{self.port} ({auth_s})", flush=True)
            return True

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.start(cfg)

    def _stop_locked(self) -> None:
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def info(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "running": self._server is not None,
            "host": self.host,
            "port": self.port,
            "auth_configured": bool(self.token),
        }

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt, *_args):
                return

            def _send(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self) -> bool:
                tok = outer.token
                if not tok:
                    if outer._is_loopback(outer.host):
                        return True
                    self._send(
                        401,
                        {
                            "ok": False,
                            "error": "peer_link bound to non-loopback without auth token; set SKYBOARD_PEER_TOKEN in .env",
                        },
                    )
                    return False
                auth_hdr = (self.headers.get("Authorization") or "").strip()
                got = ""
                if auth_hdr.lower().startswith("bearer "):
                    got = auth_hdr[7:].strip()
                elif self.headers.get("X-Skyboard-Token"):
                    got = (self.headers.get("X-Skyboard-Token") or "").strip()
                if not got or not hmac.compare_digest(got, tok):
                    self._send(401, {"ok": False, "error": "unauthorized"})
                    return False
                return True

            def _read_json(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0:
                    return {}
                raw = self.rfile.read(min(n, 2 * 1024 * 1024)).decode("utf-8", errors="replace").strip()
                if not raw:
                    return {}
                obj = json.loads(raw)
                return obj if isinstance(obj, dict) else {}

            def do_GET(self):
                if not self._check_auth():
                    return
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                qs = parse_qs(parsed.query)
                try:
                    if path in ("/", "/api/ping", "/api/health"):
                        self._send(200, {"ok": True, "service": "skyboard-peer-link", "ts": time.time(), **outer.info()})
                        return
                    if path == "/api/status":
                        self._send(200, {"ok": True, **outer.get_status(), "peer_link": outer.info()})
                        return
                    if path == "/api/history":
                        limit = max(1, min(100, int((qs.get("limit") or ["20"])[0])))
                        self._send(200, {"ok": True, **outer.get_history(limit)})
                        return
                    if path == "/api/screen":
                        self._send(200, outer.get_screen())
                        return
                    if path == "/api/camera" and outer.get_camera is not None:
                        params: dict[str, Any] = {}
                        for k in ("index", "width", "height", "warmup_frames", "quality", "max_size"):
                            if k in qs and qs[k]:
                                params[k] = int(qs[k][0])
                        res = outer.get_camera(params)
                        code = int(res.pop("_http_status", 200 if res.get("ok", True) else 500))
                        self._send(code, res)
                        return
                    if path == "/api/tools" and outer.get_tools is not None:
                        self._send(200, outer.get_tools())
                        return
                    if path == "/api/events" and outer.get_events is not None:
                        dr_raw = str((qs.get("drain") or ["true"])[0]).strip().lower()
                        drain = dr_raw not in ("0", "false", "no")
                        limit = max(1, min(100, int((qs.get("limit") or ["20"])[0])))
                        img_raw = str((qs.get("include_images") or ["true"])[0]).strip().lower()
                        include_images = img_raw not in ("0", "false", "no")
                        wait_sec = max(0.0, min(30.0, float((qs.get("wait_sec") or ["0"])[0])))
                        after_seq = max(0, int((qs.get("after_seq") or ["0"])[0]))
                        self._send(200, outer.get_events(drain, limit, include_images, wait_sec, after_seq))
                        return
                    if path == "/api/clipboard":
                        sl = max(1, int((qs.get("start_line") or ["1"])[0]))
                        ml = max(1, min(300, int((qs.get("max_lines") or ["120"])[0])))
                        q = str((qs.get("query") or [""])[0])
                        self._send(200, outer.get_clipboard(sl, ml, q))
                        return
                    if path == "/api/mailbox" and outer.get_mailbox is not None:
                        uo_raw = str((qs.get("unread_only") or qs.get("unreadOnly") or ["true"])[0]).strip().lower()
                        unread_only = uo_raw not in ("0", "false", "no")
                        limit = max(1, min(100, int((qs.get("limit") or ["20"])[0])))
                        self._send(200, outer.get_mailbox(unread_only, limit))
                        return
                    self._send(404, {"ok": False, "error": f"Unknown GET route: {path}"})
                except Exception as e:
                    self._send(500, {"ok": False, "error": str(e)})

            def do_POST(self):
                if not self._check_auth():
                    return
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/")
                try:
                    body = self._read_json()
                    if path in ("/api/message", "/api/chat"):
                        res = outer.handle_message(body)
                        self._send(200 if res.get("ok", True) else 400, res)
                        return
                    if path == "/api/command":
                        cmd = str(body.get("command") or body.get("cmd") or "").strip().lower()
                        args = body.get("args") if isinstance(body.get("args"), dict) else {}
                        # Also allow top-level convenience params (e.g. {"command":"reboot","resume":false})
                        merged_args = {k: v for k, v in body.items() if k not in ("command", "cmd", "args")}
                        merged_args.update(args)
                        res = outer.handle_command(cmd, merged_args)
                        self._send(200 if res.get("ok", True) else 400, res)
                        return
                    if path == "/api/bind":
                        res = outer.handle_bind(body)
                        self._send(200 if res.get("ok", True) else 400, res)
                        return
                    if path == "/api/mailbox/push":
                        if outer.handle_mailbox_push is None:
                            self._send(501, {"ok": False, "error": "mailbox push handler not enabled"})
                            return
                        res = outer.handle_mailbox_push(body)
                        self._send(200 if res.get("ok", True) else 400, res)
                        return
                    if path == "/api/tool":
                        if outer.handle_tool is None:
                            self._send(501, {"ok": False, "error": "direct tool execution not enabled"})
                            return
                        name = str(body.get("name") or body.get("tool") or "").strip()
                        raw_args = body.get("args") if isinstance(body.get("args"), dict) else body.get("arguments")
                        args = dict(raw_args) if isinstance(raw_args, dict) else {}
                        opts = {k: v for k, v in body.items() if k not in ("name", "tool", "args", "arguments")}
                        res = outer.handle_tool(name, args, opts)
                        code = int(res.pop("_http_status", 200 if res.get("ok", True) else 400))
                        self._send(code, res)
                        return
                    if path == "/api/speak":
                        if outer.handle_speak is None:
                            self._send(501, {"ok": False, "error": "speak handler not enabled"})
                            return
                        res = outer.handle_speak(body)
                        code = int(res.pop("_http_status", 200 if res.get("ok", True) else 400))
                        self._send(code, res)
                        return
                    if path == "/api/listen":
                        if outer.handle_listen is None:
                            self._send(501, {"ok": False, "error": "listen handler not enabled"})
                            return
                        res = outer.handle_listen(body)
                        code = int(res.pop("_http_status", 200 if res.get("ok", True) else 400))
                        self._send(code, res)
                        return
                    self._send(404, {"ok": False, "error": f"Unknown POST route: {path}"})
                except Exception as e:
                    self._send(400, {"ok": False, "error": str(e)})

        return Handler
