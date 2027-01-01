# -*- coding: utf-8 -*-
"""
Zero-dependency Python direct-control client for Skyboard Peer-Link.

Lets external agents (DSH, Yuzu, or automation scripts) drive a remote/local Skyboard
host directly — screens, clicks, overlay drawing, watch_blocks/wait_screen events,
webcam snapshots, and TTS speaker output — with zero fast-brain LLM calls.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class SkyboardDirectError(RuntimeError):
    """Raised when a Skyboard Peer-Link direct-control request fails."""

    def __init__(self, message: str, status: int = 0, payload: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.payload = payload or {}


class SkyboardClient:
    """Thin HTTP client for Skyboard's Peer-Link direct-control API."""

    def __init__(self, base_url: str = "http://127.0.0.1:18765", token: str = "", timeout: float = 35.0):
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self.timeout = float(timeout)

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
            except Exception:
                payload = {"ok": False, "error": raw}
            raise SkyboardDirectError(str(payload.get("error") or f"HTTP {e.code}"), status=e.code, payload=payload) from e

    def status(self) -> dict[str, Any]:
        return self._req("GET", "/api/status")

    def screen(self) -> dict[str, Any]:
        return self._req("GET", "/api/screen")

    def camera(self, **params: int) -> dict[str, Any]:
        q = f"?{urllib.parse.urlencode(params)}" if params else ""
        return self._req("GET", f"/api/camera{q}")

    def tools(self) -> dict[str, Any]:
        return self._req("GET", "/api/tools")

    def call(self, name: str, args: dict[str, Any] | None = None, **opts: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"name": name, "args": dict(args or {}), **opts}
        return self._req("POST", "/api/tool", body)

    def command(self, cmd: str, **args: Any) -> dict[str, Any]:
        return self._req("POST", "/api/command", {"command": cmd, "args": args})

    def set_direct_mode(self, *, routing: str = "direct") -> dict[str, Any]:
        return self.command("direct_mode", routing=routing)

    def events(
        self,
        *,
        drain: bool = True,
        limit: int = 20,
        include_images: bool = True,
        wait_sec: float = 0.0,
        after_seq: int = 0,
    ) -> dict[str, Any]:
        q = urllib.parse.urlencode(
            {
                "drain": "true" if drain else "false",
                "limit": str(limit),
                "include_images": "true" if include_images else "false",
                "wait_sec": str(wait_sec),
                "after_seq": str(after_seq),
            }
        )
        return self._req("GET", f"/api/events?{q}", timeout=max(self.timeout, wait_sec + 10.0))

    # Ergonomic wrappers for common direct-control primitives
    def click(self, x: int, y: int, *, double: bool = False, right: bool = False) -> dict[str, Any]:
        return self.call("cua_click", {"x": x, "y": y, "double": double, "right": right})

    def draw(
        self,
        top_toast: str,
        *,
        detail_line: str = "",
        annotations: list[dict[str, Any]] | None = None,
        status: str = "done",
        transient: bool = False,
        clipboard_text: str = "",
    ) -> dict[str, Any]:
        return self.call(
            "draw_overlay",
            {
                "status": status,
                "top_toast": top_toast,
                "detail_line": detail_line,
                "annotations": list(annotations or []),
                "transient": transient,
                "clipboard_text": clipboard_text,
            },
        )

    def find_text(self, query: str = "", region: list[int] | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"query": query}
        if region is not None:
            args["region"] = region
        return self.call("find_text", args)

    def watch_blocks(
        self,
        *,
        preset: str = "",
        add: list[dict[str, Any]] | None = None,
        remove: list[str] | None = None,
        clear: bool = False,
        status: bool = False,
    ) -> dict[str, Any]:
        return self.call(
            "watch_blocks",
            {"preset": preset, "add": list(add or []), "remove": list(remove or []), "clear": clear, "status": status},
        )

    def wait_screen(self, **kwargs: Any) -> dict[str, Any]:
        return self.call("wait_screen", kwargs)

    def speak(
        self,
        text: str,
        *,
        device: str = "",
        volume: float | None = None,
        backend: str = "",
        speed: float | None = None,
        wait: bool = False,
        save_path: str = "",
        play: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"text": text, "wait": wait, "play": play}
        if device:
            body["device"] = device
        if volume is not None:
            body["volume"] = volume
        if backend:
            body["backend"] = backend
        if speed is not None:
            body["speed"] = speed
        if save_path:
            body["save_path"] = save_path
        return self._req("POST", "/api/speak", body)

    def audio_inputs(self) -> dict[str, Any]:
        return self.call("audio_inputs", {})

    def listen(
        self,
        *,
        source: str = "mic",
        device: str = "",
        seconds: float = 6.0,
        vad_silence_sec: float = 1.2,
        vad_threshold: float | None = None,
        sample_rate: int | None = None,
        transcribe: bool = True,
        asr_backend: str = "",
        language: str = "",
        return_wav_b64: bool = False,
        save_path: str = "",
        stop: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "source": source,
            "seconds": seconds,
            "vad_silence_sec": vad_silence_sec,
            "transcribe": transcribe,
            "return_wav_b64": return_wav_b64,
            "stop": stop,
        }
        if device:
            body["device"] = device
        if vad_threshold is not None:
            body["vad_threshold"] = vad_threshold
        if sample_rate is not None:
            body["sample_rate"] = sample_rate
        if asr_backend:
            body["asr_backend"] = asr_backend
        if language:
            body["language"] = language
        if save_path:
            body["save_path"] = save_path
        eff_timeout = float(timeout) if timeout is not None else max(self.timeout, float(seconds) + 55.0)
        return self._req("POST", "/api/listen", body, timeout=eff_timeout)
