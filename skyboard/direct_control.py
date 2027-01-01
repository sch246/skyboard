# -*- coding: utf-8 -*-
"""
Direct-Control Hub for Skyboard (Bypass Fast-Brain LLM).

Allows an external strong agent (DSH, Yuzu, or Python client) to invoke Skyboard's
registered desktop/perception/media tools directly over Peer-Link, and consume
AVRingWatcher / watch_blocks / wait_screen trigger bundles via long-pollable
`/api/events` with zero local LLM calls.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any, Callable


DIRECT_DESKTOP_TOOLS: frozenset[str] = frozenset(
    {
        "draw_overlay",
        "zoom_crop",
        "cua_uia",
        "inspect_path",
        "cua_click",
        "cua_type",
        "cua_key",
        "cua_shortcut",
        "cua_keys",
        "cua_scroll",
        "clipboard_read",
        "clipboard_edit",
        "grab_av_recent",
        "attention",
        "watch_ambient",
        "watch_mute",
        "watch_focus",
        "watch_blocks",
        "voice_blocks",
        "find_text",
        "wait_screen",
        "camera_snap",
        "camera_list",
        "audio_devices",
        "audio_inputs",
        "audio_config",
        "speak",
        "play_audio",
        "listen",
    }
)

FRAME_SENSITIVE_TOOLS: frozenset[str] = frozenset(
    {
        "zoom_crop",
        "cua_uia",
        "find_text",
        "sky_script",
        "wait_screen",
        "attention",
    }
)

ATTENTION_BOOST_TOOLS: frozenset[str] = frozenset(
    {
        "draw_overlay",
        "camera_snap",
        "speak",
        "play_audio",
    }
)

# Media tools already hold their own dedicated device locks and do not touch
# desktop focus, overlay, or cur_bgr — keeping them off _agent_lock ensures
# play_audio(stop=True) can immediately interrupt speak(wait=True) and long
# TTS synthesis never blocks desktop clicks or fast-brain turns.
LOCK_FREE_MEDIA_TOOLS: frozenset[str] = frozenset(
    {
        "speak",
        "play_audio",
        "audio_devices",
        "audio_inputs",
        "audio_config",
        "voice_blocks",
        "listen",
        "camera_snap",
        "camera_list",
    }
)


def serialize_delta_bundle(bundle: Any, seq: int) -> dict[str, Any]:
    """Convert an AVRingWatcher DeltaBundle (or dict) into a JSON-safe event record."""
    if isinstance(bundle, dict):
        return {
            "seq": seq,
            "ts": float(bundle.get("ts") or time.time()),
            "event_id": str(bundle.get("event_id") or ""),
            "trigger_reason": str(bundle.get("trigger_reason") or "unknown"),
            "window_title": str(bundle.get("window_title") or ""),
            "hwnd": int(bundle.get("hwnd") or 0),
            "timeline_text": str(bundle.get("timeline_text") or ""),
            "extra_note": str(bundle.get("extra_note") or ""),
            "events": list(bundle.get("events") or []),
            "storyboards": list(bundle.get("storyboards") or []),
            "storyboard_b64": str(bundle.get("storyboard_b64") or ""),
        }

    raw_events = getattr(bundle, "events", None) or []
    ser_events: list[dict[str, Any]] = []
    for ev in raw_events:
        if isinstance(ev, dict):
            ser_events.append(dict(ev))
        else:
            bbox_raw = getattr(ev, "bbox", None)
            ser_events.append(
                {
                    "ts": float(getattr(ev, "ts", 0.0) or 0.0),
                    "kind": str(getattr(ev, "kind", "") or ""),
                    "window_title": str(getattr(ev, "window_title", "") or ""),
                    "summary": str(getattr(ev, "summary", "") or ""),
                    "score": float(getattr(ev, "score", 0.0) or 0.0),
                    "bbox": list(bbox_raw) if bbox_raw is not None else None,
                }
            )
    return {
        "seq": seq,
        "ts": time.time(),
        "event_id": str(getattr(bundle, "event_id", "") or ""),
        "trigger_reason": str(getattr(bundle, "trigger_reason", "") or "unknown"),
        "window_title": str(getattr(bundle, "window_title", "") or ""),
        "hwnd": int(getattr(bundle, "hwnd", 0) or 0),
        "timeline_text": str(getattr(bundle, "timeline_text", "") or ""),
        "extra_note": str(getattr(bundle, "extra_note", "") or ""),
        "events": ser_events,
        "storyboards": list(getattr(bundle, "storyboards", None) or []),
        "storyboard_b64": str(getattr(bundle, "storyboard_b64", "") or ""),
    }


class DirectControlHub:
    """
    Thread-safe facade for direct tool invocation and fast-brain-free event delivery.
    Decoupled from PyQt6/Win32 so it works identically in unit tests and on live Windows hosts.
    """

    def __init__(
        self,
        *,
        host: Any,
        tool_ctx: Any,
        lock: threading.Lock,
        get_cfg: Callable[[], dict[str, Any]],
        on_overlay: Callable[[Any], None] | None = None,
        on_refresh_frame: Callable[[], None] | None = None,
        on_before_desktop_action: Callable[[], None] | None = None,
        on_after_action: Callable[[], None] | None = None,
    ):
        self.host = host
        self.tool_ctx = tool_ctx
        self._lock = lock
        self._get_cfg = get_cfg
        self._on_overlay = on_overlay
        self._on_refresh_frame = on_refresh_frame
        self._on_before_desktop_action = on_before_desktop_action
        self._on_after_action = on_after_action

        self._ev_lock = threading.Lock()
        self._ev_cond = threading.Condition(self._ev_lock)
        self._events: collections.deque[dict[str, Any]] = collections.deque()
        self._seq: int = 0

    def direct_tools_mode(self) -> str:
        pl = (self._get_cfg().get("peer_link") or {}) if isinstance(self._get_cfg(), dict) else {}
        mode = str(pl.get("direct_tools", "desktop") or "desktop").strip().lower()
        return mode if mode in ("off", "desktop", "all") else "desktop"

    def event_routing_mode(self) -> str:
        pl = (self._get_cfg().get("peer_link") or {}) if isinstance(self._get_cfg(), dict) else {}
        mode = str(pl.get("event_routing", "fast_brain") or "fast_brain").strip().lower()
        return mode if mode in ("fast_brain", "direct", "both") else "fast_brain"

    def authority(self) -> str:
        gen = (self._get_cfg().get("general") or {}) if isinstance(self._get_cfg(), dict) else {}
        auth = str(gen.get("authority", "full") or "full").strip().lower()
        return auth if auth in ("full", "guide") else "full"

    def _buffer_max(self) -> int:
        pl = (self._get_cfg().get("peer_link") or {}) if isinstance(self._get_cfg(), dict) else {}
        return max(5, min(200, int(pl.get("direct_event_buffer_max", 40) or 40)))

    def is_tool_allowed(self, name: str) -> tuple[bool, int, str]:
        mode = self.direct_tools_mode()
        if mode == "off":
            return False, 403, "Direct tool control is disabled (peer_link.direct_tools='off')"
        if not name or name not in self.host.tools:
            return False, 404, f"Unknown tool: '{name}'"
        if mode == "desktop" and name not in DIRECT_DESKTOP_TOOLS:
            return (
                False,
                403,
                f"Tool '{name}' is blocked in peer_link.direct_tools='desktop' mode; set peer_link.direct_tools='all' to allow.",
            )
        return True, 200, ""

    def list_tools(self) -> dict[str, Any]:
        mode = self.direct_tools_mode()
        auth = self.authority()
        tools_out: list[dict[str, Any]] = []
        for spec in self.host.tools.values():
            allowed, _, reason = self.is_tool_allowed(spec.name)
            if allowed and spec.modifies_desktop and auth == "guide":
                allowed = False
                reason = "Blocked while general.authority='guide'"
            tools_out.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                    "plugin_id": spec.plugin_id,
                    "modifies_desktop": bool(spec.modifies_desktop),
                    "hidden": bool(getattr(spec, "hidden", False)),
                    "allowed": allowed,
                    "blocked_reason": reason,
                }
            )
        return {
            "ok": True,
            "direct_tools": mode,
            "event_routing": self.event_routing_mode(),
            "authority": auth,
            "count": len(tools_out),
            "tools": tools_out,
        }

    def call_tool(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        opts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tool_name = (name or "").strip()
        call_args = dict(args or {})
        call_opts = dict(opts or {})

        ok_allow, status_code, err_msg = self.is_tool_allowed(tool_name)
        if not ok_allow:
            return {"ok": False, "tool": tool_name, "error": err_msg, "_http_status": status_code}

        spec = self.host.tools[tool_name]
        mutates_desktop = bool(spec.modifies_desktop) or (
            tool_name == "clipboard_read" and bool(call_args.get("pull_from_focus", False))
        )
        if mutates_desktop and self.authority() == "guide":
            return {
                "ok": False,
                "tool": tool_name,
                "error": "general.authority is 'guide'; desktop-mutating direct tools are blocked.",
                "_http_status": 403,
            }
        if (
            self.direct_tools_mode() == "desktop"
            and tool_name in ("speak", "listen")
            and str(call_args.get("save_path") or "").strip()
        ):
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"{tool_name}.save_path writes arbitrary host files and requires peer_link.direct_tools='all'.",
                "_http_status": 403,
            }

        t0 = time.monotonic()
        refresh_opt = call_opts.get("refresh_frame")
        need_refresh = (
            bool(refresh_opt)
            if refresh_opt is not None
            else (tool_name in FRAME_SENSITIVE_TOOLS)
        )

        def _execute() -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
            refresh_err = ""
            if need_refresh and self._on_refresh_frame is not None:
                try:
                    self._on_refresh_frame()
                except Exception as re_err:
                    refresh_err = str(re_err)
                    if hasattr(self.tool_ctx, "set_frame"):
                        try:
                            self.tool_ctx.set_frame(None, 0)
                        except Exception:
                            pass

            prev_sink = getattr(self.tool_ctx, "_overlay_sink", None)

            def _direct_overlay_sink(directive: Any) -> None:
                if self._on_overlay is not None:
                    self._on_overlay(directive)

            install_sink = tool_name not in LOCK_FREE_MEDIA_TOOLS and hasattr(self.tool_ctx, "set_overlay_sink")
            if install_sink:
                self.tool_ctx.set_overlay_sink(_direct_overlay_sink)

            ex_imgs: list[dict[str, Any]] = []
            did_desktop = mutates_desktop
            try:
                if mutates_desktop and self._on_before_desktop_action is not None:
                    self._on_before_desktop_action()
                raw_out = spec.handler(call_args, self.tool_ctx)
                if isinstance(raw_out, dict):
                    out = dict(raw_out)
                    raw_imgs = out.pop("_extra_images", None)
                    if isinstance(raw_imgs, list):
                        ex_imgs = raw_imgs
                    if out.pop("_did_desktop", False):
                        did_desktop = True
                else:
                    out = {"ok": True, "value": raw_out}
            except Exception as e:
                out = {"ok": False, "error": str(e)}
            finally:
                if install_sink:
                    self.tool_ctx.set_overlay_sink(prev_sink)

            if refresh_err and isinstance(out, dict):
                out.setdefault("refresh_error", refresh_err)
            return out, ex_imgs, did_desktop

        if tool_name in LOCK_FREE_MEDIA_TOOLS:
            out, ex_imgs, did_desktop = _execute()
        else:
            with self._lock:
                out, ex_imgs, did_desktop = _execute()

        if (did_desktop or tool_name in ATTENTION_BOOST_TOOLS) and self._on_after_action is not None:
            try:
                self._on_after_action()
            except Exception:
                pass

        dt_ms = int((time.monotonic() - t0) * 1000)
        res_ok = bool(out.get("ok", True)) if isinstance(out, dict) else True
        resp: dict[str, Any] = {
            "ok": res_ok,
            "tool": tool_name,
            "result": out,
            "images": ex_imgs,
            "latency_ms": dt_ms,
        }
        if not res_ok:
            resp["error"] = str(out.get("error") or "tool returned ok=false")
        return resp

    def record_event(self, bundle: Any) -> dict[str, Any]:
        max_len = self._buffer_max()
        with self._ev_cond:
            self._seq += 1
            entry = serialize_delta_bundle(bundle, self._seq)
            self._events.append(entry)
            while len(self._events) > max_len:
                self._events.popleft()
            self._ev_cond.notify_all()
            return entry

    def get_events(
        self,
        *,
        drain: bool = True,
        limit: int = 20,
        include_images: bool = True,
        wait_sec: float = 0.0,
        after_seq: int = 0,
    ) -> dict[str, Any]:
        lim = max(1, min(100, int(limit)))
        wait_s = max(0.0, min(30.0, float(wait_sec)))
        deadline = time.monotonic() + wait_s

        with self._ev_cond:
            while True:
                matching = [e for e in self._events if int(e.get("seq") or 0) > after_seq]
                if matching or wait_s <= 0.0:
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._ev_cond.wait(timeout=rem)

            picked = matching[:lim]
            if drain and picked:
                picked_seqs = {int(e["seq"]) for e in picked}
                self._events = collections.deque(e for e in self._events if int(e["seq"]) not in picked_seqs)
            remaining = len(self._events)
            cur_seq = self._seq

        out_events: list[dict[str, Any]] = []
        for e in picked:
            item = dict(e)
            if not include_images:
                sbs = item.pop("storyboards", [])
                item.pop("storyboard_b64", None)
                item["storyboard_count"] = len(sbs) if isinstance(sbs, list) else 0
            out_events.append(item)

        return {
            "ok": True,
            "event_routing": self.event_routing_mode(),
            "seq": cur_seq,
            "count": len(out_events),
            "remaining": remaining,
            "events": out_events,
        }
