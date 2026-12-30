# -*- coding: utf-8 -*-
"""
Agent-Native Script Runtime (`sky_script`).

Exposes thin, fast, thread-safe handles (`canvas`, `screen`, `input`, `clipboard`, `uia`, `mem`)
directly inside Skyboard so modern Agents can draw arbitrary hand-drawn routes/annotations,
inspect game/app pixels with NumPy/OpenCV/OCR, and run coherent multi-step macros in milliseconds
instead of paying 15 LLM round-trips through rigid single-purpose tools.
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import math
import re
import threading
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

from skyboard.drivers.cua_bridge import (
    send_drag,
    send_key_combo,
    send_key_sequence,
    send_mouse_scroll,
    send_shortcut,
    send_smooth_move,
    send_system_click,
)
from skyboard.drivers.screen import (
    crop_zoom_with_ruler,
    get_screen_size,
    get_window_norm_rect,
    grab_screen_bgr,
    set_clipboard_text,
)

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

if hasattr(ctypes, "windll"):
    import win32gui
else:
    win32gui = None  # type: ignore


def _parse_hex_to_bgr(color: Any) -> tuple[int, int, int]:
    if isinstance(color, (list, tuple)) and len(color) >= 3:
        return (int(color[0]), int(color[1]), int(color[2]))
    s = str(color or "").strip().lstrip("#")
    if len(s) == 6:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    raise ValueError(f"Expected BGR tuple or #RRGGBB hex, got {color!r}")


def _to_json_safe(obj: Any, depth: int = 0) -> Any:
    if depth > 4:
        return repr(obj)[:180]
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj[:1500]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return {"ndarray": list(obj.shape), "dtype": str(obj.dtype)}
    if isinstance(obj, dict):
        return {str(k)[:80]: _to_json_safe(v, depth + 1) for k, v in list(obj.items())[:40]}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x, depth + 1) for x in list(obj)[:40]]
    return repr(obj)[:240]


class _CanvasHandle:
    """Thread-safe drawing facade forwarding hand-drawn primitives to ColorKeyOverlay via Qt signals."""

    def __init__(self, ctx: Any):
        self._ctx = ctx
        self._staged: dict[str, list[dict[str, Any]]] = {}
        self._replace_flags: dict[str, bool] = {}
        self._dirty = False
        self.drawn_count = 0

    def _stage(self, layer: str, item: dict[str, Any]) -> None:
        key = str(layer or "default")
        self._staged.setdefault(key, []).append(item)
        self._replace_flags.setdefault(key, True)
        self._dirty = True
        self.drawn_count += 1

    def arrow(
        self,
        to: list[float] | tuple[float, float],
        label: str = "",
        *,
        from_pt: list[float] | tuple[float, float] | None = None,
        color: str = "",
        width: float = 4.2,
        bend: float | None = None,
        tip_gap: float = 9.0,
        label_pos: list[float] | tuple[float, float] | None = None,
        layer: str = "default",
    ) -> None:
        item: dict[str, Any] = {
            "type": "arrow",
            "to": [float(to[0]), float(to[1])],
            "label": str(label or ""),
            "width": float(width),
            "tip_gap": float(tip_gap),
        }
        if from_pt is not None:
            item["from"] = [float(from_pt[0]), float(from_pt[1])]
        if color:
            item["color"] = str(color)
        if bend is not None:
            item["bend"] = float(bend)
        if label_pos is not None:
            item["label_pos"] = [float(label_pos[0]), float(label_pos[1])]
        self._stage(layer, item)

    def polyline(
        self,
        points: list[list[float] | tuple[float, float]],
        *,
        arrow_end: bool = True,
        label: str = "",
        label_pos: list[float] | tuple[float, float] | None = None,
        color: str = "",
        width: float = 4.2,
        tip_gap: float | None = None,
        layer: str = "default",
    ) -> None:
        pts = [[float(p[0]), float(p[1])] for p in points]
        item: dict[str, Any] = {
            "type": "polyline",
            "points": pts,
            "arrow_end": bool(arrow_end),
            "label": str(label or ""),
            "width": float(width),
        }
        if color:
            item["color"] = str(color)
        if label_pos is not None:
            item["label_pos"] = [float(label_pos[0]), float(label_pos[1])]
        if tip_gap is not None:
            item["tip_gap"] = float(tip_gap)
        self._stage(layer, item)

    def text(
        self,
        pos: list[float] | tuple[float, float],
        content: str,
        *,
        color: str = "",
        layer: str = "default",
    ) -> None:
        item: dict[str, Any] = {
            "type": "text",
            "pos": [float(pos[0]), float(pos[1])],
            "text": str(content or ""),
        }
        if color:
            item["color"] = str(color)
        self._stage(layer, item)

    def circle(
        self,
        center: list[float] | tuple[float, float],
        radius: float = 26.0,
        label: str = "",
        *,
        color: str = "",
        width: float = 4.0,
        layer: str = "default",
    ) -> None:
        item: dict[str, Any] = {
            "type": "circle",
            "center": [float(center[0]), float(center[1])],
            "radius": float(radius),
            "label": str(label or ""),
            "width": float(width),
        }
        if color:
            item["color"] = str(color)
        self._stage(layer, item)

    def box(
        self,
        box: list[float] | tuple[float, float, float, float],
        label: str = "",
        *,
        color: str = "",
        layer: str = "default",
    ) -> None:
        item: dict[str, Any] = {
            "type": "box",
            "box": [float(v) for v in box[:4]],
            "label": str(label or ""),
        }
        if color:
            item["color"] = str(color)
        self._stage(layer, item)

    def set_banner(self, title: str, detail: str = "") -> None:
        if hasattr(self._ctx, "emit_script_banner"):
            self._ctx.emit_script_banner(str(title or ""), str(detail or ""))

    def clear(self, layer: str | None = None) -> None:
        if layer is None:
            self._staged.clear()
            self._replace_flags.clear()
            if hasattr(self._ctx, "clear_script_layers"):
                self._ctx.clear_script_layers(None)
        else:
            key = str(layer)
            self._staged.pop(key, None)
            self._replace_flags.pop(key, None)
            if hasattr(self._ctx, "clear_script_layers"):
                self._ctx.clear_script_layers(key)

    def commit(self, *, append: bool = False) -> int:
        if not self._dirty:
            return 0
        count = 0
        for layer, items in list(self._staged.items()):
            if hasattr(self._ctx, "emit_script_layer"):
                self._ctx.emit_script_layer(layer, list(items), replace=not append)
            count += len(items)
        self._staged.clear()
        self._replace_flags.clear()
        self._dirty = False
        return count


class _ScreenHandle:
    """Fast pixel/ROI/color/template/OCR facade (works identically in games and desktop apps)."""

    def __init__(self, ctx: Any, extra_images: list[dict[str, str]]):
        self._ctx = ctx
        self._extra_images = extra_images

    def size(self) -> tuple[int, int]:
        return get_screen_size()

    def frame(self) -> np.ndarray | None:
        if self._ctx.cur_bgr is not None:
            return self._ctx.cur_bgr
        return self.grab()

    def grab(self) -> np.ndarray:
        bgr = grab_screen_bgr()
        self._ctx.cur_bgr = bgr
        return bgr

    def is_black(self, frame: np.ndarray | None = None) -> bool:
        img = frame if frame is not None else self.frame()
        if img is None or img.size == 0:
            return True
        sample = img[::8, ::8]
        return float(sample.mean()) < 2.0 and float(sample.std()) < 1.5

    def norm_to_px(self, nx: float, ny: float, frame: np.ndarray | None = None) -> tuple[int, int]:
        if frame is not None:
            h, w = frame.shape[:2]
        else:
            w, h = self.size()
        return (max(0, min(w - 1, int(nx * w / 1000.0))), max(0, min(h - 1, int(ny * h / 1000.0))))

    def px_to_norm(self, px: float, py: float, frame: np.ndarray | None = None) -> tuple[int, int]:
        if frame is not None:
            h, w = frame.shape[:2]
        else:
            w, h = self.size()
        return (max(0, min(1000, int(px * 1000.0 / max(1, w)))), max(0, min(1000, int(py * 1000.0 / max(1, h)))))

    def crop(self, box_1000: list[float] | tuple[float, float, float, float], frame: np.ndarray | None = None) -> np.ndarray:
        img = frame if frame is not None else self.frame()
        if img is None:
            raise RuntimeError("No screen frame available")
        h, w = img.shape[:2]
        x1 = max(0, min(w - 1, int(min(box_1000[0], box_1000[2]) * w / 1000.0)))
        y1 = max(0, min(h - 1, int(min(box_1000[1], box_1000[3]) * h / 1000.0)))
        x2 = max(x1 + 1, min(w, int(math.ceil(max(box_1000[0], box_1000[2]) * w / 1000.0))))
        y2 = max(y1 + 1, min(h, int(math.ceil(max(box_1000[1], box_1000[3]) * h / 1000.0))))
        return img[y1:y2, x1:x2]

    def find_color(
        self,
        color: Any,
        *,
        tol: int = 24,
        region: list[float] | None = None,
        min_pixels: int = 12,
        frame: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Find pixels matching BGR tuple or `#RRGGBB` hex within `tol`, returning normalized center & bbox."""
        img = frame if frame is not None else self.frame()
        if img is None:
            return {"found": False, "pixels": 0}
        h, w = img.shape[:2]
        ox, oy = 0, 0
        roi = img
        if region and len(region) == 4:
            ox = max(0, min(w - 1, int(min(region[0], region[2]) * w / 1000.0)))
            oy = max(0, min(h - 1, int(min(region[1], region[3]) * h / 1000.0)))
            rx2 = max(ox + 1, min(w, int(math.ceil(max(region[0], region[2]) * w / 1000.0))))
            ry2 = max(oy + 1, min(h, int(math.ceil(max(region[1], region[3]) * h / 1000.0))))
            roi = img[oy:ry2, ox:rx2]
        tb, tg, tr = _parse_hex_to_bgr(color)
        diff = np.abs(roi.astype(np.int16) - np.array([tb, tg, tr], dtype=np.int16))
        mask = (diff[:, :, 0] <= tol) & (diff[:, :, 1] <= tol) & (diff[:, :, 2] <= tol)
        ys, xs = np.where(mask)
        count = int(xs.size)
        if count < min_pixels:
            return {"found": False, "pixels": count}
        cx_px = float(xs.mean()) + ox
        cy_px = float(ys.mean()) + oy
        x1_px, y1_px = int(xs.min()) + ox, int(ys.min()) + oy
        x2_px, y2_px = int(xs.max()) + ox, int(ys.max()) + oy
        return {
            "found": True,
            "pixels": count,
            "center": [int(cx_px * 1000.0 / w), int(cy_px * 1000.0 / h)],
            "box": [
                int(x1_px * 1000.0 / w),
                int(y1_px * 1000.0 / h),
                int(x2_px * 1000.0 / w),
                int(y2_px * 1000.0 / h),
            ],
        }

    def match_template(
        self,
        template_bgr: np.ndarray,
        *,
        region: list[float] | None = None,
        threshold: float = 0.80,
        frame: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if cv2 is None:
            return {"found": False, "error": "cv2 unavailable"}
        img = frame if frame is not None else self.frame()
        if img is None:
            return {"found": False, "error": "no frame"}
        h, w = img.shape[:2]
        ox, oy = 0, 0
        roi = img
        if region and len(region) == 4:
            ox = max(0, min(w - 1, int(min(region[0], region[2]) * w / 1000.0)))
            oy = max(0, min(h - 1, int(min(region[1], region[3]) * h / 1000.0)))
            rx2 = max(ox + 1, min(w, int(math.ceil(max(region[0], region[2]) * w / 1000.0))))
            ry2 = max(oy + 1, min(h, int(math.ceil(max(region[1], region[3]) * h / 1000.0))))
            roi = img[oy:ry2, ox:rx2]
        th, tw = template_bgr.shape[:2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            return {"found": False, "score": 0.0}
        res = cv2.matchTemplate(roi, template_bgr, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        x1 = ox + max_loc[0]
        y1 = oy + max_loc[1]
        cx = x1 + tw * 0.5
        cy = y1 + th * 0.5
        return {
            "found": bool(max_val >= threshold),
            "score": round(float(max_val), 4),
            "center": [int(cx * 1000.0 / w), int(cy * 1000.0 / h)],
            "box": [
                int(x1 * 1000.0 / w),
                int(y1 * 1000.0 / h),
                int((x1 + tw) * 1000.0 / w),
                int((y1 + th) * 1000.0 / h),
            ],
        }

    def ocr(self, query: str = "", region: list[int] | None = None) -> dict[str, Any]:
        return self._ctx.find_text(query=query, region=region)

    def diff(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        *,
        region: list[float] | None = None,
        pixel_tol: int = 18,
    ) -> dict[str, Any]:
        h, w = frame_b.shape[:2]
        ox, oy = 0, 0
        a, b = frame_a, frame_b
        if region and len(region) == 4:
            ox = max(0, min(w - 1, int(min(region[0], region[2]) * w / 1000.0)))
            oy = max(0, min(h - 1, int(min(region[1], region[3]) * h / 1000.0)))
            rx2 = max(ox + 1, min(w, int(math.ceil(max(region[0], region[2]) * w / 1000.0))))
            ry2 = max(oy + 1, min(h, int(math.ceil(max(region[1], region[3]) * h / 1000.0))))
            a = frame_a[oy:ry2, ox:rx2]
            b = frame_b[oy:ry2, ox:rx2]
        d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
        changed = d > pixel_tol
        ratio = float(changed.mean())
        bbox = None
        if ratio > 0.0005:
            ys, xs = np.where(changed)
            bbox = [
                int((int(xs.min()) + ox) * 1000.0 / w),
                int((int(ys.min()) + oy) * 1000.0 / h),
                int((int(xs.max()) + ox) * 1000.0 / w),
                int((int(ys.max()) + oy) * 1000.0 / h),
            ]
        return {"changed_ratio": round(ratio, 5), "mean_diff": round(float(d.mean()), 2), "bbox": bbox}

    def save_crop(self, box_1000: list[int], label: str = "script_roi") -> str:
        """Attach a 3x zoomed crop with 0..1000 ruler directly back to the LLM response."""
        img = self.frame()
        if img is None:
            raise RuntimeError("No screen frame available")
        if len(self._extra_images) >= 3:
            raise RuntimeError("Max 3 attached images per sky_script call")
        b64, full_lbl = crop_zoom_with_ruler(img, [int(v) for v in box_1000[:4]])
        tag = f"{label}: {full_lbl}" if label else full_lbl
        self._extra_images.append({"label": tag, "b64": b64})
        return tag


class _InputHandle:
    """Fast desktop & game input facade with automatic self-action muting and deadline safety."""

    def __init__(self, ctx: Any, deadline: float):
        self._ctx = ctx
        self._deadline = deadline
        self.did_desktop = False

    def _require_full(self) -> None:
        if (self._ctx.cfg.get("general") or {}).get("authority") != "full":
            raise PermissionError("authority is 'guide'; input actions are disabled")
        self.did_desktop = True
        if hasattr(self._ctx, "mark_self_action"):
            self._ctx.mark_self_action()

    def _check_deadline(self) -> None:
        if time.monotonic() > self._deadline:
            raise TimeoutError("sky_script timeout exceeded")

    def sleep(self, sec: float) -> None:
        rem = max(0.0, float(sec))
        end = min(time.monotonic() + rem, self._deadline)
        while time.monotonic() < end:
            time.sleep(min(0.05, end - time.monotonic()))
        self._check_deadline()

    def foreground(self) -> dict[str, Any]:
        hwnd = win32gui.GetForegroundWindow() if win32gui is not None else 0
        title = win32gui.GetWindowText(hwnd) if (win32gui is not None and hwnd) else ""
        rect = get_window_norm_rect(hwnd) if hwnd else None
        return {"hwnd": int(hwnd or 0), "title": title, "rect": rect}

    def move(self, x: float, y: float, *, smooth: bool = True, duration_ms: int | None = None) -> None:
        self._check_deadline()
        self._require_full()
        if smooth:
            send_smooth_move(int(round(x)), int(round(y)), duration_ms=duration_ms)
        else:
            sw, sh = get_screen_size()
            if hasattr(ctypes, "windll"):
                ctypes.windll.user32.SetCursorPos(
                    max(0, min(sw - 1, int(x * sw / 1000.0))),
                    max(0, min(sh - 1, int(y * sh / 1000.0))),
                )

    def click(
        self,
        x: float,
        y: float,
        *,
        double: bool = False,
        right: bool = False,
        smooth: bool = True,
        check_fg: bool = True,
    ) -> dict[str, Any]:
        self._check_deadline()
        self._require_full()
        return send_system_click(
            int(round(x)),
            int(round(y)),
            double=double,
            right=right,
            smooth=smooth,
            check_fg=check_fg,
        )

    def drag(
        self,
        from_pt: list[float] | tuple[float, float],
        to_pt: list[float] | tuple[float, float],
        *,
        duration_ms: int = 220,
        button: str = "left",
    ) -> dict[str, Any]:
        self._check_deadline()
        self._require_full()
        return send_drag(
            int(round(from_pt[0])),
            int(round(from_pt[1])),
            int(round(to_pt[0])),
            int(round(to_pt[1])),
            duration_ms=duration_ms,
            button=button,
        )

    def key(self, key: str, modifiers: list[str] | None = None) -> bool:
        self._check_deadline()
        self._require_full()
        return send_key_combo(key, modifiers)

    def shortcut(self, action: str, repeat: int = 1) -> tuple[bool, str]:
        self._check_deadline()
        self._require_full()
        return send_shortcut(action, repeat)

    def keys(self, steps: list[str]) -> dict[str, Any]:
        self._check_deadline()
        self._require_full()
        return self._ctx.cua_keys(steps)

    def scroll(self, notches: int, x: float | None = None, y: float | None = None) -> None:
        self._check_deadline()
        self._require_full()
        send_mouse_scroll(
            int(notches),
            int(round(x)) if x is not None else None,
            int(round(y)) if y is not None else None,
        )

    def type_text(self, text: str, *, enter: bool = False, restore_clipboard: bool = True) -> dict[str, Any]:
        self._check_deadline()
        self._require_full()
        return self._ctx.cua_type(text, enter, restore_clipboard=restore_clipboard)


class _ClipboardHandle:
    def __init__(self, ctx: Any):
        self._ctx = ctx

    def read(self, *, pull_from_focus: bool = False, start_line: int = 1, max_lines: int = 120, query: str = "") -> dict[str, Any]:
        return self._ctx.clipboard_read(
            pull_from_focus=pull_from_focus,
            start_line=start_line,
            max_lines=max_lines,
            query=query,
        )

    def edit(
        self,
        *,
        edits: list[dict[str, Any]] | None = None,
        content: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        validate: str = "none",
        push_to_focus: bool = False,
    ) -> dict[str, Any]:
        return self._ctx.clipboard_edit(
            edits=edits,
            content=content,
            start_line=start_line,
            end_line=end_line,
            validate=validate,
            push_to_focus=push_to_focus,
        )

    def write(self, text: str) -> None:
        set_clipboard_text(str(text))


class _UiaHandle:
    """Optional structured UIA helper for desktop apps (cleanly returns [] in games)."""

    def __init__(self, ctx: Any):
        self._ctx = ctx

    def controls(self, app_query: str = "") -> list[dict[str, Any]]:
        if hasattr(self._ctx, "cua_uia_structured"):
            return self._ctx.cua_uia_structured(app_query=app_query)
        return []

    def find(self, query: str, app_query: str = "") -> dict[str, Any]:
        q = (query or "").strip().lower()
        items = self.controls(app_query=app_query)
        if not q:
            return {"found": False, "matches": items[:15]}
        exact = [it for it in items if q == (it.get("name") or "").strip().lower()]
        hits = exact if exact else [it for it in items if q in (it.get("raw") or "").lower()]
        if len(hits) == 1:
            return {"found": True, "unique": True, "match": hits[0]}
        if hits:
            return {"found": True, "unique": False, "matches": hits[:10]}
        return {"found": False, "unique": False, "matches": []}


class ScriptRuntime:
    """Episode-persistent in-process Python runner for `sky_script`."""

    def __init__(self) -> None:
        self.mem: dict[str, Any] = {}
        self._lock = threading.Lock()

    def reset_mem(self) -> None:
        with self._lock:
            self.mem.clear()

    def execute(self, code: str, ctx: Any, *, timeout_sec: float = 12.0) -> dict[str, Any]:
        src = (code or "").strip()
        if not src:
            return {"ok": False, "error": "Empty script code"}
        budget = max(1.0, min(45.0, float(timeout_sec or 12.0)))
        deadline = time.monotonic() + budget

        extra_images: list[dict[str, str]] = []
        canvas = _CanvasHandle(ctx)
        screen = _ScreenHandle(ctx, extra_images)
        inp = _InputHandle(ctx, deadline)
        clip = _ClipboardHandle(ctx)
        uia = _UiaHandle(ctx)

        ns: dict[str, Any] = {
            "__builtins__": __builtins__,
            "canvas": canvas,
            "screen": screen,
            "input": inp,
            "clipboard": clip,
            "uia": uia,
            "mem": self.mem,
            "np": np,
            "cv2": cv2,
            "math": math,
            "time": time,
            "json": json,
            "re": re,
            "Path": Path,
            "base64": base64,
            "result": None,
        }

        buf = io.StringIO()
        err_box: list[str] = []
        t0 = time.monotonic()

        def _worker() -> None:
            try:
                compiled = compile(src, "<sky_script>", "exec")
                with redirect_stdout(buf), redirect_stderr(buf):
                    exec(compiled, ns, ns)
                canvas.commit()
            except Exception:
                # Commit any canvas drawings staged before the error if helpful, then capture short traceback
                try:
                    canvas.commit()
                except Exception:
                    pass
                tb = traceback.format_exc()
                err_box.append(tb[-1400:])

        th = threading.Thread(target=_worker, name="sky-script-exec", daemon=True)
        th.start()
        th.join(timeout=budget)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        stdout = buf.getvalue()
        if len(stdout) > 2800:
            stdout = stdout[:2800] + "\n... [stdout truncated]"

        if th.is_alive():
            return {
                "ok": False,
                "error": f"sky_script exceeded timeout ({budget:.1f}s)",
                "elapsed_ms": elapsed_ms,
                "stdout": stdout,
                "canvas_drawn": canvas.drawn_count,
                "_did_desktop": inp.did_desktop,
                "_extra_images": extra_images,
            }

        if err_box:
            return {
                "ok": False,
                "error": err_box[0],
                "elapsed_ms": elapsed_ms,
                "stdout": stdout,
                "canvas_drawn": canvas.drawn_count,
                "_did_desktop": inp.did_desktop,
                "_extra_images": extra_images,
            }

        out: dict[str, Any] = {
            "ok": True,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout,
            "result": _to_json_safe(ns.get("result")),
            "canvas_drawn": canvas.drawn_count,
            "_did_desktop": inp.did_desktop,
        }
        if extra_images:
            out["_extra_images"] = extra_images
        return out
