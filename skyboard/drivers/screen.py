# -*- coding: utf-8 -*-
"""Screen capture (Win32 BitBlt), invisible 0..1000 model grid, user stroke compositing, and 3x zoom_crop."""

from __future__ import annotations

import base64
import ctypes
import json
import struct
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if hasattr(ctypes, "windll"):
    import win32clipboard
    import win32con
    import win32gui
    import win32ui

    _user32 = ctypes.windll.user32
else:
    _user32 = None


def get_screen_size() -> tuple[int, int]:
    if _user32 is None:
        return 1920, 1080
    return int(_user32.GetSystemMetrics(0)), int(_user32.GetSystemMetrics(1))


def set_clipboard_text(text: str) -> bool:
    if _user32 is None:
        return False
    for attempt in range(4):
        try:
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
            finally:
                win32clipboard.CloseClipboard()
            return True
        except Exception:
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass
            if attempt < 3:
                time.sleep(0.025)
    return False


def get_clipboard_text() -> str | None:
    """Read plain UTF-16 text from Windows clipboard (with brief lock retry)."""
    if _user32 is None:
        return None
    for attempt in range(4):
        try:
            win32clipboard.OpenClipboard()
            try:
                if win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_UNICODETEXT):
                    data = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
                    return str(data) if data is not None else ""
                return None
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass
            if attempt < 3:
                time.sleep(0.025)
    return None


def _dib_bytes_to_jpeg_b64(dib: bytes, max_width: int = 1280) -> tuple[str, tuple[int, int]] | None:
    """Decode raw Win32 CF_DIB bytes into a base64 JPEG cleanly from any thread."""
    if not dib or len(dib) < 40:
        return None
    try:
        hdr_size = struct.unpack_from("<I", dib, 0)[0]
        if hdr_size < 40 or hdr_size > len(dib):
            return None
        w, h, _planes, bpp, comp = struct.unpack_from("<iiHHI", dib, 4)
        # Reconstruct minimal 14-byte BITMAPFILEHEADER so cv2.imdecode handles 24/32bpp & bitfields natively
        extra_masks = 12 if (hdr_size == 40 and comp == 3) else 0
        clr_used = struct.unpack_from("<I", dib, 32)[0]
        palette_bytes = (clr_used * 4) if clr_used else ((1 << bpp) * 4 if bpp <= 8 else 0)
        pixel_offset = 14 + hdr_size + extra_masks + palette_bytes
        bf = struct.pack("<2sIHHI", b"BM", 14 + len(dib), 0, 0, pixel_offset)
        arr = np.frombuffer(bf + dib, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        ih, iw = img.shape[:2]
        if iw > max_width:
            img = cv2.resize(img, (max_width, int(ih * max_width / iw)), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        return base64.b64encode(enc.tobytes()).decode("ascii"), (iw, ih)
    except Exception:
        return None


def get_clipboard_snapshot() -> dict[str, Any]:
    """Inspect Windows clipboard: supports text, file paths (CF_HDROP), and bitmap images (CF_DIB)."""
    if _user32 is None:
        return {"ok": True, "kind": "empty"}
    for attempt in range(4):
        try:
            win32clipboard.OpenClipboard()
            try:
                if win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_UNICODETEXT):
                    txt = str(win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT) or "")
                    return {"ok": True, "kind": "text", "text": txt}
                if win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_HDROP):
                    files = list(win32clipboard.GetClipboardData(win32clipboard.CF_HDROP) or [])
                    return {"ok": True, "kind": "files", "files": [str(f) for f in files]}
                if win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_DIB):
                    dib = bytes(win32clipboard.GetClipboardData(win32clipboard.CF_DIB))
                    dec = _dib_bytes_to_jpeg_b64(dib)
                    if dec:
                        b64, (iw, ih) = dec
                        return {"ok": True, "kind": "image", "width": iw, "height": ih, "image_b64": b64}
                    return {"ok": True, "kind": "image", "note": "clipboard contains image (unsupported DIB format)"}
                return {"ok": True, "kind": "empty"}
            finally:
                win32clipboard.CloseClipboard()
        except Exception as e:
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass
            if attempt < 3:
                time.sleep(0.025)
            else:
                return {"ok": False, "kind": "error", "error": str(e)}
    return {"ok": True, "kind": "empty"}


class ClipboardDocumentBuffer:
    """
    Clipboard-as-a-Document working buffer (`state/clipboard_buf.txt`):
    - Explicit snapshot pull/read/edit/push avoids background race conditions with user copies.
    - Keeps a 1-slot saved user clipboard so automated `cua_type` / pull ops never destroy user's copy.
    - Supports numbered line views, keyword grep, exact `old_text -> new_text` edits, line-range edits,
      and optional syntax validation (e.g. JSON) BEFORE writing back to system clipboard!
    """

    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.buf_path = state_dir / "clipboard_buf.txt"
        self.saved_user_text: str | None = None
        self.last_text: str = ""
        self.updated_at: float = 0.0

    def backup_user_clipboard(self) -> str | None:
        cur = get_clipboard_text()
        if cur is not None:
            self.saved_user_text = cur
        return cur

    def restore_user_clipboard(self) -> bool:
        if self.saved_user_text is None:
            return False
        return set_clipboard_text(self.saved_user_text)

    def _save_buf(self, text: str) -> None:
        self.last_text = text
        self.updated_at = time.time()
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            self.buf_path.write_text(text, encoding="utf-8")
        except Exception:
            pass

    def sync_from_system(self) -> dict[str, Any]:
        snap = get_clipboard_snapshot()
        if snap.get("kind") == "text":
            self._save_buf(str(snap.get("text") or ""))
        return snap

    def format_view(
        self,
        text: str,
        *,
        start_line: int = 1,
        max_lines: int = 120,
        query: str = "",
    ) -> dict[str, Any]:
        lines = text.splitlines()
        total_lines = len(lines)
        start = max(1, int(start_line))
        limit = max(1, min(300, int(max_lines)))
        q = (query or "").strip().lower()

        if q:
            matched: list[str] = []
            for idx, ln in enumerate(lines, 1):
                if q in ln.lower():
                    matched.append(f"{idx:>4} | {ln}")
                    if len(matched) >= limit:
                        break
            return {
                "ok": True,
                "kind": "text",
                "buffer_path": str(self.buf_path),
                "total_chars": len(text),
                "total_lines": total_lines,
                "query": query,
                "matched_count": len(matched),
                "content": "\n".join(matched) if matched else "(未匹配到包含关键字的行)",
            }

        end = min(total_lines, start + limit - 1)
        numbered = [f"{i:>4} | {lines[i - 1]}" for i in range(start, end + 1)]
        view = "\n".join(numbered)
        if len(view) > 12000:
            view = view[:12000] + "\n... [当前片段超过 12000 字已截断，请用 start_line / query 分段查看]"
        return {
            "ok": True,
            "kind": "text",
            "buffer_path": str(self.buf_path),
            "total_chars": len(text),
            "total_lines": total_lines,
            "showing_lines": [start, end] if total_lines else [0, 0],
            "has_more": end < total_lines,
            "content": view,
        }

    def edit_and_write(
        self,
        *,
        edits: list[dict[str, Any]] | None = None,
        content: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        validate: str = "none",
        write_system: bool = True,
    ) -> dict[str, Any]:
        # Load latest buffer (falling back to live system clipboard or disk buffer)
        base = get_clipboard_text()
        if base is None:
            if self.buf_path.exists():
                base = self.buf_path.read_text(encoding="utf-8", errors="replace")
            else:
                base = self.last_text

        updated = base
        applied_ops = 0
        if content is not None and start_line is None and not edits:
            updated = str(content)
            applied_ops = 1
        elif start_line is not None and content is not None:
            lines = base.splitlines(keepends=True)
            s_idx = max(0, int(start_line) - 1)
            e_idx = int(end_line) if end_line is not None else (s_idx + 1)
            e_idx = max(s_idx, min(len(lines), e_idx))
            rep = str(content)
            if rep and not rep.endswith("\n") and e_idx < len(lines):
                rep += "\n"
            lines[s_idx:e_idx] = [rep]
            updated = "".join(lines)
            applied_ops = 1
        elif edits:
            for idx, ed in enumerate(edits):
                if not isinstance(ed, dict):
                    continue
                old_t = str(ed.get("old_text") if "old_text" in ed else ed.get("old", ""))
                new_t = str(ed.get("new_text") if "new_text" in ed else ed.get("new", ""))
                replace_all = bool(ed.get("replace_all", False))
                if not old_t:
                    return {"ok": False, "error": f"edit #{idx + 1} missing non-empty old_text"}
                cnt = updated.count(old_t)
                if cnt == 0:
                    return {
                        "ok": False,
                        "error": f"edit #{idx + 1} old_text not found in clipboard buffer",
                        "snippet": old_t[:80],
                    }
                if cnt > 1 and not replace_all:
                    return {
                        "ok": False,
                        "error": f"edit #{idx + 1} old_text matched {cnt} times; include more surrounding context or set replace_all=true",
                    }
                updated = updated.replace(old_t, new_t) if replace_all else updated.replace(old_t, new_t, 1)
                applied_ops += 1
        else:
            return {"ok": False, "error": "Provide either edits=[{old_text,new_text}], content=..., or start_line+content"}

        val_mode = (validate or "none").strip().lower()
        if val_mode == "json":
            try:
                json.loads(updated)
            except json.JSONDecodeError as e:
                err_lines = updated.splitlines()
                lo = max(0, e.lineno - 3)
                hi = min(len(err_lines), e.lineno + 2)
                ctx_lines = "\n".join(f"{i + 1:>4} | {err_lines[i]}" for i in range(lo, hi))
                return {
                    "ok": False,
                    "error": f"JSON syntax error at line {e.lineno} col {e.colno}: {e.msg}",
                    "around_error": ctx_lines,
                    "note": "System clipboard was NOT overwritten; fix the edit and retry.",
                }

        self._save_buf(updated)
        written = set_clipboard_text(updated) if write_system else False
        return {
            "ok": True,
            "applied_ops": applied_ops,
            "validated": val_mode,
            "written_to_clipboard": written,
            "total_chars": len(updated),
            "total_lines": len(updated.splitlines()),
            "buffer_path": str(self.buf_path),
        }


def get_window_norm_rect(hwnd: int) -> list[int] | None:
    if _user32 is None or not hwnd or not win32gui.IsWindow(hwnd):
        return None
    try:
        sw, sh = get_screen_size()
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        return [
            max(0, min(1000, int(l * 1000 / max(1, sw)))),
            max(0, min(1000, int(t * 1000 / max(1, sh)))),
            max(0, min(1000, int(r * 1000 / max(1, sw)))),
            max(0, min(1000, int(b * 1000 / max(1, sh)))),
        ]
    except Exception:
        return None


def grab_screen_bgr() -> np.ndarray:
    """Fast Win32 BitBlt capture (auto-excludes WDA_EXCLUDEFROMCAPTURE cloaked windows)."""
    if _user32 is None:
        return np.zeros((1080, 1920, 3), dtype=np.uint8)
    w, h = get_screen_size()
    hdesktop = win32gui.GetDesktopWindow()
    hdc = win32gui.GetWindowDC(hdesktop)
    mfc_dc = win32ui.CreateDCFromHandle(hdc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(bmp)
    try:
        save_dc.BitBlt((0, 0), (w, h), mfc_dc, (0, 0), win32con.SRCCOPY)
        raw = bmp.GetBitmapBits(True)
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
    finally:
        win32gui.DeleteObject(bmp.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(hdesktop, hdc)


def stroke_bounding_boxes(strokes: list[list[tuple[float, float]]]) -> list[list[int]]:
    """Convert normalized (0..1000) user stroke polylines into compact [x1, y1, x2, y2] boxes."""
    boxes: list[list[int]] = []
    for st in strokes:
        if not st:
            continue
        xs = [p[0] for p in st]
        ys = [p[1] for p in st]
        x1 = max(0, min(1000, int(min(xs))))
        y1 = max(0, min(1000, int(min(ys))))
        x2 = max(0, min(1000, int(max(xs))))
        y2 = max(0, min(1000, int(max(ys))))
        boxes.append([x1, y1, max(x1 + 4, x2), max(y1 + 4, y2)])
    return boxes


def encode_model_frame(
    bgr: np.ndarray,
    *,
    active_rect: list[int] | None = None,
    user_strokes: list[list[tuple[float, float]]] | None = None,
    max_width: int = 1280,
    quality: int = 80,
) -> tuple[str, int]:
    """Composite invisible 0..1000 ruler grid + active window rect + glowing cyan user strokes for the VLM."""
    h, w = bgr.shape[:2]
    if w > max_width:
        nh = int(h * max_width / w)
        img = cv2.resize(bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
    else:
        img = bgr.copy()
    ih, iw = img.shape[:2]

    # Subtle 100-unit ruler grid (invisible on user screen, huge boost to VLM precision)
    overlay = img.copy()
    for step in range(100, 1000, 100):
        px = int(step * iw / 1000)
        py = int(step * ih / 1000)
        cv2.line(overlay, (px, 0), (px, ih), (180, 220, 255), 1)
        cv2.line(overlay, (0, py), (iw, py), (180, 220, 255), 1)
    cv2.addWeighted(overlay, 0.26, img, 0.74, 0, img)

    for step in range(100, 1000, 100):
        px = int(step * iw / 1000)
        py = int(step * ih / 1000)
        cv2.putText(img, str(step), (px + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, str(step), (px + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 100), 1, cv2.LINE_AA)
        cv2.putText(img, str(step), (3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, str(step), (3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 100), 1, cv2.LINE_AA)

    if active_rect and len(active_rect) == 4:
        rx1 = int(active_rect[0] * iw / 1000)
        ry1 = int(active_rect[1] * ih / 1000)
        rx2 = int(active_rect[2] * iw / 1000)
        ry2 = int(active_rect[3] * ih / 1000)
        cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (0, 230, 120), 2)

    # Composite user's hand-drawn strokes in vivid cyan (BGR: 255, 235, 0) with dark outline
    if user_strokes:
        for st in user_strokes:
            if len(st) == 1:
                cx = int(st[0][0] * iw / 1000)
                cy = int(st[0][1] * ih / 1000)
                cv2.circle(img, (cx, cy), 8, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), 6, (255, 235, 0), -1, cv2.LINE_AA)
            elif len(st) >= 2:
                pts = np.array([[int(p[0] * iw / 1000), int(p[1] * ih / 1000)] for p in st], dtype=np.int32)
                cv2.polylines(img, [pts], False, (0, 0, 0), 7, cv2.LINE_AA)
                cv2.polylines(img, [pts], False, (255, 235, 0), 4, cv2.LINE_AA)

    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    raw = enc.tobytes() if ok else b""
    return base64.b64encode(raw).decode("ascii"), len(raw)


def crop_zoom_with_ruler(bgr: np.ndarray, box: list[int]) -> tuple[str, str]:
    """3x lossless crop from raw 1080p frame with fine global 0..1000 ruler ticks."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [max(0, min(1000, int(v))) for v in box]
    if x2 <= x1:
        x1, x2 = max(0, x1 - 60), min(1000, x1 + 60)
    if y2 <= y1:
        y1, y2 = max(0, y1 - 60), min(1000, y1 + 60)
    px1, py1 = int(x1 * w / 1000), int(y1 * h / 1000)
    px2, py2 = max(px1 + 16, int(x2 * w / 1000)), max(py1 + 16, int(y2 * h / 1000))
    crop = bgr[py1:py2, px1:px2]
    scale = min(3.0, 960.0 / max(1, crop.shape[1]))
    zoom = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    zh, zw = zoom.shape[:2]

    step = 20 if (x2 - x1) <= 220 else 50
    ov = zoom.copy()
    for gx in range((x1 // step + 1) * step, x2, step):
        lx = int((gx - x1) * zw / max(1, x2 - x1))
        cv2.line(ov, (lx, 0), (lx, zh), (0, 255, 255), 1)
    for gy in range((y1 // step + 1) * step, y2, step):
        ly = int((gy - y1) * zh / max(1, y2 - y1))
        cv2.line(ov, (0, ly), (zw, ly), (0, 255, 255), 1)
    cv2.addWeighted(ov, 0.35, zoom, 0.65, 0, zoom)

    for gx in range((x1 // step + 1) * step, x2, step):
        lx = int((gx - x1) * zw / max(1, x2 - x1))
        cv2.putText(zoom, str(gx), (lx + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(zoom, str(gx), (lx + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    for gy in range((y1 // step + 1) * step, y2, step):
        ly = int((gy - y1) * zh / max(1, y2 - y1))
        cv2.putText(zoom, str(gy), (3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(zoom, str(gy), (3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

    _, enc = cv2.imencode(".jpg", zoom, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return base64.b64encode(enc.tobytes()).decode("ascii"), f"zoom_crop global=[{x1},{y1},{x2},{y2}]"
