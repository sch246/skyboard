# -*- coding: utf-8 -*-
"""
Zero-Dependency Windows Offline OCR Driver (WinRT `Windows.Media.Ocr.OcrEngine`).

Maintains a single lazy-started warm PowerShell worker over UTF-8 JSON-lines stdio so
repeated ROI OCR calls avoid PowerShell startup overhead (~40-90ms per ROI, ~300ms full 1080p,
with built-in zh-Hans-CN + en-US offline recognition).

Also provides Yuzu-style normalized exact/contains/fuzzy matching for `wait_screen(text=...)`.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

import cv2
import numpy as np

_PS_WORKER_SCRIPT = r"""
[Console]::InputEncoding = [Text.Encoding]::UTF8
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
  $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
  $netTask.Wait(-1) | Out-Null
  return $netTask.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {
  [Console]::Out.WriteLine('{"ok":false,"error":"OcrEngine unavailable"}')
  [Console]::Out.Flush()
  exit 1
}
$langTag = $engine.RecognizerLanguage.LanguageTag
[Console]::Out.WriteLine(('{"ok":true,"ready":true,"lang":"' + $langTag + '"}'))
[Console]::Out.Flush()

while ($null -ne ($line = [Console]::In.ReadLine())) {
  $b64 = $line.Trim()
  if ($b64 -eq '__QUIT__') { break }
  if (-not $b64) { continue }
  $ms = $null
  $rtStream = $null
  $bmp = $null
  try {
    $bytes = [Convert]::FromBase64String($b64)
    $ms = New-Object System.IO.MemoryStream (,$bytes)
    $rtStream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
    $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($rtStream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $w = [int]$bmp.PixelWidth
    $h = [int]$bmp.PixelHeight
    $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $items = New-Object System.Collections.ArrayList
    foreach ($ln in $res.Lines) {
      $x1 = 1e9; $y1 = 1e9; $x2 = 0.0; $y2 = 0.0
      foreach ($wd in $ln.Words) {
        $r = $wd.BoundingRect
        if ($r.X -lt $x1) { $x1 = $r.X }
        if ($r.Y -lt $y1) { $y1 = $r.Y }
        if (($r.X + $r.Width) -gt $x2) { $x2 = $r.X + $r.Width }
        if (($r.Y + $r.Height) -gt $y2) { $y2 = $r.Y + $r.Height }
      }
      if ($x2 -le $x1) { $x1 = 0; $y1 = 0; $x2 = $w; $y2 = $h }
      $null = $items.Add(@{
        text = [string]$ln.Text
        box  = @([int][Math]::Round($x1), [int][Math]::Round($y1), [int][Math]::Round($x2), [int][Math]::Round($y2))
      })
    }
    $out = @{ ok = $true; w = $w; h = $h; items = $items } | ConvertTo-Json -Compress -Depth 5
    [Console]::Out.WriteLine($out)
    [Console]::Out.Flush()
  } catch {
    $err = @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress
    [Console]::Out.WriteLine($err)
    [Console]::Out.Flush()
  } finally {
    if ($null -ne $bmp) { try { $bmp.Dispose() } catch {} }
    if ($null -ne $rtStream) { try { $rtStream.Dispose() } catch {} }
    if ($null -ne $ms) { try { $ms.Dispose() } catch {} }
  }
}
"""


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", "", s or "").casefold()


def match_ocr_text(items: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Rank OCR items against *query* using Yuzu-style exact > contains > fuzzy matching."""
    q = (query or "").strip()
    if not q:
        return [dict(it) for it in items]
    q_norm = _norm_text(q)
    if not q_norm:
        return []
    q_counts = Counter(q_norm)
    ranked: list[tuple[int, float, int, int, dict[str, Any]]] = []
    for it in items:
        t_norm = _norm_text(str(it.get("text") or ""))
        if not t_norm:
            continue
        box = it.get("box") or [0, 0, 0, 0]
        cx, cy = (it.get("center") or [0, 0])[:2]
        if t_norm == q_norm:
            ranked.append((0, 1.0, int(cy), int(cx), {**it, "match": "exact"}))
        elif q_norm in t_norm:
            ranked.append((1, len(q_norm) / len(t_norm), int(cy), int(cx), {**it, "match": "contains"}))
        elif len(t_norm) >= 2 and t_norm in q_norm:
            ranked.append((2, len(t_norm) / len(q_norm), int(cy), int(cx), {**it, "match": "contains"}))
        elif len(q_norm) >= 2:
            common = sum((q_counts & Counter(t_norm)).values())
            cov = common / len(q_norm)
            seq = SequenceMatcher(None, q_norm, t_norm).ratio()
            if cov >= 0.65 or seq >= 0.65:
                ranked.append((3, cov + seq, int(cy), int(cx), {**it, "match": "fuzzy"}))
    ranked.sort(key=lambda r: (r[0], -r[1], r[2], r[3]))
    return [r[4] for r in ranked]


class WinOcrClient:
    """Lazy-started persistent WinRT OCR worker (Windows 10/11 built-in, zero pip deps)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.lang: str = ""
        self.available: bool = os.name == "nt"

    def _ensure_started_locked(self) -> bool:
        if os.name != "nt":
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        self._close_locked()
        try:
            enc = base64.b64encode(_PS_WORKER_SCRIPT.encode("utf-16-le")).decode("ascii")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=flags,
            )
            assert proc.stdout is not None
            ready_line = proc.stdout.readline().strip()
            if not ready_line:
                proc.kill()
                self.available = False
                return False
            info = json.loads(ready_line)
            if not info.get("ok"):
                proc.kill()
                self.available = False
                return False
            self._proc = proc
            self.lang = str(info.get("lang") or "")
            self.available = True
            return True
        except Exception:
            self.available = False
            return False

    def _close_locked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write("__QUIT__\n")
                    self._proc.stdin.flush()
            except Exception:
                pass
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def recognize_bgr(self, bgr: np.ndarray, region_norm: list[int] | None = None) -> list[dict[str, Any]]:
        """
        Run offline WinRT OCR on full *bgr* or normalized 0..1000 *region_norm* [x1,y1,x2,y2].
        Returns list of `{"text": str, "box": [x1,y1,x2,y2], "center": [cx,cy]}` in global 0..1000 coords.
        """
        if os.name != "nt" or bgr is None or bgr.size == 0:
            return []
        H, W = bgr.shape[:2]
        px1, py1, px2, py2 = 0, 0, W, H
        if region_norm and len(region_norm) == 4:
            rx1, ry1, rx2, ry2 = [max(0.0, min(1000.0, float(v))) for v in region_norm]
            px1 = max(0, min(W - 2, int(min(rx1, rx2) * W / 1000.0)))
            py1 = max(0, min(H - 2, int(min(ry1, ry2) * H / 1000.0)))
            px2 = max(px1 + 2, min(W, int(max(rx1, rx2) * W / 1000.0)))
            py2 = max(py1 + 2, min(H, int(max(ry1, ry2) * H / 1000.0)))
        crop = bgr[py1:py2, px1:px2]
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            return []

        # Upscale small crops slightly so WinRT OCR reads crisp small UI fonts reliably
        scale = 1.0
        if max(crop.shape[0], crop.shape[1]) < 420:
            scale = 2.0
            crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)

        with self._lock:
            if not self._ensure_started_locked():
                return []
            try:
                ok_enc, buf = cv2.imencode(".png", crop)
                if not ok_enc:
                    return []
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(b64 + "\n")
                self._proc.stdin.flush()
                raw_line = self._proc.stdout.readline().strip()
                if not raw_line:
                    self._close_locked()
                    return []
                resp = json.loads(raw_line)
                if not resp.get("ok"):
                    return []
                out: list[dict[str, Any]] = []
                for it in resp.get("items") or []:
                    b = it.get("box") or [0, 0, 0, 0]
                    gx1 = int(round((px1 + b[0] / scale) * 1000.0 / max(1, W)))
                    gy1 = int(round((py1 + b[1] / scale) * 1000.0 / max(1, H)))
                    gx2 = int(round((px1 + b[2] / scale) * 1000.0 / max(1, W)))
                    gy2 = int(round((py1 + b[3] / scale) * 1000.0 / max(1, H)))
                    out.append({
                        "text": str(it.get("text") or ""),
                        "box": [gx1, gy1, gx2, gy2],
                        "center": [(gx1 + gx2) // 2, (gy1 + gy2) // 2],
                    })
                return out
            except Exception:
                self._close_locked()
                return []
