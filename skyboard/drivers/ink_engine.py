# -*- coding: utf-8 -*-
"""
Organic Hand-Drawn Ink Engine (pure geometry, zero Qt/Win32 hard dependency).

Inspired by SkydivePen / SkydiveInk's two-thirds power-law pressure ribbon,
natural wrist bow, and two-flick hand-drawn arrowheads — tailored for sharp
Win10 LWA_COLORKEY rendering (opaque ink polygon + dark contrast halo, zero
semi-transparent magenta fringing) while leaving all spatial choices to the Agent.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any


Point = tuple[float, float]
RectTuple = tuple[float, float, float, float]  # (x, y, w, h)


def _seed_hash(tag: str) -> int:
    digest = hashlib.blake2b(tag.encode("utf-8", errors="ignore"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _det_rand(seed: int, idx: int) -> float:
    """Deterministic pseudo-random in [-1.0, 1.0] so hand-drawn strokes never jitter between frames."""
    x = (seed ^ ((idx + 1) * 0x9E3779B1)) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return (x / 2147483647.5) - 1.0


def _ease_out(t: float) -> float:
    u = max(0.0, min(1.0, t))
    inv = 1.0 - u
    return 1.0 - inv * inv * inv


def _polyline_lengths(pts: list[Point]) -> list[float]:
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    return cum


def _resample_uniform(pts: list[Point], step_px: float = 3.5) -> list[Point]:
    """Resample polyline to near-uniform arc-length spacing."""
    if len(pts) <= 1:
        return list(pts)
    cum = _polyline_lengths(pts)
    total = cum[-1]
    if total < 1e-3:
        return [pts[0]]
    n = max(3, min(320, int(round(total / max(1.5, step_px))) + 1))
    out: list[Point] = []
    seg = 0
    for i in range(n):
        d = (total * i) / (n - 1)
        while seg < len(cum) - 2 and cum[seg + 1] < d:
            seg += 1
        d0, d1 = cum[seg], cum[seg + 1]
        frac = 0.0 if d1 <= d0 + 1e-6 else (d - d0) / (d1 - d0)
        x = pts[seg][0] + (pts[seg + 1][0] - pts[seg][0]) * frac
        y = pts[seg][1] + (pts[seg + 1][1] - pts[seg][1]) * frac
        out.append((x, y))
    return out


def _trim_tail_px(pts: list[Point], trim_px: float) -> list[Point]:
    """Trim the last `trim_px` along arc length so an arrow stops slightly short of a button's text."""
    if trim_px <= 0.5 or len(pts) < 2:
        return pts
    cum = _polyline_lengths(pts)
    total = cum[-1]
    keep = max(min(total * 0.45, 16.0), total - trim_px)
    if keep >= total - 0.5:
        return pts
    out: list[Point] = [pts[0]]
    for i in range(1, len(pts)):
        if cum[i] < keep:
            out.append(pts[i])
        else:
            d0, d1 = cum[i - 1], cum[i]
            frac = 0.0 if d1 <= d0 + 1e-6 else (keep - d0) / (d1 - d0)
            x = pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * frac
            y = pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * frac
            out.append((x, y))
            break
    return out


def sample_bow_curve(
    a: Point,
    b: Point,
    *,
    bend: float | None = None,
    seed: int = 0,
    step_px: float = 3.5,
) -> list[Point]:
    """
    Generate a natural hand-drawn curved stroke from `a` to `b`.
    `bend`: optional signed curvature ratio (e.g. 0.14 or -0.14); None picks a pleasant wrist arc.
    """
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 2.0:
        return [a, b]
    ux, uy = dx / length, dy / length
    # Perpendicular normal
    nx, ny = -uy, ux

    if bend is not None:
        arc = max(-min(length * 0.35, 95.0), min(min(length * 0.35, 95.0), float(bend) * length))
    else:
        # Subtle wrist arc: bends gently outward (slightly upper/left-handed natural curve)
        slant = min(abs(dx), abs(dy)) / max(length, 1.0)
        mag = min(length * (0.10 + 0.05 * slant), 26.0)
        mag *= 0.85 + 0.30 * abs(_det_rand(seed, 1))
        side = 1.0 if (dx >= 0.0) else -1.0
        # Slight upward preference so arrows over text arch gracefully
        if dy > 0 and abs(dx) > abs(dy) * 0.4:
            side = -1.0 if dx > 0 else 1.0
        arc = mag * side

    # Slightly asymmetric quadratic control point (t ~ 0.44..0.56) feels unmistakably hand-drawn
    mid_t = 0.50 + 0.07 * _det_rand(seed, 2)
    cx = a[0] + dx * mid_t + nx * arc
    cy = a[1] + dy * mid_t + ny * arc

    # Gentle low-frequency organic wobble (1.0..1.8px) anchored to 0 at endpoints
    wobble_amp = min(1.8, length * 0.008) * (0.6 + 0.4 * abs(_det_rand(seed, 3)))
    wobble_freq = 2.0 * math.pi * (1.2 + 0.6 * abs(_det_rand(seed, 4)))
    wobble_phase = _det_rand(seed, 5) * math.pi

    n = max(10, min(140, int(round(length / max(2.0, step_px))) + 1))
    raw: list[Point] = []
    for i in range(n):
        t = i / (n - 1)
        mt = 1.0 - t
        px = mt * mt * a[0] + 2.0 * mt * t * cx + t * t * b[0]
        py = mt * mt * a[1] + 2.0 * mt * t * cy + t * t * b[1]
        env = math.sin(math.pi * t)
        w = math.sin(wobble_freq * t + wobble_phase) * wobble_amp * env
        raw.append((px + nx * w, py + ny * w))
    return _resample_uniform(raw, step_px=step_px)


def sample_smooth_polyline(points: list[Point], *, seed: int = 0, step_px: float = 3.5) -> list[Point]:
    """
    Smooth an Agent-provided polyline via midpoint quadratic splines (PenStroke.through)
    so multi-point routes around game HUDs/obstacles flow like freehand marker strokes.
    """
    if len(points) <= 1:
        return list(points)
    if len(points) == 2:
        return sample_bow_curve(points[0], points[1], seed=seed, step_px=step_px)

    dense: list[Point] = [points[0]]
    p_cur = points[0]
    for i in range(1, len(points) - 1):
        ctrl = points[i]
        nxt = points[i + 1]
        end = ((ctrl[0] + nxt[0]) * 0.5, (ctrl[1] + nxt[1]) * 0.5) if i < len(points) - 2 else nxt
        seg_len = math.hypot(ctrl[0] - p_cur[0], ctrl[1] - p_cur[1]) + math.hypot(end[0] - ctrl[0], end[1] - ctrl[1])
        sub_n = max(4, min(32, int(round(seg_len / 5.0))))
        for k in range(1, sub_n + 1):
            t = k / sub_n
            mt = 1.0 - t
            px = mt * mt * p_cur[0] + 2.0 * mt * t * ctrl[0] + t * t * end[0]
            py = mt * mt * p_cur[1] + 2.0 * mt * t * ctrl[1] + t * t * end[1]
            dense.append((px, py))
        p_cur = end
    return _resample_uniform(dense, step_px=step_px)


def sample_hand_loop(cx: float, cy: float, r: float, *, seed: int = 0) -> list[Point]:
    """Hand-drawn circle that closes slightly past and outside where it began (PenStroke.loop)."""
    n = max(36, min(110, int(round(2.0 * math.pi * max(12.0, r) / 5.0))))
    sweep = 2.0 * math.pi + 0.24 + 0.08 * _det_rand(seed, 10)
    start_a = -0.72 * math.pi + 0.22 * _det_rand(seed, 11)
    ecc_x = 1.0 + 0.035 * _det_rand(seed, 12)
    ecc_y = 1.0 - 0.030 * _det_rand(seed, 13)
    wob_p = _det_rand(seed, 14) * math.pi
    pts: list[Point] = []
    for i in range(n + 1):
        t = i / n
        a = start_a + sweep * t
        rad = r + (t - 0.5) * 3.0 + math.sin(a * 2.0 + wob_p) * min(2.0, r * 0.04)
        pts.append((cx + rad * ecc_x * math.cos(a), cy + rad * ecc_y * math.sin(a)))
    return _resample_uniform(pts, step_px=4.0)


def _pen_speeds_and_times(pts: list[Point], step_px: float = 3.5) -> tuple[list[float], list[float]]:
    """
    Two-thirds power-law hand speed model (PenPace):
    hand accelerates in straight runs, slows into bends & ends, presses harder where slow.
    """
    n = len(pts)
    if n <= 2:
        return [1.0] * n, [0.0, 1.0][:n]
    turn = [0.0] * n
    for i in range(1, n - 1):
        a1 = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
        a0 = math.atan2(pts[i][1] - pts[i - 1][1], pts[i][0] - pts[i - 1][0])
        da = a1 - a0
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi
        turn[i] = abs(da)

    reach = 3
    speeds: list[float] = []
    for i in range(n):
        bend = sum(turn[max(0, i - reach) : min(n, i + reach + 1)])
        curve = bend / ((2 * reach + 1) * max(1.0, step_px)) * 42.0
        ends = min(i, n - 1 - i) / max(1.0, n * 0.20)
        sp = ((1.0 + curve) ** -0.45) * (0.32 + 0.68 * math.sin(min(1.0, ends) * math.pi * 0.5))
        speeds.append(max(0.15, sp))

    times = [0.0] * n
    for i in range(1, n):
        times[i] = times[i - 1] + 2.0 / (speeds[i - 1] + speeds[i])
    total = times[-1] or 1.0
    times = [t / total for t in times]
    return speeds, times


def slice_by_progress(pts: list[Point], progress: float) -> list[Point]:
    """Return prefix of `pts` reached at hand-paced normalized time `progress in [0, 1]`."""
    if progress >= 0.999 or len(pts) <= 2:
        return pts
    if progress <= 0.001:
        return []
    _, times = _pen_speeds_and_times(pts)
    # Find index where times[i] >= progress
    hi = len(pts) - 1
    for i in range(1, len(times)):
        if times[i] >= progress:
            hi = i
            break
    if hi <= 1:
        t0, t1 = times[0], times[1]
        frac = 0.0 if t1 <= t0 + 1e-6 else (progress - t0) / (t1 - t0)
        p = (pts[0][0] + (pts[1][0] - pts[0][0]) * frac, pts[0][1] + (pts[1][1] - pts[0][1]) * frac)
        return [pts[0], p]
    t0, t1 = times[hi - 1], times[hi]
    frac = 0.0 if t1 <= t0 + 1e-6 else max(0.0, min(1.0, (progress - t0) / (t1 - t0)))
    end_pt = (
        pts[hi - 1][0] + (pts[hi][0] - pts[hi - 1][0]) * frac,
        pts[hi - 1][1] + (pts[hi][1] - pts[hi - 1][1]) * frac,
    )
    return pts[:hi] + [end_pt]


def build_ink_ribbon(
    pts: list[Point],
    width: float = 4.2,
    *,
    taper_in: bool = True,
    taper_out: bool = False,
    halo_extra: float = 1.9,
) -> tuple[list[Point], list[Point]]:
    """
    Convert sampled centerline points into `(halo_polygon, ink_polygon)` with pressure-varied width.
    Opaque polygons render razor-sharp under Win10 LWA_COLORKEY with zero magenta fringing.
    """
    n = len(pts)
    if n < 2:
        return [], []
    cum = _polyline_lengths(pts)
    total = cum[-1]
    if total < 1.0:
        return [], []

    speeds, _ = _pen_speeds_and_times(pts)
    in_len = min(14.0, total * 0.28)
    out_len = min(18.0, total * 0.35)

    # Smooth vertex normals
    normals: list[Point] = []
    for i in range(n):
        if i == 0:
            dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
        elif i == n - 1:
            dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        ln = math.hypot(dx, dy) or 1.0
        normals.append((-dy / ln, dx / ln))

    ink_l: list[Point] = []
    ink_r: list[Point] = []
    halo_l: list[Point] = []
    halo_r: list[Point] = []

    for i in range(n):
        press = 1.15 - 0.27 * speeds[i]
        s_fac = (0.42 + 0.58 * _ease_out(cum[i] / max(1.0, in_len))) if taper_in else 1.0
        e_fac = (0.30 + 0.70 * _ease_out((total - cum[i]) / max(1.0, out_len))) if taper_out else 1.0
        hw = max(0.85, (width * 0.5) * press * s_fac * e_fac)
        hhw = hw + halo_extra
        px, py = pts[i]
        nx, ny = normals[i]
        ink_l.append((px + nx * hw, py + ny * hw))
        ink_r.append((px - nx * hw, py - ny * hw))
        halo_l.append((px + nx * hhw, py + ny * hhw))
        halo_r.append((px - nx * hhw, py - ny * hhw))

    # Rounded endcaps (3-point semicircle cap at start & end)
    def _cap(center: Point, tangent_dir: Point, radius: float) -> list[Point]:
        ang = math.atan2(tangent_dir[1], tangent_dir[0])
        return [
            (center[0] + math.cos(ang + da) * radius, center[1] + math.sin(ang + da) * radius)
            for da in (-0.9, 0.0, 0.9)
        ]

    start_dir = (pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
    end_dir = (pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
    hw0 = max(0.85, math.hypot(ink_l[0][0] - pts[0][0], ink_l[0][1] - pts[0][1]))
    hw1 = max(0.85, math.hypot(ink_l[-1][0] - pts[-1][0], ink_l[-1][1] - pts[-1][1]))

    ink_poly = ink_l + _cap(pts[-1], end_dir, hw1) + list(reversed(ink_r)) + _cap(pts[0], start_dir, hw0)
    halo_poly = (
        halo_l
        + _cap(pts[-1], end_dir, hw1 + halo_extra)
        + list(reversed(halo_r))
        + _cap(pts[0], start_dir, hw0 + halo_extra)
    )
    return halo_poly, ink_poly


def build_hand_arrowhead(
    pts: list[Point],
    width: float = 4.2,
    *,
    seed: int = 0,
    progress: float = 1.0,
) -> list[tuple[list[Point], list[Point]]]:
    """
    Two slightly curved, slightly asymmetric marker-pen wing flicks from the tip of `pts`.
    Returns a list of `(halo_poly, ink_poly)` pairs (one per wing).
    """
    if len(pts) < 2 or progress <= 0.02:
        return []
    cum = _polyline_lengths(pts)
    total = cum[-1]
    if total < 8.0:
        return []

    tip = pts[-1]
    # Look ~12px back along the shaft for stable tip tangent direction
    back = pts[0]
    for i in range(len(pts) - 2, -1, -1):
        if total - cum[i] >= 12.0:
            back = pts[i]
            break
    angle = math.atan2(tip[1] - back[1], tip[0] - back[0])
    head_len = min(max(19.5, width * 5.0), total * 0.42) * _ease_out(progress)

    wings: list[tuple[list[Point], list[Point]]] = []
    # Two wings with tiny hand asymmetry in angle & length
    specs = [
        (math.pi - (0.50 + 0.06 * _det_rand(seed, 20)), 1.02 + 0.08 * _det_rand(seed, 21), 0.14),
        (math.pi + (0.51 + 0.06 * _det_rand(seed, 22)), 0.96 + 0.08 * _det_rand(seed, 23), -0.14),
    ]
    for wing_ang, len_scale, bend_s in specs:
        wlen = head_len * len_scale
        a = angle + wing_ang
        end_pt = (tip[0] + math.cos(a) * wlen, tip[1] + math.sin(a) * wlen)
        # Slightly curved flick drawn from tip outward (taper_out=True gives crisp marker flick)
        curve = sample_bow_curve(tip, end_pt, bend=bend_s, seed=seed + int(wing_ang * 100), step_px=3.0)
        halo_p, ink_p = build_ink_ribbon(curve, width=width * 0.92, taper_in=False, taper_out=True, halo_extra=1.8)
        if halo_p and ink_p:
            wings.append((halo_p, ink_p))
    return wings


def _rect_overlap_area(a: RectTuple, b: RectTuple) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _clamp_rect(x: float, y: float, w: float, h: float, screen_w: float, screen_h: float, top_safe: float = 68.0) -> RectTuple:
    margin = 10.0
    bottom_safe = 46.0  # keep clear of Windows taskbar
    cx = max(margin, min(x, screen_w - w - margin))
    cy = max(top_safe, min(y, screen_h - h - bottom_safe))
    return (cx, cy, w, h)


def pick_fallback_label_rect(
    target: Point,
    label_w: float,
    label_h: float,
    screen_w: float,
    screen_h: float,
    occupied: list[RectTuple],
    *,
    top_safe: float = 68.0,
) -> RectTuple:
    """
    Lightweight fallback ONLY when Agent omits `from` on an arrow (`{"type":"arrow","to":[x,y],"label":"..."}`).
    Picks an open spot ~95..130px from `target` without colliding with `target`, existing labels, or taskbar.
    """
    tx, ty = target
    gap_x = 96.0
    gap_y = 86.0
    # 8 natural reading directions around target (upper-right, upper-left, above, below-right, ...)
    candidates = [
        (tx + gap_x, ty - gap_y - label_h * 0.5),
        (tx - gap_x - label_w, ty - gap_y - label_h * 0.5),
        (tx - label_w * 0.5, ty - gap_y - label_h),
        (tx + gap_x, ty + gap_y - label_h * 0.5),
        (tx - gap_x - label_w, ty + gap_y - label_h * 0.5),
        (tx - label_w * 0.5, ty + gap_y),
        (tx + gap_x + 40.0, ty - label_h * 0.5),
        (tx - gap_x - 40.0 - label_w, ty - label_h * 0.5),
    ]
    target_guard = (tx - 32.0, ty - 24.0, 64.0, 48.0)

    best_rect = _clamp_rect(candidates[0][0], candidates[0][1], label_w, label_h, screen_w, screen_h, top_safe)
    best_cost = float("inf")
    for rank, (cx, cy) in enumerate(candidates):
        rc = _clamp_rect(cx, cy, label_w, label_h, screen_w, screen_h, top_safe)
        ov = _rect_overlap_area(rc, target_guard) * 120.0
        for occ in occupied:
            ov += _rect_overlap_area(rc, occ) * 80.0
        rc_cx = rc[0] + rc[2] * 0.5
        rc_cy = rc[1] + rc[3] * 0.5
        dist = math.hypot(rc_cx - tx, rc_cy - ty)
        # Prefer comfortable 110..220px separation
        dist_pen = max(0.0, 90.0 - dist) * 8.0 + max(0.0, dist - 240.0) * 0.6
        cost = ov + dist_pen + rank * 6.0
        if cost < best_cost:
            best_cost = cost
            best_rect = rc
    return best_rect


def nearest_rect_anchor(rect: RectTuple, target: Point, pad: float = 4.0) -> Point:
    """Return the point on the perimeter of `rect` closest to `target` (for clean arrow departure)."""
    rx, ry, rw, rh = rect
    cx, cy = rx + rw * 0.5, ry + rh * 0.5
    dx, dy = target[0] - cx, target[1] - cy
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return (cx, cy)
    sx = (rw * 0.5 + pad) / abs(dx) if abs(dx) > 1e-3 else float("inf")
    sy = (rh * 0.5 + pad) / abs(dy) if abs(dy) > 1e-3 else float("inf")
    scale = min(sx, sy)
    return (cx + dx * scale, cy + dy * scale)


@dataclass
class RenderedStroke:
    halo: list[Point]
    ink: list[Point]
    color: str
    wings: list[tuple[list[Point], list[Point]]]


@dataclass
class RenderedLabel:
    rect: RectTuple
    text: str
    color: str


def build_annotation_geometry(
    item: dict[str, Any],
    screen_w: float,
    screen_h: float,
    *,
    progress: float = 1.0,
    occupied: list[RectTuple] | None = None,
    measure_text_fn: Any = None,
    top_safe: float = 68.0,
    default_color: str = "#FF453A",
) -> tuple[list[RenderedStroke], list[RenderedLabel]]:
    """
    Build all hand-drawn polygons and text labels for one annotation dict.
    Respects Agent-provided coordinates directly; only uses `pick_fallback_label_rect`
    when Agent omits `from` on an `arrow`.
    """
    occ = occupied if occupied is not None else []
    t = str(item.get("type") or "").strip().lower()
    col = str(item.get("color") or default_color)
    lbl = str(item.get("label") or item.get("text") or "").strip()
    width = max(2.2, min(10.0, float(item.get("width") or 4.2)))

    def to_pt(pair: Any) -> Point:
        return (float(pair[0]) * screen_w / 1000.0, float(pair[1]) * screen_h / 1000.0)

    def measure_label(text: str) -> tuple[float, float]:
        if measure_text_fn is not None:
            tw, th = measure_text_fn(text)
            return (min(460.0, tw + 28.0), max(28.0, th + 12.0))
        # Pure-Python estimate for headless / tests
        est_w = sum(19.0 if ord(ch) > 127 else 10.0 for ch in text)
        return (min(460.0, max(58.0, est_w + 26.0)), 32.0)

    seed = _seed_hash(f"{t}|{lbl}|{item.get('to')}|{item.get('from')}|{item.get('points')}|{item.get('center')}")
    strokes: list[RenderedStroke] = []
    labels: list[RenderedLabel] = []

    if t == "arrow" and len(item.get("to") or []) == 2:
        to_px = to_pt(item["to"])
        has_from = len(item.get("from") or []) == 2
        tip_gap = float(item.get("tip_gap", 9.0))
        bend_arg = item.get("bend")
        bend_val = float(bend_arg) if bend_arg is not None else None

        if has_from:
            from_px = to_pt(item["from"])
            if lbl:
                lw, lh = measure_label(lbl)
                if len(item.get("label_pos") or []) == 2:
                    lpx = to_pt(item["label_pos"])
                    lrect = _clamp_rect(lpx[0] - lw * 0.5, lpx[1] - lh * 0.5, lw, lh, screen_w, screen_h, top_safe)
                else:
                    # Anchor label neatly near Agent's `from` tail, offset slightly away from `to`
                    dx, dy = from_px[0] - to_px[0], from_px[1] - to_px[1]
                    ln = math.hypot(dx, dy) or 1.0
                    lx = from_px[0] + (dx / ln) * (lw * 0.42 + 6.0) - lw * 0.5
                    ly = from_px[1] + (dy / ln) * (lh * 0.55 + 6.0) - lh * 0.5
                    lrect = _clamp_rect(lx, ly, lw, lh, screen_w, screen_h, top_safe)
                labels.append(RenderedLabel(lrect, lbl, col))
                occ.append(lrect)
                # Start arrow cleanly right outside the label edge if `from` sits inside the label
                if (
                    lrect[0] - 4 <= from_px[0] <= lrect[0] + lrect[2] + 4
                    and lrect[1] - 4 <= from_px[1] <= lrect[1] + lrect[3] + 4
                ):
                    from_px = nearest_rect_anchor(lrect, to_px, pad=4.0)
        else:
            # Agent omitted `from` (just pointed at `to` with optional `label`)
            if lbl:
                lw, lh = measure_label(lbl)
                lrect = pick_fallback_label_rect(to_px, lw, lh, screen_w, screen_h, occ, top_safe=top_safe)
                labels.append(RenderedLabel(lrect, lbl, col))
                occ.append(lrect)
                from_px = nearest_rect_anchor(lrect, to_px, pad=5.0)
            else:
                # Short stylish diagonal pointer when neither `from` nor `label` is specified
                off_x = 95.0 if to_px[0] < screen_w * 0.72 else -95.0
                off_y = -75.0 if to_px[1] > 180.0 else 75.0
                from_px = (to_px[0] + off_x, to_px[1] + off_y)

        curve = sample_bow_curve(from_px, to_px, bend=bend_val, seed=seed)
        if tip_gap > 0:
            curve = _trim_tail_px(curve, tip_gap)
        shaft_prog = min(1.0, progress / 0.78) if progress < 1.0 else 1.0
        head_prog = max(0.0, (progress - 0.72) / 0.28) if progress < 1.0 else 1.0
        drawn = slice_by_progress(curve, shaft_prog)
        if len(drawn) >= 2:
            halo_p, ink_p = build_ink_ribbon(drawn, width=width, taper_in=True, taper_out=False)
            wings = build_hand_arrowhead(curve, width=width, seed=seed, progress=head_prog) if head_prog > 0.02 else []
            strokes.append(RenderedStroke(halo_p, ink_p, col, wings))

    elif t == "polyline" and len(item.get("points") or []) >= 2:
        raw_pts = [to_pt(pt) for pt in item["points"] if isinstance(pt, (list, tuple)) and len(pt) >= 2]
        if len(raw_pts) >= 2:
            arrow_end = bool(item.get("arrow_end", True))
            tip_gap = float(item.get("tip_gap", 4.0 if arrow_end else 0.0))
            curve = sample_smooth_polyline(raw_pts, seed=seed)
            if tip_gap > 0:
                curve = _trim_tail_px(curve, tip_gap)
            shaft_prog = min(1.0, progress / 0.80) if (arrow_end and progress < 1.0) else progress
            head_prog = max(0.0, (progress - 0.74) / 0.26) if (arrow_end and progress < 1.0) else (1.0 if arrow_end else 0.0)
            drawn = slice_by_progress(curve, shaft_prog)
            if len(drawn) >= 2:
                halo_p, ink_p = build_ink_ribbon(drawn, width=width, taper_in=True, taper_out=not arrow_end)
                wings = build_hand_arrowhead(curve, width=width, seed=seed, progress=head_prog) if (arrow_end and head_prog > 0.02) else []
                strokes.append(RenderedStroke(halo_p, ink_p, col, wings))
            if lbl:
                lw, lh = measure_label(lbl)
                if len(item.get("label_pos") or []) == 2:
                    lpx = to_pt(item["label_pos"])
                    lrect = _clamp_rect(lpx[0] - lw * 0.5, lpx[1] - lh * 0.5, lw, lh, screen_w, screen_h, top_safe)
                else:
                    # Place cleanly near the start of the Agent's route
                    p0, p1 = raw_pts[0], raw_pts[1]
                    dx, dy = p0[0] - p1[0], p0[1] - p1[1]
                    ln = math.hypot(dx, dy) or 1.0
                    lx = p0[0] + (dx / ln) * (lw * 0.35 + 8.0) - lw * 0.5
                    ly = p0[1] + (dy / ln) * (lh * 0.55 + 8.0) - lh * 0.5
                    lrect = _clamp_rect(lx, ly, lw, lh, screen_w, screen_h, top_safe)
                labels.append(RenderedLabel(lrect, lbl, col))
                occ.append(lrect)

    elif t == "circle" and len(item.get("center") or []) == 2:
        c = to_pt(item["center"])
        r = max(16.0, float(item.get("radius") or 26) * screen_w / 1000.0)
        loop_pts = sample_hand_loop(c[0], c[1], r, seed=seed)
        drawn = slice_by_progress(loop_pts, progress)
        if len(drawn) >= 2:
            halo_p, ink_p = build_ink_ribbon(drawn, width=width, taper_in=True, taper_out=True)
            strokes.append(RenderedStroke(halo_p, ink_p, col, []))
        if lbl:
            lw, lh = measure_label(lbl)
            ly = (c[1] - r - lh - 10.0) if (c[1] - r - lh - 10.0) > top_safe else (c[1] + r + 10.0)
            lrect = _clamp_rect(c[0] - lw * 0.5, ly, lw, lh, screen_w, screen_h, top_safe)
            labels.append(RenderedLabel(lrect, lbl, col))
            occ.append(lrect)

    elif t in ("text", "callout") and len(item.get("pos") or []) == 2 and lbl:
        pos = to_pt(item["pos"])
        lw, lh = measure_label(lbl)
        lrect = _clamp_rect(pos[0], pos[1], lw, lh, screen_w, screen_h, top_safe)
        labels.append(RenderedLabel(lrect, lbl, col))
        occ.append(lrect)

    return strokes, labels
