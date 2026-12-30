# 2026-12-30: Hand-Drawn Ink Substrate & Agent-Native Scripting (`sky_script`)

## Decisions Locked With User

1. **Annotations stay visible by default (`overlay.annotation_auto_fade_sec = 0`)**:
   - Do NOT auto-expire drawn annotations by default. Users need time to read or act on desktop/game guidance; annotations persist until replaced by the next turn or cleared via Double-RShift (only system `transient` toasts like "已清屏 ✓" auto-fade in ~1.8s).
   - Auto-fade remains opt-in via `overlay.annotation_auto_fade_sec > 0`.

2. **Text + Hand-Drawn Arrow / Freehand Polyline over View-Blocking Boxes**:
   - Prefer `arrow` (text tag + curved hand-drawn ink arrow with tip gap) and `polyline` (multi-point freehand curve + hand-drawn arrowhead) over `box`, which blocks UI visibility.
   - `skyboard/drivers/ink_engine.py` handles organic marker-pen rendering (two-thirds power-law width ribbon, wrist bow, deterministic micro-wobble, two-pass halo-then-ink fusion compatible with Win10 `LWA_COLORKEY` without magenta fringing) — **rendering only, never overriding Agent spatial choices**.

3. **Agent-Native Script Runtime (`sky_script`) instead of Rigid Single-Purpose Algorithms**:
   - Game UIs and custom canvases have no Windows UIA tree, and visual open-space judgment belongs to the vision Agent rather than geometric box-avoidance heuristics.
   - `skyboard/script_runtime.py` exposes thin handles (`canvas`, `screen`, `input`, `clipboard`, `uia`, `mem`) so the Agent can draw custom routes/layers, run NumPy/OpenCV color/template/OCR lookups, and execute multi-step input flows in milliseconds in one turn.
   - `general.auto_inject_uia` defaults to `false` to avoid burning 250ms and ~1k tokens dumping irrelevant UIA trees in games or plain chat; desktop apps query `cua_uia` or `uia.find(...)` on demand.

4. **Thin Physical Guardrails (Respecting Default `authority = "full"`)**:
   - Pre-click foreground-window change check (`send_system_click(check_fg=True)`) + tool-batch circuit breaker prevent accidental clicks into sudden popups without adding opinionated app blacklists.
   - Consecutive black-frame detection in `av_ring.py` (`BLACK_FRAME`) flags exclusive-fullscreen games, UAC, or disconnected RDP cleanly (borderless windowed mode is required for Win32 overlay compositing).
