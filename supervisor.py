#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Skyboard Supervisor (Yuzu-style thin outer process).

Responsibilities (deliberately minimal — rarely modified):
1. `--check`: compile all Python files + validate config + verify plugin manifests (zero side effects).
2. Normal run: spawn `python -m skyboard.main`, watch exit code:
   - Exit code `233`: planned self-reboot (after self-config / self-update / plugin install) -> restart cleanly.
   - Rapid crash guard: if child crashes with non-zero (non-233) within `CRASH_WINDOW_SEC` twice in a row,
     automatically restore `state/last_good_config.toml` (if present) and write a recovery toast banner
     before retrying once so Skyboard never bricks itself.
"""

from __future__ import annotations

import argparse
import json
import py_compile
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "state"
CONFIG_PATH = ROOT / "skyboard.toml"
LAST_GOOD_CONFIG = STATE_DIR / "last_good_config.toml"
RECOVERY_NOTICE = STATE_DIR / "recovery_notice.json"

REBOOT_EXIT_CODE = 233
CRASH_WINDOW_SEC = 8.0


def run_check(config_path: Path | None = None) -> int:
    """Compile all Python sources and validate config & plugin manifests without starting GUI."""
    errors: list[str] = []
    scan_dirs = [ROOT / "skyboard", ROOT / "plugins"]
    user_plugs = ROOT / "user_plugins"
    if user_plugs.is_dir():
        scan_dirs.append(user_plugs)

    py_files = [ROOT / "supervisor.py"]
    for d in scan_dirs:
        if d.is_dir():
            py_files.extend(sorted(d.rglob("*.py")))

    for pf in py_files:
        try:
            py_compile.compile(str(pf), doraise=True)
        except Exception as e:
            errors.append(f"compile {pf.relative_to(ROOT)}: {e}")

    # Validate config & plugin manifests if package is importable
    sys.path.insert(0, str(ROOT))
    try:
        from skyboard.config import load_config, validate_config
        from skyboard.plugins import discover_manifests

        cfg_p = config_path or (CONFIG_PATH if CONFIG_PATH.exists() else ROOT / "skyboard.example.toml")
        cfg = load_config(cfg_p)
        cfg_errs = validate_config(cfg)
        errors.extend(f"config: {e}" for e in cfg_errs)

        manifests = discover_manifests(ROOT, cfg)
        print(f"[check] compiled={len(py_files)} py files | config={cfg_p.name} | plugins={len(manifests)}", flush=True)
    except Exception as e:
        errors.append(f"import/validate: {e}")

    if errors:
        for err in errors:
            print(f"[check] ERROR: {err}", file=sys.stderr, flush=True)
        return 1
    print("[check] OK", flush=True)
    return 0


def _write_recovery_notice(message: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    RECOVERY_NOTICE.write_text(
        json.dumps({"ts": time.time(), "message": message}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def serve(extra_args: list[str], auto_reboot: bool) -> int:
    rapid_crashes = 0
    while True:
        t_start = time.monotonic()
        cmd = [sys.executable, "-u", "-m", "skyboard.main", *extra_args]
        proc = subprocess.Popen(cmd, cwd=str(ROOT))
        forwarded = False

        def _forward(sig, _frame):
            nonlocal forwarded
            if forwarded or proc.poll() is not None:
                return
            forwarded = True
            try:
                proc.send_signal(sig)
            except Exception:
                pass

        old_sigint = signal.signal(signal.SIGINT, _forward)
        try:
            rc = proc.wait()
        finally:
            signal.signal(signal.SIGINT, old_sigint)

        alive_sec = time.monotonic() - t_start
        print(f"[supervisor] worker exited rc={rc} after {alive_sec:.1f}s", flush=True)

        if rc == REBOOT_EXIT_CODE:
            rapid_crashes = 0
            print("[supervisor] planned 233 self-reboot -> restarting worker...", flush=True)
            time.sleep(0.35)
            continue

        if rc == 0:
            return 0

        # Non-zero crash handling with last_good config rollback
        if alive_sec < CRASH_WINDOW_SEC:
            rapid_crashes += 1
        else:
            rapid_crashes = 1

        if rapid_crashes == 2 and LAST_GOOD_CONFIG.exists() and CONFIG_PATH.exists():
            print("[supervisor] rapid crash detected -> rolling back skyboard.toml to last_good_config.toml!", flush=True)
            shutil.copy2(LAST_GOOD_CONFIG, CONFIG_PATH)
            _write_recovery_notice("检测到连续启动崩溃，已自动回滚至 last_good_config.toml")
            time.sleep(0.8)
            continue

        if auto_reboot and rapid_crashes < 3:
            time.sleep(1.0)
            continue

        return rc


def main() -> int:
    parser = argparse.ArgumentParser(description="Skyboard self-healing supervisor")
    parser.add_argument("--check", action="store_true", help="compile & validate config/plugins without launching")
    parser.add_argument("--config", type=str, default="", help="optional config path")
    parser.add_argument("-a", "--auto-reboot", action="store_true", help="restart on unexpected crash (with rollback guard)")
    args, unknown = parser.parse_known_args()

    cfg_override = Path(args.config) if args.config else None
    if args.check:
        return run_check(cfg_override)

    extra = list(unknown)
    if args.config:
        extra.extend(["--config", args.config])
    return serve(extra, auto_reboot=args.auto_reboot)


if __name__ == "__main__":
    raise SystemExit(main())
