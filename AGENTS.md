# Skyboard Repository Guide (for Humans & Self-Editing Agents)

Skyboard is designed so the copilot itself can safely inspect, configure, extend, and reboot itself.

## Architecture Map

- `supervisor.py` — **Frozen thin shell.** Never casually refactor. Manages child exit code `233` (planned self-reboot), `--check` preflight, and rapid-crash rollback to `state/last_good_config.toml`.
- `skyboard/config.py` — TOML config loader, schema sanity checks, atomic writes, and automatic `state/last_good_config.toml` snapshots.
- `skyboard/providers.py` — Multimodal LLM adapters (`openai_compat` for DeepSeek/OpenAI/Ollama, `gemini` with optional HTTP proxy).
- `skyboard/agent.py` — KV-cache-friendly multi-turn agent loop. **Invariant:** keep system + tool prefix immutable across turns; strip only previous turn images; NEVER force per-step summary rewrites (summarize only on explicit compaction, `/handoff`, or `233` reboot).
- `skyboard/plugins.py` — Thin plugin registry scanning `plugins/` and `user_plugins/` via `plugin.json`.
- `skyboard/drivers/win_overlay.py` — Win10/11 `LWA_COLORKEY` + `WDA_EXCLUDEFROMCAPTURE` (`0x11`) bidirectional canvas. **Win10 19045 invariant:** never enable `Qt.WA_TranslucentBackground` on cloaked windows (causes `SetWindowDisplayAffinity` `ERROR_NOT_ENOUGH_MEMORY = 8`); always set 64-bit ctypes `argtypes`/`restype`.
- `skyboard/drivers/cua_bridge.py` — Persistent Named Pipe bridge to official signed `dsh-cua-windows.exe` (falls back cleanly to Win32 input if helper is absent).
- `skyboard/drivers/av_ring.py` — 30s BitBlt video ring + 16×9 temporal variance mask (prevents false triggers while watching videos) + pure ctypes WASAPI Loopback.
- `plugins/` — Built-in plugins (`memory_intent`, `desktop_tools`, `self_ops`).

## Self-Modification Rules

1. Always run `python supervisor.py --check` before requesting exit code `233`.
2. Never write API keys, personal domains, or private IPs into tracked files; put them in gitignored `skyboard.toml` or environment variables (`api_key_env`).
3. Keep `skyboard/drivers/win_overlay.py` transient toasts auto-fading (`<= 2.0s`) so Double-Esc always leaves a spotless screen.
