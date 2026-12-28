# Skyboard

**Skyboard** is a lightweight, keyboard-first, self-evolving desktop visual copilot for Windows (inspired by OpenAI Skydive, Yuzu's self-reboot continuation, and DeepSeek Harness).

Instead of being another heavy Electron voice clone, Skyboard focuses on four things existing desktop agents miss:

1. **Bidirectional Screen Canvas (双向画笔) — No Mic Needed**
   - **Double-tap Right `Ctrl`** enters Summon/Sketch mode: type a request, **sketch glowing cyan circles/arrows directly on your screen** to show the AI what you mean (right-click undoes a stroke; toggle passthrough or hold `Alt` to interact with apps underneath), then press **`Enter` or double-tap Right `Ctrl` again** to submit — even with zero text typed.
   - The AI receives a capture-cloaked clean screen composited with your strokes and their exact normalized `[0..1000]` bounding boxes, and replies with red/green click-through guidance circles or direct tool actions.
   - **`Esc`** cancels sketch mode; **double-tap `Esc`** clears everything immediately; transient status toasts **auto-fade to 100% transparent** after ~1.8s with zero visual residue.

2. **Multi-API Vision + KV-Cache-Friendly Agent Loop**
   - Direct `openai_compat` (DeepSeek native vision, OpenAI, OpenRouter, Ollama/vLLM) and `gemini` providers — configurable per profile in `skyboard.toml` with optional per-provider proxy.
   - Keeps system prompt + tool definitions prefix-locked and appends plain-text turns while **stripping only older screenshots** (no forced per-step summarization that breaks prefix KV cache).

3. **Self-Evolving Supervisor (`exit code 233` + Auto-Rollback + Continuation)**
   - Run through `supervisor.py`: the copilot can inspect/patch its own config, install plugins, or pull updates (`git pull`), validate syntax/config before restarting, write a cross-process resume envelope (`state/reboot_resume.json`), and exit with code **`233`**.
   - The new process boots cleanly and resumes the interrupted task automatically. If a bad config/update crashes repeatedly within 8 seconds, `supervisor.py` automatically rolls back to `state/last_good_config.toml` and alerts you on the top HUD banner.

4. **Pluggable Memory (Local / Remote DSH Intent Tree) & Plugin Slots**
   - Built-in plugins live in `plugins/` (`memory_intent`, `desktop_tools`, `self_ops`); drop third-party plugins into `user_plugins/<id>/` with a `plugin.json` manifest (or let Skyboard fetch & verify from GitHub).
   - Connect an optional local or remote **DeepSeek Harness (DSH)** bridge to share long-horizon tasks and session handoffs across machines.

## Quick Start (Windows 10/11)

```powershell
# 1. Install dependencies (Python 3.11+)
pip install PyQt6 opencv-python-headless numpy pywin32 tomli-w

# 2. Copy config template and set your API key env var (e.g. DEEPSEEK_API_KEY)
copy skyboard.example.toml skyboard.toml

# 3. Verify syntax & config offline
python supervisor.py --check

# 4. Launch Skyboard under the self-healing supervisor
python supervisor.py
```

## Hotkeys & Slash Commands

- **Double-tap Right `Ctrl`** (fallback `Ctrl+Alt+Space`): Enter Summon/Sketch mode; press **`Enter`** or **Double-tap Right `Ctrl`** again to submit.
- **Left-drag in Sketch mode**: Draw cyan highlight strokes for the AI; **Right-click**: Undo last stroke; **Hold `Alt`** or click **`透传`**: Interact with desktop windows before submitting.
- **`Esc`**: Cancel Summon/Sketch mode; **Double-tap `Esc`**: Panic stop, clear overlay, and release held inputs (toast auto-fades cleanly).
- Slash commands in the palette: `/provider <name>`, `/new`, `/shot`, `/handoff [note]`, `/reboot`, `/auto on|off`, `/plugins`, `/quit`.
