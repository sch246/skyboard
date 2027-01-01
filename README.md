# Skyboard

Skyboard is a lightweight, keyboard-first desktop visual copilot for Windows 10/11 written in Python.

It tries to solve a narrow desktop-agent problem without pulling in Electron or requiring a microphone: letting you point directly on screen with a pen, keep the agent's context prefix warm across turns, run fast multi-step visual scripts on UIs that have no accessibility tree, and hand off longer work to a separate session only when needed.

## Design & Core Tradeoffs

A desktop overlay agent runs into a few conflicting constraints:

- **Invisible to itself, visible to you.** The overlay must stay sharp and click-through over live apps while remaining hidden from the agent's own screenshots. Skyboard uses Win32 `LWA_COLORKEY` + `WDA_EXCLUDEFROMCAPTURE` (`0x11`) rather than `Qt.WA_TranslucentBackground` (on Windows 10 19045, combining translucent backgrounds with `SetWindowDisplayAffinity` fails with `ERROR_NOT_ENOUGH_MEMORY`).
- **Keep annotations readable vs. leave a clean screen.** Drawn guidance persists by default (`overlay.annotation_auto_fade_sec = 0`) so it does not vanish while you are reading or clicking through a flow. Only transient system toasts (e.g. cleared/reloaded) auto-fade in ~1.8s. Double-tap Right `Shift` clears the screen immediately.
- **Fast turn latency vs. full context.** `skyboard/agent.py` keeps the system prompt and tool definitions prefix-locked and strips only older screenshots instead of summarizing every turn, keeping provider prefix KV caches intact. UIA trees are not auto-injected on every turn (`general.auto_inject_uia = false`) so games and plain chat do not burn tokens on irrelevant accessibility dumps; desktop flows query UIA on demand.
- **Simple primitives vs. rigid heuristics.** Rather than encoding app-specific box-avoidance rules, `skyboard/drivers/ink_engine.py` handles pure geometry (two-pass halo-then-ink curves and arrowheads with no colorkey fringing) while spatial judgment stays with the vision model.

## What Is Implemented

- **Capture-cloaked bidirectional canvas (`skyboard/drivers/win_overlay.py`, `ink_engine.py`, `hotkey_engine.py`)**
  - Configurable global hotkeys via Win64 `WH_KEYBOARD_LL` (swallowing matched chords so IME/IDE shortcuts do not collide): default **`Ctrl + Space`** opens Summon/Sketch mode (automatically yielding Right `Ctrl` when voice uses **`Right Ctrl + Space`**), and **`Double-tap Right Shift`** clears the screen immediately.
  - Summon bar includes an integrated **microphone button** (supports both press-and-hold and click-to-toggle; hover tooltip dynamically displays the configured voice hotkey), plus freehand cyan sketch strokes (right-click undoes; hold `Alt` for passthrough).
  - Model replies render in a wheel-scrollable top Markdown HUD banner with click-through hand-drawn ink arrows/polylines (default persistent; opt-in auto-fade via `overlay.annotation_auto_fade_sec`).
- **In-process script runtime (`skyboard/script_runtime.py`)**
  - `sky_script` injects `canvas`, `screen`, `input`, `clipboard`, `uia`, and episode-scoped `mem` so the agent can inspect pixels/templates with NumPy/OpenCV, draw custom routes or layers, and run multi-step input flows in a single turn.
- **Dual-stream perception & predictive attention blocks (`skyboard/drivers/av_ring.py`, `attention_blocks.py`, `win_ocr.py`)**
  - 30s BitBlt video ring with a 16×9 temporal variance mask and adaptive 2×2–5×5 storyboard sheets (preserving deltas since the last trigger, up to 75 frames / 2×5×5 sheets), plus consecutive black-frame detection for exclusive-fullscreen apps.
  - Transparent composable attention blocks (`AttentionBoost`, `TotalChange`, `ChangeRate`, `TextAppear` / `TextGone`, `Heartbeat`, `SuppressRegion`, `SuppressWhileText`) configurable at runtime via `watch_blocks`.
  - Pure ctypes WASAPI loopback with a 30s wall-clock-aligned PCM ring (`get_recent_loopback_wav`) for retroactive system-audio capture.
  - Lazy-started warm PowerShell worker wrapping WinRT `Windows.Media.Ocr.OcrEngine` for offline `zh-Hans-CN` + `en-US` OCR and fuzzy text-wait matching.
- **Fast-brain-free Direct Control (`skyboard/direct_control.py`, `direct_client.py`, `peer_link.py`)**
  - Set `general.default_provider = "none"` to run Skyboard with zero internal LLM calls as a pure desktop perception & media execution plane over bearer-authenticated Peer-Link (`/api/tools`, `/api/tool`, `/api/events`, `/api/camera`, `/api/speak`, `/api/listen`) via the zero-dep Python `SkyboardClient`.
- **On-demand webcam, audio I/O & composable audio attention (`skyboard/drivers/media.py`, `voice_engine.py`)**
  - On-demand OpenCV camera snapshots (`CameraDriver`), zero-dep Windows `winmm.dll` multi-device WAV playback (`AudioOutputDriver`) and VAD microphone capture (`AudioInputDriver`).
  - Composable audio attention blocks (`voice.attention_blocks`, mirroring visual `attention_blocks.py`): `audio_wake_word` (offline CPU `sherpa-onnx` KWS for any configured Chinese phrases, default `["哈基米"]`, or disable all continuous blocks for 0% idle CPU), `audio_voiceprint_gate` (iPad-style 3-sample 3D-Speaker offline CPU voiceprint verification in `/ui` or `/voiceprint`), `audio_end_of_turn` (configurable `0.5–1.0s` silence debounce + adaptive barge-in statistics), and optional `audio_attention_boost` follow-up window.
  - Hybrid voice trigger (**`Right Ctrl + Space`** or palette mic button): hold to talk (release commits immediately) or quick-tap to toggle (EOT silence debounce commits automatically), plus scene/intent-aware native `audio/wav` pass-through (`voice.audio_passthrough`) for audio-capable models like Gemini.
  - Optional, configurable TTS/ASR backends (`[tts]` / `[asr]` in `skyboard.example.toml`): local [HachiMic](https://github.com/Hajimi0721owo/HachiMic) (Qwen3-TTS + SenseVoice), GPT-SoVITS v2, OpenAI-compatible `/v1/audio/speech` & `/v1/audio/transcriptions`, and offline Windows SAPI fallback.
- **Multi-provider direct APIs & config UI (`skyboard/providers.py`, `config_ui.py`)**
  - `openai_compat` (DeepSeek native vision, OpenAI, OpenRouter, Ollama/vLLM) and `gemini` (including `thoughtSignature` preservation and optional per-provider HTTP proxy).
  - On-demand localhost schema configuration page via `/ui` (zero resident overhead; saves atomically and hot-reloads).
- **Self-reboot supervisor (`supervisor.py`)**
  - Frozen thin wrapper handling `--check` offline preflight, planned exit code `233` self-reboots with resume state (`state/reboot_resume.json`), and rapid-crash rollback to `state/last_good_config.toml`.
- **Plugins (`plugins/`, `user_plugins/`)**
  - Built-in plugins: `memory_intent`, `desktop_tools`, `self_ops`. Third-party plugins are loaded from `user_plugins/<id>/` via `plugin.json`.
- **Optional DSH Session-Bus bridge & mailbox (`skyboard/mailbox.py`, `peer_link.py`)**
  - Connects to a local or remote DeepSeek Harness (DSH) `session-bus` endpoint (or runs completely standalone when disabled).
  - Persistent local mailbox (`state/mailbox/messages.jsonl`) with idempotent dedup across real-time Peer-Link push and background polling; ingesting mail does not interrupt active desktop work or mutate the current context prefix.
  - Supports `queue`, `steer` (inject at next step without cancelling the current step), and `inject` delivery, asynchronous bound subagent dispatch (results return to the mailbox), and multi-device routing (`skyboard-desktop`, `active:skyboard`, `group:skyboard`).
  - Peer-Link HTTP server (`/api/status`, `/api/history`, `/api/screen`, `/api/clipboard`, `/api/message`, `/api/mailbox`, `/api/mailbox/push`, `/api/command`, `/api/bind`) authenticated via bearer token (`SKYBOARD_PEER_TOKEN`).

## Quick Start (Windows 10/11)

```powershell
# 1. Install dependencies (Python 3.11+)
pip install PyQt6 opencv-python-headless numpy pywin32 tomli-w

# 2. Copy the config template (skyboard.toml is gitignored)
copy skyboard.example.toml skyboard.toml

# 3. Set your provider API key env var (e.g. DEEPSEEK_API_KEY or GEMINI_API_KEY)
#    or configure providers via /ui after launch

# 4. Run offline syntax & config check
python supervisor.py --check

# 5. Start Skyboard under the supervisor
python supervisor.py
```

## Hotkeys

- **`Ctrl + Space`** (default; yields Right `Ctrl` when voice uses `Right Ctrl + Space`, fallback `Ctrl+Alt+Space`): Enter Summon/Sketch mode; press **`Enter`** or trigger summon again to submit.
- **`Right Ctrl + Space`** (configurable via `hotkey.voice`): Hybrid voice input — **hold** to push-to-talk (release sends immediately), or **quick-tap** to toggle listening (commits automatically after configurable silence debounce). Also available via the Summon bar **microphone button** (hover shows current shortcut).
- **Left-drag in Sketch mode**: Draw cyan highlight strokes; **Right-click**: Undo last stroke; **Hold `Alt`**: Interact with windows underneath before submitting.
- **`Esc`**: Cancel Summon/Sketch mode (and cancel in-progress voice capture).
- **Double-tap Right `Shift`**: Panic stop, release held inputs, and clear overlay (leaves no residue). All hotkeys are configurable under `[hotkey]` in `skyboard.toml` or `/ui`.

## Slash Commands

Core:
- `/ui` — Open the on-demand localhost config page (including Hotkey Recorder, Audio Attention Blocks, and iPad-style Voiceprint Enrollment)
- `/wake [on|off|status]` — Toggle or inspect the `audio_wake_word` attention block (disabling shuts down background mic capture)
- `/voiceprint [enroll|test|clear|status]` — Enroll 3 voiceprint samples, test live cosine similarity, or clear voiceprint
- `/provider <name>` — Switch model provider without restarting
- `/set <key> <value>` — Hot-edit a config key
- `/auto on|off` / `/probe on|off` — Toggle auto-watch or optional L1 proactive probe
- `/status` / `/plugins` / `/shot` / `/toml` — Inspect runtime state, plugins, cloak screenshot check, or open `skyboard.toml`
- `/new` / `/reboot` / `/quit` — Reset episode, trigger `233` self-reboot, or exit

Optional DSH & mailbox bridge:
- `/bind <session_id>` — Bind or inspect the DSH session
- `/sessions [query]` — List active DSH sessions (with running state) and switch bindings
- `/peers [group]` — List registered Skyboard peer devices, online status, and bindings
- `/dsh [@device] <msg>` — Queue a message to the bound session or a peer device
- `/steer [@device] <msg>` — Send a `steer` message into a running session at its next step
- `/subagent <task>` — Spawn a bound subagent asynchronously (result returns to the mailbox)
- `/mail [all|read <id>|ack|reply <id> <msg>]` — Browse, read, acknowledge, or reply to local mailbox messages
- `/handoff [note]` — Archive a session summary to `session-bus`

## Scope & Limitations

- **Windows 10/11 only.** Overlay cloaking, color-keying, offline OCR, and audio loopback rely on Win32 / WinRT / WASAPI APIs; Linux/macOS are not supported.
- **Exclusive fullscreen is not supported.** Games or apps running in exclusive fullscreen must be switched to borderless windowed mode for the overlay to composite. The perception ring detects consecutive black frames to flag this cleanly.
- **Optional external components.** DSH (`session-bus`), `dsh-cua-windows.exe` (`general.cua_helper_path`), and local voice backends such as [HachiMic](https://github.com/Hajimi0721owo/HachiMic) or GPT-SoVITS v2 are all optional. Skyboard works standalone with only Python, the packages above, and an LLM API key (or `default_provider = "none"` in direct-control mode).
- **Trust boundary for `authority = "full"`.** The default `authority = "full"` allows autonomous local desktop, clipboard, shell, and config edits. It is meant for personal, trusted desktops only; switch to `authority = "guide"` if you want highlight-only guidance without automated clicks or shell calls.
- **Not a general sandbox or packaged installer.** There is currently no signed executable/installer or background daemon packaging; you run it directly from source via `python supervisor.py`.

## Repository Notes

- [AGENTS.md](AGENTS.md) maps the module boundaries and invariants for contributors and self-editing agents.
- [docs/decisions/2026-12-30-agent-native-ink-and-script.md](docs/decisions/2026-12-30-agent-native-ink-and-script.md) records the key UX and runtime decisions behind the ink engine, persistent annotations, and `sky_script`.

## License

[MIT](LICENSE)
