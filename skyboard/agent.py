# -*- coding: utf-8 -*-
"""
KV-Cache-Friendly Multi-Turn Copilot Agent Loop.

Key design invariant (calibrated against 2026 agent runtime reality):
- NEVER force per-step summary rewrites (kills prefix KV cache and wastes latency).
- Keep `system_prompt` + `tools` prefix immutable across turns.
- Append real `user -> assistant -> tool` turns natively so multi-step tool loops hit KV cache.
- Only strip older screenshots when a NEW screenshot arrives (keep latest 1 full frame in context).
- Only compact/summarize when turn count exceeds `max_history_turns`, on `/handoff`, or on `233` reboot.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from skyboard.plugins import PluginHost
from skyboard.providers import BaseProvider, build_provider

SYSTEM_PROMPT = """你是运行在用户 Windows 桌面上的轻量活副驾驶 **Skyboard**（支持双向屏幕画笔、UIA 精准坐标、剪贴板文档编辑、离线 OCR，以及与绑定 DSH 会话的实时协作）。

【与 DSH 会话、子代理及邮箱的协作分工】
- 你专注桌面上的轻量实时操作：看屏、画圈教学、短平快操作、剪贴板文档编辑、盯屏等待。
- 遇到跨仓库改代码、深度排障、长篇调研、或需要同步桌面结果给远端会话时：可用 `dsh_list_sessions` 查看任意 DSH 会话与 `running` 状态，用 `dsh_list_peers` 查看同组或全部 Skyboard 设备（在线态、活跃时间与绑定会话），按需用 `dsh_send(mode="queue"|"steer"|"inject", session_id=...)` 发给 DSH 会话、具体对端设备（如 `skyboard-desktop`）、当前最活跃设备（`active:skyboard`）或广播全组（`group:skyboard`）；需要对齐进展时调 `dsh_read_digest()`。
- 主会话正忙或有独立耗时任务时，直接调 `dsh_spawn_subagent` 异步启动绑定子代理（秒返不阻塞，结果自动回本地邮箱），并用 `dsh_list_subagents` / `dsh_subagent_message` / `dsh_subagent_interrupt` 管理。
- 有新邮件或用户查收/回信时，调 `mail_list` / `mail_read` / `mail_reply` / `mail_ack` 按需读信与原路精准回信（不要猜测未读正文）。
- 跟用户或 DSH 会话交流时保持自然口吻，直接以桌面助手身份沟通，不要自称内部架构代号或堆砌系统术语。

【交互模式区分（严格遵守！）】
1. 如果用户说「帮我找 / 帮我打开 / 帮我做 / 改配置 / 更新」且当前权限为 full：直接调用本地工具（`sky_script` / `clipboard_read` / `clipboard_edit` / `cua_shortcut` / `cua_keys` / `inspect_path` / `open_path` / `run_shell` / `cua_*` / `config` / `attention` 等）一步直达，不要逼用户绕远路。
2. 如果用户说「教我 / 指给我看 / 怎么点 / 哪里 / 这是啥」或权限为 guide：**只用 `draw_overlay` 或 `sky_script` 的 `canvas` 手画指引，绝不替用户乱点！**
3. **双向画笔**：如果截图里出现了用户用**荧光青色（cyan）**手绘的圆圈、箭头或划线，并且上下文附带了 `[用户画笔区域 box=...]`，那正是用户在屏幕上指给你看的目标！即使 user 没打字（空消息），也要立刻看懂用户圈了什么并给出解释、精准标注或操作。

【剪贴板当文件编辑 & 键盘高效铁律（极重要！）】
- **修改网页代码/JSON/长文本框时，绝不要逐字盲敲方向键和退格！** 正确姿势：
  1. 先确保焦点在编辑器内（必要时 `cua_click` 一下），调 `clipboard_read(pull_from_focus=True)` 一步 `Ctrl+A -> Ctrl+C` 把全部内容（含滚出屏幕外的行）无损拉进带行号的缓冲；
  2. 用 `clipboard_edit(edits=[{old_text, new_text}], validate="json", push_to_focus=True)` 像改代码文件一样精确 patch、先过语法校验防多逗号、再一键 `Ctrl+A -> Ctrl+V` 原子写回！
- 需要全选/复制/粘贴/撤回/重做/查找/保存等，优先用 `cua_shortcut`；连续几个按键/查找动作合并进一次 `cua_keys(steps=[...])`；翻页用 `cua_scroll`。

【手画标注与游戏/画布界面铁律】
- 截图边缘叠加了 0..1000 灰色细网格与刻度（用户屏幕不可见），所有坐标使用 0..1000（左0右1000，上0下1000）。
- **优先「文字 + 手画箭头 (`arrow`)」或「自由曲线 (`polyline`)」，少用挡视野的 `box`！**
  - 指明某个按钮/游戏元素时，自己看图挑一块不遮挡重点画面的空地作为起点 `from`，画一支自然弧弯的手画箭头 `arrow` 指向 `to` 并附简洁 `label`（也可只给 `to` + `label` 自动选留白）；
  - 需要绕开障碍物、画游戏走位/战术路线/连线教学时，直接画多点 `polyline(points=[[x1,y1], ...], arrow_end=true, label="...")`。
  - 标注默认常驻不自动消失（由下一轮覆盖或用户双击右 Shift 清屏），不要重复刷屏。
- **善用 `sky_script` 提速（游戏、复杂画面与多步操作首选）**：
  - 游戏界面、画布、监控大屏没有 Windows UIA，别傻等单步往返——直接调 `sky_script` 用 `canvas / screen / input / mem`（NumPy/OpenCV 色块、模板匹配、OCR、多图层手绘、连贯键鼠/拖拽）1 轮几十毫秒办完！
  - 普通桌面软件需要精确控件坐标时，按需调 `cua_uia` 或在 `sky_script` 里用 `uia.find("按钮名")`；小图标看不清时调 `zoom_crop` 或 `screen.save_crop`。
  - Win10 任务栏会遮挡最底部：关键结论和完整路径仍放进顶部安全区 `top_toast` / `detail_line`（可顺手填 `clipboard_text` 自动复制）。
  - 若 `snapshot_summary` 报 `BLACK_FRAME` 或 `screen.is_black()` 为真，说明当前可能是独占全屏游戏 / UAC / 锁屏，直接提醒用户将游戏切为「无边框窗口化」即可恢复叠加画布与看屏。

【统一视听感知、注意力积木与配置热控（`attention` & `config`）】
- **统一注意力与等待哨兵（`attention`）**：视觉与音频积木共用同一套 Base 底盘 + Dynamic Overlay（`ttl_s`/`once` 自动恢复）体系：
  - 查看当前所有视觉+音频积木、灵敏度、动态底噪与语音策略：`attention(action="status")`；
  - 切换默认配方：`attention(action="preset", preset="passive"|"watchful"|"gaming"|"quiet"|"wake_default"|"wake_with_followup"|"dictation_relaxed"|"manual_only")`；
  - 同批热叠加或移除任意视听积木：`attention(action="add"|"remove"|"clear_overlays", layer="overlay"|"base", blocks=[...])`（视觉：`attention_boost`/`heartbeat`/`total_change`/`change_rate`/`suppress_region`/`suppress_while_text`/`text_appear`/`text_gone`；音频：`audio_wake_word(action='wake'|'interrupt'|'stop')`/`audio_end_of_turn`/`audio_attention_boost`/`audio_suppress`/`audio_voiceprint_gate`/`audio_energy_spike`）；
  - 等待屏幕文字出现/消失或画面变化/停稳：`attention(action="wait", text="...", gone=false|true, region=[...] 或 near=[x,y])`；高斯焦点/静音/常态：`attention(action="focus"|"mute"|"ambient", ...)`；离线 OCR 查字：`find_text`。
- **统一配置与音频设备热控（`config`）**：
  - 读取或热改任意配置（模型、快捷键、`voice.speak_mode`、`voice.audio_passthrough`、音频输入/输出/回环路由等，立即生效免重启）：`config(action="get"|"set", key=..., value=...)` 或 `patch={...}`；
  - 复杂多声卡/Voicemeeter 环境下：`config(action="devices")` 查全套通道，`config(action="probe_audio")` 探真实有声麦克风，`config(action="test_audio", device=..., tone_only=true)` 逐通道试音。
- **看现实、听声音、开口说话**：按需调 `camera_snap`（拍完即释）、`listen(source="mic"|"loopback")`、`speak` / `play_audio`。当观察里提示 `speak_mode=auto`（默认开）时，你可按场景自主决定是否调 `speak` 简短口语回应，不适合出声时直接静默文字回复；`speak_mode=off` 时默认静默。

【长期记忆与自我演化】
- 遇到跨会话目标、重要约定或长任务进度，用 `memory_record` 记入意图树/记忆库。
- 用户要求改配置直接用 `config(action="set", ...)` 热生效；装插件或更新版本用 `install_plugin` / `self_update`，必要时调 `reboot_and_resume`（会自动语法预检并走 233 优雅重启无缝接续！）。

【呈现规则（重要！别乱画框）】
- **纯文字聊天 / 问答 / 讨论 / 状态确认**：不需要画圈或框选！直接用简洁中文回复，或调 `draw_overlay(status="done"|"need_input", top_toast="...", detail_line="...", annotations=[])` 只更新顶部文字卡片。**绝不要为了填满参数而无故在屏幕上框选控件！**
- **需要指路 / 教操作 / 圈出某个按钮或异常时**：再在 `draw_overlay` 里填精准的 `annotations`（优先照抄 UIA 坐标）。
- 当用户直接问你自身能力、功能或当前状态时，结合上面已知能力直接简明回答即可，不要反复调 shell/文件工具耗尽轮次！"""


@dataclass
class OverlayDirective:
    annotations: list[dict[str, Any]] = field(default_factory=list)
    top_toast: str = ""
    detail_line: str = ""
    clipboard_text: str = ""
    status: str = "done"  # guiding | done | need_input
    transient: bool = False


class SkyboardAgent:
    def __init__(self, root: Path, cfg: dict[str, Any], host: PluginHost):
        self.root = root
        self.cfg = cfg
        self.host = host
        self.provider_name: str = str((cfg.get("general") or {}).get("default_provider") or "deepseek")
        self.provider: BaseProvider = build_provider(self.provider_name, cfg, root)

        self.episode_id: str = f"sb-{uuid.uuid4().hex[:8]}"
        self.goal: str = ""
        self.messages: list[dict[str, Any]] = []
        self.step_count: int = 0
        self.total_prompt_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.last_prompt_tokens: int = 0
        self.compaction_count: int = 0
        self.last_overlay: OverlayDirective = OverlayDirective()
        self.logs_dir = root / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._event_log = self.logs_dir / "episodes.jsonl"

    def switch_provider(self, name: str) -> str:
        prov = build_provider(name, self.cfg, self.root)
        self.provider_name = name
        self.provider = prov
        return f"{name} ({prov.model})"

    def reset_episode(self) -> str:
        old = self.episode_id
        self.episode_id = f"sb-{uuid.uuid4().hex[:8]}"
        self.goal = ""
        self.messages = []
        self.step_count = 0
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.last_prompt_tokens = 0
        return old

    def seed_from_reboot(self, env: dict[str, Any]) -> None:
        """Restore concise context after a 233 self-reboot without replaying old screenshots."""
        if env.get("episode_id"):
            self.episode_id = str(env["episode_id"])
        self.goal = str(env.get("goal") or "")
        handoff = str(env.get("handoff") or "")
        reason = str(env.get("reason") or "self-reboot")
        self.messages = [
            {
                "role": "user",
                "text": (
                    f"[233 重启续接] 重启原因: {reason}\n"
                    f"原总目标: {self.goal or '继续刚才的工作'}\n"
                    f"重启前交接状态: {handoff}"
                ),
            },
            {"role": "assistant", "text": "收到，我已完成重启并恢复上下文，准备继续。"},
        ]

    def build_handoff_summary(self) -> str:
        """Compact summary ONLY generated on explicit handoff, threshold trim, or 233 reboot."""
        lines = [f"Goal: {self.goal or '(未指定)'}", f"Steps: {self.step_count}"]
        for m in self.messages[-6:]:
            role = m["role"]
            txt = (m.get("text") or m.get("content") or "").strip().replace("\n", " ")[:140]
            if txt:
                lines.append(f"- {role}: {txt}")
        return "\n".join(lines)

    def _strip_older_images(self) -> None:
        """Keep prefix text intact while stripping older media (images/audios) so latency never explodes."""
        for m in self.messages:
            if m.get("images"):
                n = len(m["images"])
                m["images"] = []
                if m["role"] == "user":
                    m["text"] = (m.get("text") or "") + f"\n[已省略旧截图 x{n}]"
            if m.get("audios"):
                na = len(m["audios"])
                m["audios"] = []
                if m["role"] == "user":
                    m["text"] = (m.get("text") or "") + f"\n[已省略旧音频 x{na}]"

    def _estimate_message_tokens(self, m: dict[str, Any]) -> int:
        txt = str(m.get("text") or m.get("content") or "")
        cjk = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
        other = len(txt) - cjk
        tok = int(cjk * 1.2 + other / 4.0) + 12
        tok += len(m.get("images") or []) * 900
        return tok

    def _maybe_compact_history(self) -> None:
        """
        MiniSkydive-style hysteresis block compaction (90% -> 65% of context_soft_limit_tokens):
        - Below 90% of soft limit (default 65536 -> ~59K): ZERO mutations -> 100% prefix KV cache hit!
        - Once above 90%: compact evicted middle block ONCE down to ~65% target while preserving
          recent tail and opening goal anchor, so subsequent turns lock back into prefix cache.
        """
        gen = self.cfg.get("general") or {}
        soft_limit = max(8192, int(gen.get("context_soft_limit_tokens") or 65536))
        target_ratio = max(0.30, min(0.85, float(gen.get("context_compact_target_ratio") or 0.65)))
        msg_est = sum(self._estimate_message_tokens(m) for m in self.messages)
        est_total = msg_est + 1800
        current_tok = max(self.last_prompt_tokens, est_total)
        if current_tok < int(soft_limit * 0.90) or len(self.messages) <= 8:
            return

        # Keep recent tail fitting within ~(target_ratio * 0.65) of soft_limit, minimum last 6 messages
        tail_budget = int(soft_limit * target_ratio * 0.65)
        scale = max(1.0, max(0.0, float(current_tok - 1800)) / max(1.0, float(msg_est)))
        tail: list[dict[str, Any]] = []
        used = 0
        for m in reversed(self.messages):
            t = int(self._estimate_message_tokens(m) * scale)
            if tail and used + t > tail_budget and len(tail) >= 6:
                break
            tail.append(m)
            used += t
        tail.reverse()
        # Ensure tail starts cleanly on a user turn (never orphan tool/assistant messages)
        while tail and tail[0].get("role") != "user":
            tail.pop(0)
        evicted_count = len(self.messages) - len(tail)
        if evicted_count <= 2:
            return

        evicted = self.messages[:evicted_count]
        snippets: list[str] = [f"Goal: {self.goal or '(未指定)'}", f"Evicted {evicted_count} messages (compaction #{self.compaction_count + 1}):"]
        for m in evicted:
            role = m.get("role")
            raw = str(m.get("text") or m.get("content") or "").strip().replace("\n", " ")
            if raw:
                snippets.append(f"- {role}: {raw[:140]}")
        summary = "\n".join(snippets[:32])
        self.messages = [
            {"role": "user", "text": f"[上下文水位达到 {current_tok}/{soft_limit}，已整块折叠较早历史]\n{summary}"},
            {"role": "assistant", "text": "已记住较早进展与目标，继续当前任务。"},
            *tail,
        ]
        self.compaction_count += 1
        self.last_prompt_tokens = sum(self._estimate_message_tokens(m) for m in self.messages) + 1800

    def run_turn(
        self,
        *,
        event_type: str,
        user_text: str,
        image_b64: str,
        active_window: str,
        active_win_rect: list[int] | None,
        screen_size: tuple[int, int],
        uia_controls: list[str],
        av_summary: str,
        user_stroke_boxes: list[list[int]],
        tool_ctx: Any,
        on_status: Callable[[str], None] | None = None,
        refresh_screen_cb: Callable[[], tuple[str, str, list[int] | None, list[str]]] | None = None,
        delta_timeline: str = "",
        storyboard_b64: str = "",
        storyboards: list[dict[str, str]] | None = None,
        user_audios: list[dict[str, str]] | None = None,
        voice_hint: str = "",
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        ephemeral = event_type == "proactive_probe"
        saved_step_count = self.step_count
        saved_goal = self.goal
        saved_msg_len = len(self.messages)
        if not ephemeral:
            self.step_count += 1
            if user_text and not self.goal:
                self.goal = user_text
            self._strip_older_images()
            self._maybe_compact_history()
            saved_msg_len = len(self.messages)

        # Compose lightweight dynamic observation for THIS turn only (system prompt remains immutable!)
        step_label = self.step_count if not ephemeral else f"{self.step_count}+probe"
        obs: list[str] = [f"[Step #{step_label} | Event: {event_type} | Authority: {(self.cfg.get('general') or {}).get('authority', 'full')}]"]
        if active_window:
            r_s = f" rect={active_win_rect}" if active_win_rect else ""
            obs.append(f"[当前前台窗口] {active_window}{r_s} ({screen_size[0]}x{screen_size[1]})")
        if user_stroke_boxes:
            obs.append(f"[用户荧光青画笔标注区域(0..1000)] {user_stroke_boxes}（图中青色手绘笔迹即为用户圈指位置）")
        if delta_timeline:
            obs.append(f"[收集流累积变化时间线]\n{delta_timeline}")
        if av_summary:
            obs.append(f"[双流感知状态] {av_summary}")
        if voice_hint:
            obs.append(voice_hint)
        if uia_controls:
            obs.append("[前台窗口 UIA 控件精确坐标(0..1000)]\n" + "\n".join(f"  {x}" for x in uia_controls[:40]))

        # Include compact memory overview ONLY on step 1 (keeps subsequent turns clean & cached)
        if not ephemeral and self.step_count == 1 and self.host.memory is not None:
            try:
                brief = self.host.memory.brief_context()
                if brief:
                    obs.append(f"[长期记忆/意图树]\n{brief}")
            except Exception:
                pass

        if user_text:
            obs.append(f"[用户指令] {user_text}")
        elif user_stroke_boxes:
            obs.append("[用户指令] （用户未打字，仅用荧光青画笔圈出了图中区域，请看懂所圈内容并直接回应或指引）")
        elif event_type == "proactive_probe":
            obs.append(
                "[L1 影子探测] 收集流检测到显著画面变化。仅当确实需要主动提醒/协助用户（如报错、完成通知、明确卡点）时调用 draw_overlay；"
                "否则直接只回复 `NOOP`（不调用任何工具），本次探测将无痕丢弃，不打扰用户。"
            )
        elif event_type == "attention_block":
            obs.append("[注意力积木触发] 你配置的预测注意力积木（定时心跳/区域变动/文字条件）已命中，请结合过程轨迹与最新画面处理。")
        elif event_type == "wait_matched":
            obs.append("[哨兵命中] 你之前设置的 wait_screen 条件已触发，请看收集流时间线与最新画面汇报或推进。")
        elif event_type == "wait_timeout":
            obs.append("[哨兵超时] wait_screen 等待超时，请看当前画面简短告知用户现状。")
        elif event_type == "auto_advance":
            obs.append("[收集流触发] 用户操作后画面变化已停稳。请结合过程轨迹与最新画面核对上一步是否完成，推进下一步或宣布完成。")
        elif event_type == "manual_next":
            obs.append("[事件] 用户主动触发查看下一步，请看当前画面推进或宣布完成。")
        elif event_type == "reboot_resume":
            obs.append("[事件] 233 重启已完成，请确认新状态并接着处理重启前未完的任务，用 draw_overlay 告知用户。")
        elif event_type == "dsh_message":
            obs.append("[来自绑定的 DSH 会话] 请结合当前真实桌面高效处理并给出清晰答复。")

        user_msg: dict[str, Any] = {"role": "user", "text": "\n".join(obs)}
        imgs: list[dict[str, str]] = []
        if storyboards:
            for sb in storyboards:
                if isinstance(sb, dict) and sb.get("b64"):
                    imgs.append({
                        "label": str(sb.get("label") or "delta_storyboard (chronological motion summary, do NOT click coordinates from this)"),
                        "b64": str(sb["b64"]),
                    })
        elif storyboard_b64:
            imgs.append({"label": "delta_storyboard (chronological motion summary, do NOT click coordinates from this)", "b64": storyboard_b64})
        if image_b64:
            imgs.append({"label": "current_screen (full-res 0..1000 coordinate frame)", "b64": image_b64})
        if imgs:
            user_msg["images"] = imgs
        if user_audios:
            clean_auds = [a for a in user_audios if isinstance(a, dict) and a.get("b64")]
            if clean_auds:
                user_msg["audios"] = clean_auds

        # Ephemeral probe runs against a shallow copy of self.messages so NOOP leaves main KV-cache 100% untouched!
        working_msgs = [*self.messages, user_msg] if ephemeral else self.messages
        if not ephemeral:
            self.messages.append(user_msg)

        tools = self.host.tool_schemas()
        max_rounds = int((self.cfg.get("general") or {}).get("max_tool_rounds") or 4)
        overlay_presented: OverlayDirective | None = None
        overlay_box: list[OverlayDirective | None] = [None]

        def _set_overlay_box(d: OverlayDirective):
            overlay_box[0] = d

        tool_ctx.set_overlay_sink(_set_overlay_box)

        total_latency_ms = 0
        last_usage: dict[str, int] = {}
        final_text = ""
        tools_used: list[str] = []
        round_timings: list[dict[str, Any]] = []
        rounds_used = 0
        last_tool_summary = ""

        def _abort_if_cancelled() -> dict[str, Any] | None:
            if cancel_check is None or not cancel_check():
                return None
            if not ephemeral:
                del self.messages[saved_msg_len:]
                self.step_count = saved_step_count
                self.goal = saved_goal
            return {
                "ok": False,
                "cancelled": True,
                "episode_id": self.episode_id,
                "step": self.step_count,
                "provider": self.provider_name,
                "model": self.provider.model,
                "latency_ms": total_latency_ms,
                "usage": last_usage,
                "rounds": rounds_used,
                "round_timings": round_timings,
                "tools_used": tools_used,
            }

        try:
            for round_idx in range(max_rounds + 1):
                cancelled_res = _abort_if_cancelled()
                if cancelled_res is not None:
                    return cancelled_res
                rounds_used = round_idx + 1
                turn = self.provider.generate(SYSTEM_PROMPT, working_msgs, tools)
                total_latency_ms += turn.latency_ms
                last_usage = turn.usage
                cancelled_res = _abort_if_cancelled()
                if cancelled_res is not None:
                    return cancelled_res
                self.total_prompt_tokens += turn.usage.get("prompt", 0)
                self.total_cached_tokens += turn.usage.get("cached", 0)
                if not ephemeral and turn.usage.get("prompt"):
                    self.last_prompt_tokens = int(turn.usage["prompt"])

                # Ephemeral probe returning NOOP with zero tools -> discard silently, zero memory pollution!
                if ephemeral and round_idx == 0 and not turn.tool_calls:
                    cleaned = (turn.text or "").strip().upper()
                    if not cleaned or cleaned.startswith("NOOP"):
                        return {
                            "ok": True,
                            "noop": True,
                            "episode_id": self.episode_id,
                            "step": self.step_count,
                            "provider": self.provider_name,
                            "model": self.provider.model,
                            "latency_ms": total_latency_ms,
                            "usage": last_usage,
                        }
                    # Decided to speak! Commit the probe turn into real session history now.
                    self.step_count += 1
                    self._strip_older_images()
                    self._maybe_compact_history()
                    saved_msg_len = len(self.messages)
                    self.messages.append(user_msg)
                    working_msgs = self.messages
                    ephemeral = False
                    if turn.usage.get("prompt"):
                        self.last_prompt_tokens = int(turn.usage["prompt"])
                elif ephemeral and round_idx == 0 and turn.tool_calls:
                    self.step_count += 1
                    self._strip_older_images()
                    self._maybe_compact_history()
                    saved_msg_len = len(self.messages)
                    self.messages.append(user_msg)
                    working_msgs = self.messages
                    ephemeral = False
                    if turn.usage.get("prompt"):
                        self.last_prompt_tokens = int(turn.usage["prompt"])

                asst_msg: dict[str, Any] = {
                    "role": "assistant",
                    "text": turn.text,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments, "raw_arguments": tc.raw_arguments}
                        for tc in turn.tool_calls
                    ],
                }
                if turn.raw_gemini_parts is not None:
                    asst_msg["_gemini_parts"] = turn.raw_gemini_parts
                if turn.reasoning_content is not None:
                    asst_msg["_reasoning_content"] = turn.reasoning_content
                working_msgs.append(asst_msg)

                if not turn.tool_calls:
                    round_timings.append({
                        "round": round_idx + 1,
                        "llm_ms": int(turn.latency_ms),
                        "tool_ms": 0,
                        "tools": [],
                        "output_tokens": int(turn.usage.get("output") or 0),
                    })
                    final_text = turn.text
                    break

                # Execute tool calls
                did_desktop = False
                only_overlay = all(tc.name == "draw_overlay" for tc in turn.tool_calls)
                if on_status and not only_overlay:
                    names = ", ".join(tc.name for tc in turn.tool_calls if tc.name != "draw_overlay")
                    if names:
                        on_status(f"🔧 {self.provider_name} 执行工具: {names}...")

                batch_aborted = False
                t_tool_start = time.perf_counter()
                round_tool_names = [tc.name for tc in turn.tool_calls]
                for tc in turn.tool_calls:
                    cancelled_res = _abort_if_cancelled()
                    if cancelled_res is not None:
                        return cancelled_res
                    tools_used.append(tc.name)
                    spec = self.host.tools.get(tc.name)
                    if spec is None:
                        res_obj = {"ok": False, "error": f"Unknown tool: {tc.name}"}
                        ex_imgs = []
                    elif batch_aborted and spec.modifies_desktop:
                        res_obj = {"ok": False, "aborted": "prior_action_aborted", "error": "Skipped after prior desktop action aborted; inspect refreshed screen first."}
                        ex_imgs = []
                    else:
                        try:
                            if spec.modifies_desktop and hasattr(tool_ctx, "mark_self_action"):
                                tool_ctx.mark_self_action()
                            out = spec.handler(tc.arguments, tool_ctx)
                            ex_imgs = out.pop("_extra_images", []) if isinstance(out, dict) else []
                            script_did_desktop = bool(out.pop("_did_desktop", False)) if isinstance(out, dict) else False
                            res_obj = out
                            if spec.modifies_desktop or script_did_desktop:
                                did_desktop = True
                            if isinstance(out, dict) and out.get("aborted"):
                                batch_aborted = True
                                did_desktop = True
                        except Exception as e:
                            res_obj = {"ok": False, "error": str(e)}
                            ex_imgs = []

                    res_json = json.dumps(res_obj, ensure_ascii=False)[:4000]
                    if tc.name != "draw_overlay":
                        last_tool_summary = f"{tc.name}: {res_json[:120]}"
                    working_msgs.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": res_json,
                        "images": ex_imgs,
                    })

                round_tool_ms = int((time.perf_counter() - t_tool_start) * 1000)
                round_timings.append({
                    "round": round_idx + 1,
                    "llm_ms": int(turn.latency_ms),
                    "tool_ms": round_tool_ms,
                    "tools": round_tool_names,
                    "output_tokens": int(turn.usage.get("output") or 0),
                })

                # If the model ONLY called draw_overlay (its final UI presentation), stop immediately — NO extra roundtrip!
                if only_overlay and overlay_box[0] is not None:
                    overlay_presented = overlay_box[0]
                    break

                if did_desktop and refresh_screen_cb is not None:
                    time.sleep(0.50)
                    new_b64, new_win, new_rect, new_uia = refresh_screen_cb()
                    self._strip_older_images()
                    post_msg: dict[str, Any] = {
                        "role": "user",
                        "text": f"[操作后新画面] 前台窗口={new_win} rect={new_rect} UIA={len(new_uia)}项"
                        + ("" if new_b64 else " (桌面当前无法截屏)"),
                    }
                    if new_b64:
                        post_msg["images"] = [{"label": "post_action_screen", "b64": new_b64}]
                    working_msgs.append(post_msg)

                if on_status:
                    on_status(f"⏳ {self.provider_name} 整合结果 ({round_idx + 1})...")

            # Guaranteed wrap-up turn if tool loop exhausted max_rounds without calling draw_overlay or speaking!
            # Keeps the exact same `tools` list so prefix KV-cache remains 100% warm (~1s).
            if overlay_presented is None and overlay_box[0] is None and not (final_text or "").strip():
                if on_status:
                    on_status(f"⏳ {self.provider_name} 汇总回复...")
                working_msgs.append({
                    "role": "user",
                    "text": "[系统提示] 工具轮次已达上限。请立刻调用 draw_overlay（或直接用简短中文文本）向用户汇报你目前的发现与结论，不要再调用其他调查工具。",
                })
                wrap_turn = self.provider.generate(SYSTEM_PROMPT, working_msgs, tools)
                rounds_used += 1
                total_latency_ms += wrap_turn.latency_ms
                last_usage = wrap_turn.usage
                self.total_prompt_tokens += wrap_turn.usage.get("prompt", 0)
                self.total_cached_tokens += wrap_turn.usage.get("cached", 0)
                if not ephemeral and wrap_turn.usage.get("prompt"):
                    self.last_prompt_tokens = int(wrap_turn.usage["prompt"])
                asst_wrap: dict[str, Any] = {
                    "role": "assistant",
                    "text": wrap_turn.text,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments, "raw_arguments": tc.raw_arguments}
                        for tc in wrap_turn.tool_calls
                    ],
                }
                if wrap_turn.raw_gemini_parts is not None:
                    asst_wrap["_gemini_parts"] = wrap_turn.raw_gemini_parts
                if wrap_turn.reasoning_content is not None:
                    asst_wrap["_reasoning_content"] = wrap_turn.reasoning_content
                working_msgs.append(asst_wrap)
                if wrap_turn.tool_calls:
                    for tc in wrap_turn.tool_calls:
                        tools_used.append(tc.name)
                        if tc.name == "draw_overlay":
                            spec = self.host.tools.get("draw_overlay")
                            if spec is not None:
                                try:
                                    out = spec.handler(tc.arguments, tool_ctx)
                                    res_obj = out
                                except Exception as e:
                                    res_obj = {"ok": False, "error": str(e)}
                            else:
                                res_obj = {"ok": False, "error": "draw_overlay unavailable"}
                        else:
                            res_obj = {"ok": False, "error": "max_tool_rounds reached; reply to user directly"}
                        working_msgs.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(res_obj, ensure_ascii=False)[:1000],
                        })
                if wrap_turn.text:
                    final_text = wrap_turn.text
        except Exception as e:
            # Roll back partial messages appended during this failed turn so history stays protocol-valid!
            if not ephemeral:
                del self.messages[saved_msg_len:]
                self.step_count = saved_step_count
                self.goal = saved_goal
            self._log_error(
                event_type,
                user_text,
                active_window,
                len(uia_controls),
                total_latency_ms,
                last_usage,
                str(e),
                rounds=rounds_used,
                tools_used=tools_used,
            )
            raise

        if overlay_presented is None:
            if overlay_box[0] is not None:
                overlay_presented = overlay_box[0]
            else:
                fallback = (final_text or "").strip()
                if not fallback and tools_used:
                    fallback = f"已执行 {', '.join(tools_used[-3:])}（未收到文本回复）"
                raw_lines = (final_text or "").splitlines()
                first_idx = next((i for i, ln in enumerate(raw_lines) if ln.strip()), -1)
                if first_idx >= 0:
                    toast = raw_lines[first_idx].strip()[:240]
                    rest = "\n".join(raw_lines[first_idx + 1 :]).strip()
                    detail = rest[:12000]
                else:
                    toast = (fallback or "已完成")[:240]
                    detail = last_tool_summary[:400] if last_tool_summary else ""
                overlay_presented = OverlayDirective(
                    annotations=[],
                    top_toast=toast,
                    detail_line=detail,
                    status="done",
                )

        self.last_overlay = overlay_presented
        self._log_event(
            event_type,
            user_text,
            active_window,
            len(uia_controls),
            total_latency_ms,
            last_usage,
            overlay_presented,
            rounds=rounds_used,
            tools_used=tools_used,
        )
        return {
            "ok": True,
            "episode_id": self.episode_id,
            "step": self.step_count,
            "provider": self.provider_name,
            "model": self.provider.model,
            "latency_ms": total_latency_ms,
            "usage": last_usage,
            "overlay": overlay_presented,
            "text": final_text,
            "rounds": rounds_used,
            "tools_used": tools_used,
            "round_timings": round_timings,
        }

    def _log_event(
        self,
        event_type: str,
        user_text: str,
        active_window: str,
        uia_count: int,
        latency_ms: int,
        usage: dict[str, int],
        ov: OverlayDirective,
        *,
        rounds: int = 1,
        tools_used: list[str] | None = None,
    ) -> None:
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "episode_id": self.episode_id,
            "step": self.step_count,
            "provider": self.provider_name,
            "model": self.provider.model,
            "event_type": event_type,
            "user_text": user_text,
            "active_window": active_window,
            "uia_count": uia_count,
            "latency_ms": latency_ms,
            "rounds": rounds,
            "tools_used": tools_used or [],
            "usage": usage,
            "status": ov.status,
            "top_toast": ov.top_toast,
            "detail_line": ov.detail_line,
            "ann_count": len(ov.annotations),
        }
        try:
            with self._event_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _log_error(
        self,
        event_type: str,
        user_text: str,
        active_window: str,
        uia_count: int,
        latency_ms: int,
        usage: dict[str, int],
        error: str,
        *,
        rounds: int = 1,
        tools_used: list[str] | None = None,
    ) -> None:
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "episode_id": self.episode_id,
            "step": self.step_count + 1,
            "provider": self.provider_name,
            "model": self.provider.model,
            "event_type": event_type,
            "user_text": user_text,
            "active_window": active_window,
            "uia_count": uia_count,
            "latency_ms": latency_ms,
            "rounds": rounds,
            "tools_used": tools_used or [],
            "usage": usage,
            "ok": False,
            "status": "error",
            "error": error[:600],
        }
        try:
            with self._event_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass
