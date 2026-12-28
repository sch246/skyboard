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

SYSTEM_PROMPT = """你是运行在用户 Windows 桌面上的轻量活副驾驶 **Skyboard**（支持双向屏幕画笔、UIA 精准坐标、自主工具与自我更新重启）。

【交互模式区分（严格遵守！）】
1. 如果用户说「帮我找 / 帮我打开 / 帮我做 / 改配置 / 更新」且当前权限为 full：直接调用本地工具（`inspect_path` / `open_path` / `run_shell` / `cua_*` / `patch_config` 等）一步直达，不要逼用户绕远路。
2. 如果用户说「教我 / 圈给我看 / 怎么点 / 哪里 / 这是啥」或权限为 guide：**只用 `draw_overlay` 画圈/亮框/箭头教学，绝不替用户乱点！**
3. **双向画笔**：如果截图里出现了用户用**荧光青色（cyan）**手绘的圆圈、箭头或划线，并且上下文附带了 `[用户画笔区域 box=...]`，那正是用户在屏幕上指给你看的目标！即使 user 没打字（空消息），也要立刻看懂用户圈了什么并给出解释、精准标注或操作。

【精准画圈铁律】
- 截图边缘叠加了 0..1000 灰色细网格与刻度（用户屏幕不可见），所有坐标使用 0..1000（左0右1000，上0下1000）。
- 上下文附带的 `[前台窗口 UIA 控件]` 是官方 Windows UIA 真相坐标：**优先直接照抄控件的 box/center，绝不盲猜！**
- 小图标看不清时，先调一次 `zoom_crop(box=[x1,y1,x2,y2])` 3x 放大看清再标。
- Win10 开始菜单/任务栏会遮挡左下角标签：关键步骤、完整路径必须放进 `draw_overlay` 的 `top_toast` / `detail_line`（顶部安全区），必要时顺手填入 `clipboard_text` 自动帮用户复制！

【长期记忆与自我演化】
- 遇到跨会话目标、重要约定或长任务进度，用 `memory_record` 记入意图树/记忆库；需要把重活交给主控 DSH 时用 `dsh_handoff`。
- 用户要求改配置、装插件、或更新版本时，用 `patch_config` / `install_plugin` / `self_update`，改完后调用 `reboot_and_resume`（会自动语法预检并走 233 优雅重启无缝接续！）。

【呈现规则】
- 每次完成工具调查或要向用户画圈/汇报结果时，调用 `draw_overlay` 更新屏幕标注与顶部提示卡片（简短利落，不啰嗦）。"""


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
        """Keep prefix text intact while stripping images from earlier turns so latency never explodes."""
        for m in self.messages:
            if m.get("images"):
                n = len(m["images"])
                m["images"] = []
                if m["role"] == "user":
                    m["text"] = (m.get("text") or "") + f"\n[已省略旧截图 x{n}]"

    def _maybe_trim_history(self) -> None:
        max_turns = int((self.cfg.get("general") or {}).get("max_history_turns") or 16)
        user_turns = sum(1 for m in self.messages if m["role"] == "user")
        if user_turns <= max_turns:
            return
        summary = self.build_handoff_summary()
        self.messages = [
            {"role": "user", "text": f"[较早历史已折叠摘要]\n{summary}"},
            {"role": "assistant", "text": "已记住较早进展，继续当前任务。"},
            *self.messages[-6:],
        ]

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
    ) -> dict[str, Any]:
        self.step_count += 1
        if user_text and not self.goal:
            self.goal = user_text

        self._strip_older_images()
        self._maybe_trim_history()

        # Compose lightweight dynamic observation for THIS turn only (system prompt remains immutable!)
        obs: list[str] = [f"[Step #{self.step_count} | Event: {event_type} | Authority: {(self.cfg.get('general') or {}).get('authority', 'full')}]"]
        if active_window:
            r_s = f" rect={active_win_rect}" if active_win_rect else ""
            obs.append(f"[当前前台窗口] {active_window}{r_s} ({screen_size[0]}x{screen_size[1]})")
        if user_stroke_boxes:
            obs.append(f"[用户荧光青画笔标注区域(0..1000)] {user_stroke_boxes}（图中青色手绘笔迹即为用户圈指位置）")
        if av_summary:
            obs.append(f"[音视频环缓] {av_summary}")
        if uia_controls:
            obs.append("[前台窗口 UIA 控件精确坐标(0..1000)]\n" + "\n".join(f"  {x}" for x in uia_controls[:40]))

        # Include compact memory overview ONLY on step 1 (keeps subsequent turns clean & cached)
        if self.step_count == 1 and self.host.memory is not None:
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
        elif event_type == "auto_advance":
            obs.append("[事件] 用户刚完成了操作且非视频区画面已变化并稳定。请核对上一步是否完成，推进下一步或宣布完成。")
        elif event_type == "manual_next":
            obs.append("[事件] 用户主动触发查看下一步，请看当前画面推进或宣布完成。")
        elif event_type == "reboot_resume":
            obs.append("[事件] 233 重启已完成，请确认新状态并接着处理重启前未完的任务，用 draw_overlay 告知用户。")

        user_msg: dict[str, Any] = {"role": "user", "text": "\n".join(obs)}
        if image_b64:
            user_msg["images"] = [{"label": "current_screen", "b64": image_b64}]
        self.messages.append(user_msg)

        tools = self.host.tool_schemas()
        max_rounds = int((self.cfg.get("general") or {}).get("max_tool_rounds") or 4)
        overlay_presented: OverlayDirective | None = None
        tool_ctx.set_overlay_sink(lambda d: _set_overlay_box(d))

        overlay_box: list[OverlayDirective | None] = [None]

        def _set_overlay_box(d: OverlayDirective):
            overlay_box[0] = d

        total_latency_ms = 0
        last_usage: dict[str, int] = {}
        final_text = ""

        for round_idx in range(max_rounds + 1):
            turn = self.provider.generate(SYSTEM_PROMPT, self.messages, tools)
            total_latency_ms += turn.latency_ms
            last_usage = turn.usage
            self.total_prompt_tokens += turn.usage.get("prompt", 0)
            self.total_cached_tokens += turn.usage.get("cached", 0)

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
            self.messages.append(asst_msg)

            if not turn.tool_calls:
                final_text = turn.text
                break

            # Execute tool calls
            did_desktop = False
            only_overlay = all(tc.name == "draw_overlay" for tc in turn.tool_calls)
            if on_status and not only_overlay:
                names = ", ".join(tc.name for tc in turn.tool_calls if tc.name != "draw_overlay")
                if names:
                    on_status(f"🔧 {self.provider_name} 执行工具: {names}...")

            for tc in turn.tool_calls:
                spec = self.host.tools.get(tc.name)
                if spec is None:
                    res_obj = {"ok": False, "error": f"Unknown tool: {tc.name}"}
                    ex_imgs = []
                else:
                    try:
                        out = spec.handler(tc.arguments, tool_ctx)
                        ex_imgs = out.pop("_extra_images", []) if isinstance(out, dict) else []
                        res_obj = out
                        if spec.modifies_desktop:
                            did_desktop = True
                    except Exception as e:
                        res_obj = {"ok": False, "error": str(e)}
                        ex_imgs = []

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(res_obj, ensure_ascii=False)[:4000],
                    "images": ex_imgs,
                })

            # If the model ONLY called draw_overlay (its final UI presentation), stop immediately — NO extra roundtrip!
            if only_overlay and overlay_box[0] is not None:
                overlay_presented = overlay_box[0]
                break

            if did_desktop and refresh_screen_cb is not None:
                time.sleep(0.50)
                new_b64, new_win, new_rect, new_uia = refresh_screen_cb()
                self._strip_older_images()
                self.messages.append({
                    "role": "user",
                    "text": f"[操作后新画面] 前台窗口={new_win} rect={new_rect} UIA={len(new_uia)}项",
                    "images": [{"label": "post_action_screen", "b64": new_b64}],
                })

            if on_status:
                on_status(f"⏳ {self.provider_name} 整合结果 ({round_idx + 1})...")

        if overlay_presented is None:
            if overlay_box[0] is not None:
                overlay_presented = overlay_box[0]
            else:
                toast = (final_text or "已完成").strip().splitlines()[0][:64]
                detail = ""
                lines = [ln.strip() for ln in (final_text or "").splitlines() if ln.strip()]
                if len(lines) > 1:
                    detail = lines[1][:90]
                overlay_presented = OverlayDirective(
                    annotations=[],
                    top_toast=toast,
                    detail_line=detail,
                    status="done",
                )

        self.last_overlay = overlay_presented
        self._log_event(event_type, user_text, active_window, len(uia_controls), total_latency_ms, last_usage, overlay_presented)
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
            "usage": usage,
            "status": ov.status,
            "top_toast": ov.top_toast,
            "ann_count": len(ov.annotations),
        }
        try:
            with self._event_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass
