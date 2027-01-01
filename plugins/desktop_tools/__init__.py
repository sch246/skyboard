# -*- coding: utf-8 -*-
"""Desktop overlay, zoom_crop, UIA inspection, file/shell, input, and AV-ring tools."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from skyboard.agent import OverlayDirective


def register(host) -> None:
    def _draw_overlay(args: dict[str, Any], ctx: Any) -> dict[str, Any]:
        directive = OverlayDirective(
            annotations=list(args.get("annotations") or []),
            top_toast=str(args.get("top_toast") or ""),
            detail_line=str(args.get("detail_line") or ""),
            clipboard_text=str(args.get("clipboard_text") or ""),
            status=str(args.get("status") or "done"),
            transient=bool(args.get("transient", False)),
        )
        ctx.emit_overlay(directive)
        return {"ok": True, "presented": directive.top_toast, "annotations": len(directive.annotations)}

    host.register_tool(
        name="draw_overlay",
        description=(
            "更新屏幕顶部安全区的文字提示卡片（可选自动复制文本到剪贴板），并在需要指路/解说画面时绘制手画箭头、自由曲线路线或文字标记。"
            "注意：普通聊天/问答/确认进度时 annotations 留空 []；需要指明位置时**优先用文字+手画箭头(arrow)或自由曲线(polyline)**，尽量少用挡视野的 box。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["guiding", "done", "need_input"],
                    "description": "guiding=还有后续步骤需跟进; done=本步/任务完成; need_input=等待用户回答",
                },
                "top_toast": {"type": "string", "description": "顶部安全区主内容（支持自动换行，直说结论或行动）"},
                "detail_line": {"type": "string", "description": "可选补充说明（支持多行自动换行，如完整路径/详细解释/下一步说明）"},
                "clipboard_text": {"type": "string", "description": "可选，自动写入系统剪贴板的路径或命令"},
                "transient": {"type": "boolean", "description": "仅用于极短暂的系统状态确认；普通对话回答请保持 false"},
                "annotations": {
                    "type": "array",
                    "description": (
                        "可选手画屏幕标注（默认常驻不自动消失，直到覆盖或清屏）。普通对话必须留空 []！"
                        "首选 arrow（传 to=[x,y] + label='文字'，from 可省略也可自己指定空地起点）或 polyline（传多点 points=[[x1,y1],...] + arrow_end=true 画绕障曲线/游戏走位）。"
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["arrow", "polyline", "text", "circle", "box", "callout"]},
                            "to": {"type": "array", "items": {"type": "number"}, "description": "arrow 指向的目标 [x, y] (0..1000)"},
                            "from": {"type": "array", "items": {"type": "number"}, "description": "arrow 可选起点 [x, y] (0..1000)，由你看图选空地放文字；省略则自动选近处留白"},
                            "points": {
                                "type": "array",
                                "items": {"type": "array", "items": {"type": "number"}},
                                "description": "polyline 自由手画路径点列 [[x1,y1], [x2,y2], ...] (0..1000)，适合曲线指路与游戏路线",
                            },
                            "arrow_end": {"type": "boolean", "description": "polyline 末端是否甩出手画箭尖（默认 true）"},
                            "bend": {"type": "number", "description": "可选手画弧弯系数（如 0.14 或 -0.14），不填自动自然轻弯"},
                            "width": {"type": "number", "description": "可选笔触宽度（默认 4.2）"},
                            "tip_gap": {"type": "number", "description": "箭尖离目标点的像素呼吸缝（默认 9px，不糊按钮字样）"},
                            "label_pos": {"type": "array", "items": {"type": "number"}, "description": "可选显式指定文字标签中心 [x, y]"},
                            "center": {"type": "array", "items": {"type": "number"}},
                            "radius": {"type": "number"},
                            "box": {"type": "array", "items": {"type": "number"}},
                            "pos": {"type": "array", "items": {"type": "number"}},
                            "label": {"type": "string"},
                            "text": {"type": "string"},
                            "color": {"type": "string"},
                        },
                        "required": ["type"],
                    },
                },
            },
            "required": ["status", "top_toast"],
        },
        handler=_draw_overlay,
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="zoom_crop",
        description="从 1080p 原图 3x 无损放大局部区域并叠加精细 0..1000 全局刻度，用来精瞄小图标或小字。",
        parameters={
            "type": "object",
            "properties": {
                "box": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "[x1, y1, x2, y2] 归一化 0..1000 区域",
                }
            },
            "required": ["box"],
        },
        handler=lambda args, ctx: ctx.zoom_crop(args.get("box") or [0, 0, 500, 500]),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="cua_uia",
        description="通过官方 Windows UIA 桥读取指定应用或当前前台窗口的精确控件列表及 0..1000 归一化坐标。",
        parameters={
            "type": "object",
            "properties": {"app_query": {"type": "string", "description": "可选应用名关键字，空则读当前前台窗口"}},
        },
        handler=lambda args, ctx: ctx.cua_uia(str(args.get("app_query") or "")),
        plugin_id="desktop_tools",
    )

    def _inspect_path(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        p = Path(os.path.expandvars(str(args.get("path") or ""))).expanduser()
        if not p.exists():
            return {"ok": True, "exists": False, "path": str(p)}
        if p.is_dir():
            entries = [x.name for x in list(p.iterdir())[:25]]
            return {"ok": True, "exists": True, "is_dir": True, "path": str(p), "entries": entries}
        return {"ok": True, "exists": True, "is_file": True, "path": str(p), "size": p.stat().st_size}

    host.register_tool(
        name="inspect_path",
        description="检查本机文件或目录是否存在并列出前 25 项。",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        handler=_inspect_path,
        plugin_id="desktop_tools",
    )

    def _open_path(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        p = os.path.expandvars(str(args.get("path") or ""))
        if os.name == "nt":
            if args.get("select") and Path(p).exists():
                subprocess.Popen(["explorer.exe", f"/select,{p}"])
            else:
                os.startfile(p)  # type: ignore[attr-defined]
            return {"ok": True, "opened": p}
        return {"ok": False, "error": "open_path is supported on Windows desktop"}

    host.register_tool(
        name="open_path",
        description="直接打开本地目录/选中文件（explorer /select）、打开网址或启动程序。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "select": {"type": "boolean", "description": "true 时在资源管理器中直接选中该文件"},
            },
            "required": ["path"],
        },
        handler=_open_path,
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    def _run_shell(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        cmd = str(args.get("command") or "")
        cp = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=12, encoding="utf-8", errors="replace")
        return {"ok": cp.returncode == 0, "rc": cp.returncode, "stdout": cp.stdout[:1200], "stderr": cp.stderr[:400]}

    host.register_tool(
        name="run_shell",
        description="执行简短本机命令（查状态、打开系统设置等）。",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        handler=_run_shell,
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="cua_click",
        description="直接点击屏幕归一化 0..1000 坐标 [x, y]（仅在用户要求代点且权限为 full 时使用）。",
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "double": {"type": "boolean"},
                "right": {"type": "boolean"},
            },
            "required": ["x", "y"],
        },
        handler=lambda args, ctx: ctx.cua_click(
            int(args.get("x", 500)), int(args.get("y", 500)),
            bool(args.get("double", False)), bool(args.get("right", False)),
        ),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="cua_type",
        description="向当前焦点输入框粘贴文本（可选回车，默认贴完自动还原用户原剪贴板）。大段文本/代码修改请优先用 clipboard_read + clipboard_edit。",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "enter": {"type": "boolean"},
                "restore_clipboard": {"type": "boolean", "description": "是否贴完自动还原用户原剪贴板（默认 true）"},
            },
            "required": ["text"],
        },
        handler=lambda args, ctx: ctx.cua_type(
            str(args.get("text") or ""),
            bool(args.get("enter", False)),
            bool(args.get("restore_clipboard", True)),
        ),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="cua_key",
        description="发送单个按键或快捷键组合（如 enter/escape/tab/r/f5 + ctrl/alt/shift/win）。高频编辑快捷键优先用 cua_shortcut，连续多步用 cua_keys。",
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "modifiers": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["key"],
        },
        handler=lambda args, ctx: ctx.cua_key(str(args.get("key") or "enter"), list(args.get("modifiers") or [])),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="cua_shortcut",
        description=(
            "执行语义级高频编辑/浏览器快捷键：select_all/copy/paste/cut/undo/redo/redo_shift/save/find/replace/"
            "line_start/line_end/doc_top/doc_bottom/select_line_start/select_line_end/delete_word/delete_line/"
            "new_tab/close_tab/reopen_tab/next_tab/prev_tab/refresh/hard_refresh/back/forward/address_bar/switch_window。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "语义快捷键名称，如 select_all / copy / paste / undo / redo / save / find"},
                "repeat": {"type": "integer", "description": "重复次数（默认 1，如 undo x3）"},
            },
            "required": ["action"],
        },
        handler=lambda args, ctx: ctx.cua_shortcut(str(args.get("action") or ""), int(args.get("repeat") or 1)),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="cua_keys",
        description=(
            "单次调用按顺序执行一串键鼠步骤（大幅减少工具轮次！）。每项可写："
            "语义快捷键(select_all/copy/paste/undo/redo/find/save)、组合键(ctrl+f/alt+f4/down*5)、"
            "文本输入(type:关键词)、点击(click:500,300)、滚轮(scroll:-3)、等待(sleep:150)。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "步骤数组，例如 [\"ctrl+f\", \"type:ap-northeast\", \"enter\"]",
                }
            },
            "required": ["steps"],
        },
        handler=lambda args, ctx: ctx.cua_keys(list(args.get("steps") or [])),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="cua_scroll",
        description="在当前鼠标处或指定 0..1000 坐标 [x, y] 滚动鼠标滚轮（正数向上滚，负数向下滚）。",
        parameters={
            "type": "object",
            "properties": {
                "notches": {"type": "integer", "description": "滚轮格数：正数向上、负数向下（如 -5 向下翻页）"},
                "x": {"type": "integer", "description": "可选 0..1000 坐标 X"},
                "y": {"type": "integer", "description": "可选 0..1000 坐标 Y"},
            },
            "required": ["notches"],
        },
        handler=lambda args, ctx: ctx.cua_scroll(
            int(args.get("notches", -3)),
            int(args["x"]) if args.get("x") is not None else None,
            int(args["y"]) if args.get("y") is not None else None,
        ),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="clipboard_read",
        description=(
            "把系统剪贴板当作工作文档读取（文本自动带行号并支持分页/关键字搜行；图片直接返回图像让你看见；文件返回路径列表）。"
            "设 pull_from_focus=true 时自动执行 Ctrl+A -> Ctrl+C 把当前焦点输入框/网页代码编辑器的全部内容（含滚出屏幕外的部分）一次无损拉进来！"
        ),
        parameters={
            "type": "object",
            "properties": {
                "pull_from_focus": {"type": "boolean", "description": "true 时先自动执行 Ctrl+A -> Ctrl+C 从当前焦点编辑器全文拉取（默认 false，仅读现有剪贴板）"},
                "start_line": {"type": "integer", "description": "起始行号（默认 1）"},
                "max_lines": {"type": "integer", "description": "最多返回行数（默认 120，最大 300）"},
                "query": {"type": "string", "description": "可选关键词，只返回包含该关键词的带行号行"},
            },
        },
        handler=lambda args, ctx: ctx.clipboard_read(
            pull_from_focus=bool(args.get("pull_from_focus", False)),
            start_line=int(args.get("start_line") or 1),
            max_lines=int(args.get("max_lines") or 120),
            query=str(args.get("query") or ""),
        ),
        plugin_id="desktop_tools",
        modifies_desktop=False,
    )

    host.register_tool(
        name="clipboard_edit",
        description=(
            "像编辑代码文件一样精确修改剪贴板工作缓冲并写回系统剪贴板！支持 edits=[{old_text, new_text}] 多处精确替换、"
            "行号区间替换(start_line/end_line+content)或整段覆写(content)。"
            "强烈建议改 JSON 时传 validate='json' 先做语法校验（防多逗号/缺括号），再配 push_to_focus=true 一键 Ctrl+A -> Ctrl+V 原子写回编辑器！"
        ),
        parameters={
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "description": "精确替换列表（推荐），每项含 old_text 和 new_text（可选 replace_all）",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "replace_all": {"type": "boolean"},
                        },
                        "required": ["old_text", "new_text"],
                    },
                },
                "content": {"type": "string", "description": "整段写入新文本，或配合 start_line/end_line 替换指定行区间"},
                "start_line": {"type": "integer", "description": "可选 1-based 起始行（配合 content）"},
                "end_line": {"type": "integer", "description": "可选 1-based 结束行（含，配合 content）"},
                "validate": {"type": "string", "enum": ["none", "json"], "description": "写回前语法预检：json 校验失败会拦截并报精确行号"},
                "push_to_focus": {"type": "boolean", "description": "true 时写回剪贴板后立刻自动执行 Ctrl+A -> Ctrl+V 覆盖当前焦点编辑器（默认 false）"},
            },
        },
        handler=lambda args, ctx: ctx.clipboard_edit(
            edits=args.get("edits"),
            content=args.get("content"),
            start_line=args.get("start_line"),
            end_line=args.get("end_line"),
            validate=str(args.get("validate") or "none"),
            push_to_focus=bool(args.get("push_to_focus", False)),
        ),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="grab_av_recent",
        description="从 30s 音视频环形缓存抽取最近几秒的关键画面帧和系统音频摘要。",
        parameters={
            "type": "object",
            "properties": {"seconds": {"type": "integer", "description": "回看秒数 (1..25)"}},
        },
        handler=lambda args, ctx: ctx.grab_av_recent(int(args.get("seconds") or 8)),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="attention",
        description=(
            "统一视听注意力积木与等待哨兵（视觉与音频共享同一套 Base 底盘 + Dynamic Overlay 动态叠加语法，按积木 kind 自动分流）：\n"
            "- action='status'：一次查看当前视觉+音频全部注意力积木、灵敏度、动态底噪与语音策略；\n"
            "- action='preset'：切换视觉配方(passive/watchful/gaming/quiet)或音频配方(wake_default/wake_with_followup/dictation_relaxed/manual_only)；\n"
            "- action='add' / 'remove' / 'clear_overlays'：在默认底盘(layer='base')上热叠加(layer='overlay', 支持 ttl_s/once 自动恢复)或移除任意视听积木：\n"
            "  * 视觉积木：attention_boost / heartbeat / total_change / change_rate / suppress_region(max_rate) / suppress_while_text / text_appear / text_gone；\n"
            "  * 音频积木：audio_wake_word(action='wake'|'interrupt'|'stop', phrases=[...]) / audio_end_of_turn(silence_debounce_sec) / audio_attention_boost(allow_followup_without_wake) / audio_suppress / audio_voiceprint_gate / audio_energy_spike；\n"
            "- action='wait'：非阻塞挂起屏幕哨兵，等待文字出现/消失(text, gone, region/near)、画面变化(change)、停稳(settle)或窗口标题(window)；\n"
            "- action='focus' / 'mute' / 'ambient'：投射高斯注意力焦点(foci)、静音区域(box)或标记常态背景。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "preset", "add", "remove", "clear_overlays", "clear", "wait", "focus", "mute", "ambient"],
                    "description": "操作类型（默认 status）",
                },
                "modality": {
                    "type": "string",
                    "enum": ["all", "visual", "audio"],
                    "description": "目标模态：all(默认，按积木 kind 与 preset 名自动路由) | visual | audio",
                },
                "layer": {
                    "type": "string",
                    "enum": ["overlay", "base"],
                    "description": "overlay=动态叠加层(默认，支持 ttl_s/once)；base=修改默认底盘",
                },
                "preset": {"type": "string", "description": "视觉或音频预设配方名"},
                "blocks": {
                    "type": "array",
                    "description": "要添加或替换的视听积木列表（每项含 kind 及对应参数，可同批混传视觉与音频积木）",
                    "items": {"type": "object"},
                },
                "remove": {"type": "array", "items": {"type": "string"}, "description": "按 name 移除指定积木"},
                "persist": {"type": "boolean", "description": "修改 layer='base' 时是否写回 skyboard.toml"},
                "foci": {"type": "array", "items": {"type": "object"}, "description": "action='focus' 时的 1~4 个高斯焦点 [{x,y,radius,weight,half_life_sec}]"},
                "box": {"type": "array", "items": {"type": "integer"}, "description": "action='mute' 时的 [x1,y1,x2,y2] 0..1000 静音框"},
                "clear": {"type": "boolean", "description": "清空旧积木或焦点"},
                "mode": {"type": "string", "enum": ["change", "settle", "window", "text"], "description": "action='wait' 时的等待模式"},
                "text": {"type": "string", "description": "action='wait' 时要等待出现或消失的文字"},
                "gone": {"type": "boolean", "description": "action='wait' 配合 text：false=等出现(默认)，true=等消失"},
                "region": {"type": "array", "items": {"type": "integer"}, "description": "action='wait' 时的 [x1,y1,x2,y2] 0..1000 位置框"},
                "near": {"type": "array", "items": {"type": "integer"}, "description": "action='wait' 时的 [x,y] 0..1000 中心点"},
                "radius": {"type": "integer", "description": "配合 near 的 0..1000 半径（默认 120）"},
                "window_contains": {"type": "string", "description": "action='wait' 且 mode='window' 时的窗口标题关键字"},
                "timeout_sec": {"type": "number", "description": "action='wait' 的最长等待秒数（默认 30，最大 180）"},
            },
        },
        handler=lambda args, ctx: ctx.attention(
            action=str(args.get("action") or "status"),
            modality=str(args.get("modality") or "all"),
            layer=str(args.get("layer") or "overlay"),
            preset=str(args.get("preset") or ""),
            blocks=list(args.get("blocks") or args.get("add") or []),
            remove=list(args.get("remove") or []),
            persist=args.get("persist"),
            foci=args.get("foci"),
            box=args.get("box"),
            clear=bool(args.get("clear", False)),
            mode=str(args.get("mode") or "change"),
            text=str(args.get("text") or ""),
            gone=bool(args.get("gone", False)),
            region=args.get("region"),
            near=args.get("near"),
            radius=int(args.get("radius") or 120),
            window_contains=str(args.get("window_contains") or ""),
            timeout_sec=float(args.get("timeout_sec") or 30.0),
        ),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="watch_ambient",
        description="把当前屏幕上重复闪烁的背景动画/进度条/视频动态记入常态基线，避免收集流误触发。",
        parameters={"type": "object", "properties": {}},
        handler=lambda _args, ctx: ctx.watch_ambient(),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="watch_mute",
        description="静音指定 0..1000 区域（如视频播放器画面），使收集流忽略该区域变化；不传 box 或传空数组可清空所有静音区。",
        parameters={
            "type": "object",
            "properties": {
                "box": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "[x1, y1, x2, y2] 归一化 0..1000 区域；空数组表示清空静音区",
                }
            },
        },
        handler=lambda args, ctx: ctx.watch_mute(args.get("box")),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="watch_focus",
        description=(
            "向屏幕投入 1~4 个高斯波空间注意力焦点（连续正态分布，无硬边框），重新分配守恒的总注意力预算并随半衰期自然衰减。"
            "也可传负权重（-1.0..-0.05）对视频区做平滑抑制；传空数组 clear=true 恢复全屏均匀待机。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "foci": {
                    "type": "array",
                    "description": "1~4 个高斯焦点波列表",
                    "items": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "integer", "description": "中心 X (0..1000)"},
                            "y": {"type": "integer", "description": "中心 Y (0..1000)"},
                            "radius": {"type": "integer", "description": "高斯平滑半径 sigma (35..450，越小越聚焦越灵敏)"},
                            "weight": {"type": "number", "description": "正权重 0.05..1.0 聚焦（总和自动守恒<=1）；负权重 -1.0..-0.05 平滑抑制噪点"},
                            "half_life_sec": {"type": "number", "description": "注意力半衰期秒数（默认 90）"},
                            "label": {"type": "string", "description": "可选标签（如 状态栏/锁附进度）"},
                        },
                        "required": ["x", "y"],
                    },
                },
                "clear": {"type": "boolean", "description": "是否先清空旧焦点（默认 true）"},
            },
        },
        handler=lambda args, ctx: ctx.watch_focus(list(args.get("foci") or []), clear=bool(args.get("clear", True))),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="watch_blocks",
        description=(
            "组合式预测注意力积木管理（与 phone-mesh 统一语法）：可切换默认配方(passive/watchful/gaming/quiet)，"
            "或热增删积木：attention_boost（注视后增敏衰减）、heartbeat（定时唤醒）、total_change（区域总变动）、"
            "change_rate（变动速率/停稳）、suppress_region（硬静音或预测速率带 max_rate）、suppress_while_text（文字存在时抑制）、"
            "text_appear / text_gone（局部文字出现/消失）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "preset": {"type": "string", "enum": ["passive", "watchful", "gaming", "quiet"], "description": "切换默认注意力积木配方"},
                "add": {
                    "type": "array",
                    "description": "热添加的积木列表（每项含 kind 与对应参数，region 支持 0..1000 或 0..1）",
                    "items": {"type": "object"},
                },
                "remove": {"type": "array", "items": {"type": "string"}, "description": "按 name 移除指定积木"},
                "clear": {"type": "boolean", "description": "是否清空当前全部积木"},
                "status": {"type": "boolean", "description": "仅查看当前所有积木与灵敏度状态"},
            },
        },
        handler=lambda args, ctx: ctx.watch_blocks(
            preset=str(args.get("preset") or ""),
            add=list(args.get("add") or []),
            remove=list(args.get("remove") or []),
            clear=bool(args.get("clear", False)),
            status=bool(args.get("status", False)),
        ),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="voice_blocks",
        description=(
            "组合式音频注意力积木与语音策略管理（与 watch_blocks 对称，支持 Base 默认设置 + Dynamic Overlay 动态叠加层）：\n"
            "- 可热叠加(layer='overlay', 支持 ttl_s 自动过期与 once 一次性)或修改默认(layer='base', persist=true 写回 skyboard.toml)：\n"
            "  * audio_wake_word: 支持 action='wake'(唤醒词, 如['哈基米','下一步']) / action='interrupt'(打断词, 如['停','等等','别点']) / action='stop'(收尾结束聆听词, 如['好了','发送'])；\n"
            "  * audio_end_of_turn: 动态调大/调小停顿防抖 silence_debounce_sec(0.25..5s)、max_record_sec、no_speech_timeout_sec、continue_on_rising_energy；\n"
            "  * audio_attention_boost: 提问后动态开启免唤醒词追问窗口(allow_followup_without_wake=true, half_life_s=15, once=true)；\n"
            "  * audio_suppress: 临时抑制被动唤醒/能量触发(ttl_s=600, allow_interrupt=true)；\n"
            "  * audio_voiceprint_gate: 声纹门控阈值与开关；\n"
            "- 同时支持 Agent 主动调整 speak_mode('auto'|'always'|'off') 与 audio_passthrough('auto'|'always'|'off')。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": ["wake_default", "wake_with_followup", "dictation_relaxed", "manual_only"],
                    "description": "切换 Base 默认音频注意力积木配方",
                },
                "layer": {
                    "type": "string",
                    "enum": ["overlay", "base"],
                    "description": "overlay=动态叠加层(默认，支持 ttl_s/once，不弄脏默认配置)；base=修改默认底盘",
                },
                "add": {
                    "type": "array",
                    "description": "添加或替换同名积木列表（每项含 kind 及参数，如 {kind:'audio_wake_word', name:'barge_in', action:'interrupt', phrases:['停','等等'], ttl_s:120}）",
                    "items": {"type": "object"},
                },
                "remove": {"type": "array", "items": {"type": "string"}, "description": "按 name 移除指定积木"},
                "clear_overlays": {"type": "boolean", "description": "清空全部动态叠加积木，恢复默认底盘"},
                "speak_mode": {
                    "type": "string",
                    "enum": ["auto", "always", "off"],
                    "description": "调整语音出声策略：auto=默认开(模型自主决定是否调用 speak)；always=语音轮次兜底朗读；off=静音",
                },
                "audio_passthrough": {
                    "type": "string",
                    "enum": ["auto", "always", "off"],
                    "description": "调整原生音频直传策略（当模型 supports_audio=true 时生效）",
                },
                "silence_debounce_sec": {
                    "type": "number",
                    "description": "快捷设置话毕静音防抖秒数 (0.25..5.0)；layer='overlay' 时作为动态覆盖，layer='base' 时改默认",
                },
                "ttl_s": {
                    "type": "number",
                    "description": "配合 silence_debounce_sec 快捷覆盖使用的 TTL 秒数（仅 overlay 生效）",
                },
                "persist": {
                    "type": "boolean",
                    "description": "是否把 base 积木与 speak_mode/audio_passthrough 改动写回 skyboard.toml（默认仅当改动配置项或 layer='base' 时持久化，传 false 仅内存生效）",
                },
                "status": {"type": "boolean", "description": "仅查看当前 Base/Overlay 音频积木与语音策略状态"},
            },
        },
        handler=lambda args, ctx: ctx.voice_blocks(
            preset=str(args.get("preset") or ""),
            layer=str(args.get("layer") or "overlay"),
            add=list(args.get("add") or []),
            remove=list(args.get("remove") or []),
            clear_overlays=bool(args.get("clear_overlays", False)),
            speak_mode=str(args.get("speak_mode") or ""),
            audio_passthrough=str(args.get("audio_passthrough") or ""),
            silence_debounce_sec=(
                float(args["silence_debounce_sec"]) if args.get("silence_debounce_sec") is not None else None
            ),
            ttl_s=float(args["ttl_s"]) if args.get("ttl_s") is not None else None,
            persist=args.get("persist"),
            status=bool(args.get("status", False)),
        ),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="find_text",
        description="使用本机 Windows 离线中英文 OCR 识别屏幕上或局部区域的文字及 0..1000 坐标（图片/监控大屏/游戏无 UIA 时特别好用）。",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "要查找的关键词，留空列出全部识别行"},
                "region": {"type": "array", "items": {"type": "integer"}, "description": "可选 [x1,y1,x2,y2] 0..1000 裁切区域"},
            },
        },
        handler=lambda args, ctx: ctx.find_text(str(args.get("query") or ""), args.get("region")),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="sky_script",
        description=(
            "在 Skyboard 进程内直接执行短 Python 脚本（毫秒级直通，特别适合游戏界面、复杂手绘路线/多图层画板、颜色/模板视觉定位、多步连贯操作）。"
            "已预注入句柄："
            "canvas（.arrow/.polyline/.text/.circle/.box/.set_banner/.clear/.commit，坐标 0..1000）、"
            "screen（.frame/.grab/.crop/.find_color/.match_template/.ocr/.diff/.save_crop/.is_black）、"
            "input（.click/.move/.drag/.key/.shortcut/.keys/.scroll/.type_text/.sleep/.foreground）、"
            "clipboard（.read/.edit/.write）、uia（.controls/.find，普通 App 可用、游戏里返回空）、"
            "mem（同会话跨脚本持久字典）以及 np/cv2/math/time/json/re/Path。可赋值 result = {...} 返回摘要。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "要执行的 Python 代码；画图后自动 commit，需要返回结构化数据可赋值给 result"},
                "timeout_sec": {"type": "number", "description": "超时秒数（默认 12，最大 45）"},
            },
            "required": ["code"],
        },
        handler=lambda args, ctx: ctx.run_script(
            str(args.get("code") or ""),
            timeout_sec=float(args.get("timeout_sec") or 12.0),
        ),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="wait_screen",
        description=(
            "挂起非阻塞收集流哨兵：支持结合位置等待特定字样出现(text='完成', region=[...] 或 near=[x,y])或消失(text='加载中', gone=true，带边缘安全缓冲+位置过滤+双帧防抖+第0拍预检)、"
            "等待画面变化(change)、停稳(settle)、或窗口标题出现关键字(window)。绝不死等轮询！"
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["change", "settle", "window", "text"], "description": "等待条件（传了 text 时自动按 text 模式）"},
                "text": {"type": "string", "description": "要等待出现或消失的文字（离线 WinRT 中英文 OCR，支持模糊匹配）"},
                "gone": {"type": "boolean", "description": "仅 text 模式有效：false=等出现(默认)，true=等消失（连续2拍确认防闪烁）"},
                "region": {"type": "array", "items": {"type": "integer"}, "description": "可选 [x1,y1,x2,y2] 0..1000 精确位置限定框（自动外扩防切字，再按文字中心落框过滤）；留空时优先复用 near 或 watch_focus"},
                "near": {"type": "array", "items": {"type": "integer"}, "description": "可选 [x, y] 0..1000 目标中心点（与 radius 配合，比手算 region 更直觉）"},
                "radius": {"type": "integer", "description": "配合 near 使用的 0..1000 半径（默认 120）"},
                "window_contains": {"type": "string", "description": "mode=window 时要匹配的窗口标题关键字"},
                "timeout_sec": {"type": "number", "description": "最长等待秒数（默认 30，最大 180）"},
            },
        },
        handler=lambda args, ctx: ctx.wait_screen(
            mode=str(args.get("mode") or "change"),
            window_contains=str(args.get("window_contains") or ""),
            text=str(args.get("text") or ""),
            gone=bool(args.get("gone", False)),
            region=args.get("region"),
            near=args.get("near"),
            radius=int(args.get("radius") or 120),
            timeout_sec=float(args.get("timeout_sec") or 30.0),
        ),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="camera_list",
        description="枚举本机可用的 USB/UVC 摄像头索引与设备名（不长驻占用摄像头）。",
        parameters={
            "type": "object",
            "properties": {
                "max_index": {"type": "integer", "description": "最多探测的摄像头索引数（默认 5）"},
            },
        },
        handler=lambda args, ctx: ctx.camera_list(int(args.get("max_index") or 5)),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="camera_snap",
        description="按需打开本机摄像头拍一张照片并立刻释放句柄（不占着摄像头红灯，也不影响腾讯会议等应用）。",
        parameters={
            "type": "object",
            "properties": {
                "index": {"type": "integer", "description": "摄像头索引（留空使用 media.camera_index 默认 0）"},
                "width": {"type": "integer", "description": "期望宽度（默认 1280）"},
                "height": {"type": "integer", "description": "期望高度（默认 720）"},
                "warmup_frames": {"type": "integer", "description": "预热丢弃帧数以等自动曝光稳定（默认 2）"},
                "quality": {"type": "integer", "description": "JPEG 质量 30..95（默认 82）"},
                "max_size": {"type": "integer", "description": "输出长边上限（默认 1280）"},
            },
        },
        handler=lambda args, ctx: ctx.camera_snap(
            index=int(args["index"]) if args.get("index") is not None else None,
            width=int(args["width"]) if args.get("width") is not None else None,
            height=int(args["height"]) if args.get("height") is not None else None,
            warmup_frames=int(args.get("warmup_frames") or 2),
            quality=int(args.get("quality") or 82),
            max_size=int(args.get("max_size") or 1280),
        ),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="audio_devices",
        description="列出本机 Windows 音频输出设备（扬声器、耳机、Voicemeeter 虚拟通道等），供 speak / play_audio 指定发声出口。",
        parameters={"type": "object", "properties": {}},
        handler=lambda _args, ctx: ctx.audio_devices(),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="speak",
        description=(
            "调用配置的 TTS 引擎（HachiMic / GPT-SoVITS v2 / OpenAI-compat / Windows SAPI）合成语音并通过指定扬声器播放。"
            "默认 wait=false 走后台分句流式合成与无缝播放（秒返不阻塞屏幕卡片，支持随时打断取消）；口播建议简洁自然 1~2 句，长细节留在 draw_overlay。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "要朗读的文字"},
                "device": {"type": "string", "description": "音频输出设备名关键字或编号（如 '扬声器1' / 'Voicemeeter Input'；留空走默认）"},
                "volume": {"type": "number", "description": "软件音量增益 0.0..2.0（默认 1.0）"},
                "backend": {"type": "string", "enum": ["gpt_sovits_v2", "hachimic", "openai_compat", "sapi", "auto"], "description": "可选覆盖 TTS 后端"},
                "voice": {"type": "string", "description": "可选音色名（openai_compat / sapi）"},
                "ref_audio_path": {"type": "string", "description": "可选覆盖 GPT-SoVITS 参考音频路径"},
                "prompt_text": {"type": "string", "description": "可选覆盖 GPT-SoVITS 参考文本"},
                "speed": {"type": "number", "description": "语速倍率（如 1.0）"},
                "text_lang": {"type": "string", "description": "合成语种（默认 zh）"},
                "prompt_lang": {"type": "string", "description": "参考文本语种（默认 zh）"},
                "wait": {"type": "boolean", "description": "true=播完再返回，false=后台异步播放（默认 false）"},
                "save_path": {"type": "string", "description": "可选同时保存合成的 WAV 文件路径"},
                "play": {"type": "boolean", "description": "是否立即播放（默认 true；false 则仅合成落盘）"},
            },
            "required": ["text"],
        },
        handler=lambda args, ctx: ctx.speak(
            text=str(args.get("text") or ""),
            device=str(args.get("device") or ""),
            volume=(
                float(args["volume"])
                if args.get("volume") is not None
                else float(
                    ((getattr(ctx, "cfg", None) or {}).get("tts") or {}).get("default_volume", 1.0)
                    if isinstance(getattr(ctx, "cfg", None), dict)
                    else 1.0
                )
            ),
            backend=str(args.get("backend") or ""),
            voice=str(args.get("voice") or ""),
            ref_audio_path=str(args.get("ref_audio_path") or ""),
            prompt_text=str(args.get("prompt_text") or ""),
            speed=float(args["speed"]) if args.get("speed") is not None else None,
            text_lang=str(args.get("text_lang") or ""),
            prompt_lang=str(args.get("prompt_lang") or ""),
            wait=bool(args.get("wait", False)),
            save_path=str(args.get("save_path") or ""),
            play=bool(args.get("play", True)),
        ),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="play_audio",
        description="向本机扬声器或指定音频设备播放本地 WAV 文件或 base64 WAV（支持 volume 调节，或传 stop=true 立即打断当前播放）。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "本地 WAV 文件路径"},
                "wav_b64": {"type": "string", "description": "base64 编码的 WAV 字节"},
                "device": {"type": "string", "description": "音频输出设备名关键字或编号（留空走默认）"},
                "volume": {"type": "number", "description": "软件音量增益 0.0..2.0（默认 1.0）"},
                "wait": {"type": "boolean", "description": "是否等待播完（默认 false）"},
                "stop": {"type": "boolean", "description": "true 时立即停止当前正在播放的语音"},
            },
        },
        handler=lambda args, ctx: ctx.play_audio(
            path=str(args.get("path") or ""),
            wav_b64=str(args.get("wav_b64") or ""),
            device=str(args.get("device") or ""),
            volume=(
                float(args["volume"])
                if args.get("volume") is not None
                else float(
                    ((getattr(ctx, "cfg", None) or {}).get("tts") or {}).get("default_volume", 1.0)
                    if isinstance(getattr(ctx, "cfg", None), dict)
                    else 1.0
                )
            ),
            wait=bool(args.get("wait", False)),
            stop=bool(args.get("stop", False)),
        ),
        plugin_id="desktop_tools",
    )

    host.register_tool(
        name="audio_inputs",
        description="列出本机 Windows 麦克风/音频输入设备（及系统声音回环缓冲是否就绪），供 listen 选用。",
        parameters={"type": "object", "properties": {}},
        handler=lambda _args, ctx: ctx.audio_inputs(),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="audio_config",
        description=(
            "交互式查看、探测、试音并热切换 Skyboard 的音频输入/输出/系统回环路由（支持 Voicemeeter / 多麦克风 / 多扬声器复杂环境）。"
            "action='status' 返回当前生效配置与全部可用输出/输入/回环设备列表；"
            "action='probe_inputs' 批量短采候选麦克风 RMS 音量帮用户找出真正有声的通道；"
            "action='test_output' 向指定扬声器/耳机播放短试音（TTS 不可用或 tone_only=true 时自动放柔和提示音）；"
            "action='set' 热切换 output_device / output_volume / input_device / voice_input_device / loopback_device 并可选写回 skyboard.toml。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "set", "probe_inputs", "test_output"],
                    "description": "操作类型：status(默认查询) | set(热切换并保存) | probe_inputs(批量探麦克风电平) | test_output(向指定出口试音)",
                },
                "output_device": {
                    "type": "string",
                    "description": "action=set 时设置默认输出设备（扬声器/耳机/Voicemeeter 关键字或编号；传 'default' 恢复系统默认）",
                },
                "output_volume": {
                    "type": "number",
                    "description": "action=set 时设置默认输出软件音量增益 0.0..2.0",
                },
                "input_device": {
                    "type": "string",
                    "description": "action=set 时设置默认麦克风输入设备（同时供 listen 与未单独指定时的语音监听；传 'default' 恢复系统默认）",
                },
                "voice_input_device": {
                    "type": "string",
                    "description": "action=set 时单独覆盖常驻语音/唤醒麦克风（留空或 'default' 则继承 input_device）",
                },
                "loopback_device": {
                    "type": "string",
                    "description": "action=set 时设置系统声音回环采集出口（WASAPI render 关键字或编号；传 'default' 恢复系统默认）",
                },
                "persist": {
                    "type": "boolean",
                    "description": "action=set 时是否持久化写入 skyboard.toml（默认 true）",
                },
                "devices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "action=probe_inputs 时指定要探测的候选输入设备列表（编号或关键字）",
                },
                "query": {
                    "type": "string",
                    "description": "action=probe_inputs 时按关键字筛选候选麦克风（如 'Voicemeeter' / 'Blue'）",
                },
                "duration_sec": {
                    "type": "number",
                    "description": "action=probe_inputs 时每个通道探测秒数（0.3..2.0，默认 0.6）",
                },
                "max_devices": {
                    "type": "integer",
                    "description": "action=probe_inputs 时最多探测设备数（默认 8）",
                },
                "device": {
                    "type": "string",
                    "description": "action=test_output 时目标输出设备名关键字或编号（留空测当前默认输出）",
                },
                "volume": {
                    "type": "number",
                    "description": "action=test_output 时试音音量 0.0..2.0",
                },
                "text": {
                    "type": "string",
                    "description": "action=test_output 时试音播报文字（默认短提示语）",
                },
                "tone_only": {
                    "type": "boolean",
                    "description": "action=test_output 时 true=直接播柔和双音提示音（免等 TTS，秒测通道）",
                },
            },
        },
        handler=lambda args, ctx: ctx.audio_config(
            action=str(args.get("action") or "status"),
            output_device=args.get("output_device"),
            output_volume=float(args["output_volume"]) if args.get("output_volume") is not None else None,
            input_device=args.get("input_device"),
            voice_input_device=args.get("voice_input_device"),
            loopback_device=args.get("loopback_device"),
            persist=bool(args.get("persist", True)),
            devices=args.get("devices"),
            query=str(args.get("query") or ""),
            duration_sec=float(args["duration_sec"]) if args.get("duration_sec") is not None else 0.6,
            max_devices=int(args["max_devices"]) if args.get("max_devices") is not None else 8,
            device=str(args.get("device") or ""),
            volume=(
                float(args["volume"])
                if args.get("volume") is not None
                else float(
                    ((getattr(ctx, "cfg", None) or {}).get("tts") or {}).get("default_volume", 1.0)
                    if isinstance(getattr(ctx, "cfg", None), dict)
                    else 1.0
                )
            ),
            text=str(args.get("text") or ""),
            tone_only=bool(args.get("tone_only", False)),
        ),
        plugin_id="desktop_tools",
        hidden=True,
    )

    host.register_tool(
        name="listen",
        description=(
            "录制麦克风（支持 VAD 说完停顿自动收麦，不长驻占用）或事后截取最近 N 秒电脑系统声音回环（如腾讯会议里别人刚说的话），"
            "并可选调用配置的 ASR（HachiMic SenseVoice / OpenAI-compat Whisper）直接转写为文字。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": ["mic", "loopback"], "description": "mic=麦克风录音；loopback=事后截取最近 N 秒系统播放声音"},
                "device": {"type": "string", "description": "仅 mic 有效：麦克风设备名关键字或编号（如 'Blue Snowball' / 'Voicemeeter Out'；留空走默认）"},
                "seconds": {"type": "number", "description": "mic 为最长录音秒数（默认 6）；loopback 为回溯秒数（0.5..30，默认 6）"},
                "vad_silence_sec": {"type": "number", "description": "仅 mic 有效：说完后静音多少秒自动停录（0=禁用 VAD，默认 1.2）"},
                "vad_threshold": {"type": "number", "description": "仅 mic 有效：人声触发 RMS 阈值（默认 0.012）"},
                "sample_rate": {"type": "integer", "description": "目标采样率（默认 16000）"},
                "transcribe": {"type": "boolean", "description": "是否调用 ASR 转写文字（默认 true）"},
                "asr_backend": {"type": "string", "enum": ["hachimic", "openai_compat", "auto"], "description": "可选覆盖 ASR 后端"},
                "language": {"type": "string", "description": "可选提示语种（默认 zh）"},
                "return_wav_b64": {"type": "boolean", "description": "是否在结果中附带 base64 WAV（默认 false）"},
                "save_path": {"type": "string", "description": "可选保存录制的 WAV 路径（仅 direct_tools='all' 允许）"},
                "stop": {"type": "boolean", "description": "true 时立即中止当前正在进行的麦克风录音"},
            },
        },
        handler=lambda args, ctx: ctx.listen(
            source=str(args.get("source") or "mic"),
            device=str(args.get("device") or ""),
            seconds=float(args["seconds"]) if args.get("seconds") is not None else 6.0,
            vad_silence_sec=float(args["vad_silence_sec"]) if args.get("vad_silence_sec") is not None else 1.2,
            vad_threshold=float(args["vad_threshold"]) if args.get("vad_threshold") is not None else 0.012,
            sample_rate=int(args["sample_rate"]) if args.get("sample_rate") is not None else 16000,
            transcribe=bool(args.get("transcribe", True)),
            asr_backend=str(args.get("asr_backend") or ""),
            language=str(args.get("language") or ""),
            return_wav_b64=bool(args.get("return_wav_b64", False)),
            save_path=str(args.get("save_path") or ""),
            stop=bool(args.get("stop", False)),
        ),
        plugin_id="desktop_tools",
    )
