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
            "更新屏幕顶部安全区的文字提示卡片（可选自动复制文本到剪贴板），并在需要指路时绘制画圈/亮框/箭头/气泡指引。"
            "注意：普通聊天、问答、解释、确认进度时不要画框，annotations 留空 [] 或省略即可；仅当明确要指明屏幕具体控件位置时才填 annotations。"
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
                    "description": "可选屏幕标注。普通对话/问答/解释必须留空 []！只有需要指出具体按钮/区域位置时才填写。",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["circle", "box", "arrow", "callout"]},
                            "center": {"type": "array", "items": {"type": "integer"}},
                            "radius": {"type": "integer"},
                            "box": {"type": "array", "items": {"type": "integer"}},
                            "from": {"type": "array", "items": {"type": "integer"}},
                            "to": {"type": "array", "items": {"type": "integer"}},
                            "pos": {"type": "array", "items": {"type": "integer"}},
                            "label": {"type": "string"},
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
        description="通过剪贴板向当前焦点输入框粘贴文本（可选回车）。",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}, "enter": {"type": "boolean"}},
            "required": ["text"],
        },
        handler=lambda args, ctx: ctx.cua_type(str(args.get("text") or ""), bool(args.get("enter", False))),
        plugin_id="desktop_tools",
        modifies_desktop=True,
    )

    host.register_tool(
        name="cua_key",
        description="发送按键或快捷键组合（如 enter/escape/tab/r/f5 + ctrl/alt/shift/win）。",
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
        name="watch_ambient",
        description="把当前屏幕上重复闪烁的背景动画/进度条/视频动态记入常态基线，避免收集流误触发。",
        parameters={"type": "object", "properties": {}},
        handler=lambda _args, ctx: ctx.watch_ambient(),
        plugin_id="desktop_tools",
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
        name="wait_screen",
        description=(
            "挂起非阻塞收集流哨兵：支持等待特定字样出现(text='完成')或消失(text='加载中', gone=true，带双帧防抖与第0拍预检)、"
            "等待画面变化(change)、停稳(settle)、或窗口标题出现关键字(window)。绝不死等轮询！"
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["change", "settle", "window", "text"], "description": "等待条件（传了 text 时自动按 text 模式）"},
                "text": {"type": "string", "description": "要等待出现或消失的文字（离线 WinRT 中英文 OCR，支持模糊匹配）"},
                "gone": {"type": "boolean", "description": "仅 text 模式有效：false=等出现(默认)，true=等消失（连续2拍确认防闪烁）"},
                "region": {"type": "array", "items": {"type": "integer"}, "description": "可选 [x1,y1,x2,y2] 0..1000 限定检测区域；留空时优先复用当前 watch_focus 焦点范围"},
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
            timeout_sec=float(args.get("timeout_sec") or 30.0),
        ),
        plugin_id="desktop_tools",
    )
