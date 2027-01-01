# -*- coding: utf-8 -*-
"""
On-demand localhost Unified Spatial Workspace & Schema Configuration UI (`/ui`).

Zero resident overhead: starts an ephemeral `127.0.0.1` HTTP server only when the user
runs `/ui`, opens it in the default browser, and shuts down cleanly after idle timeout.

Spatial architecture (`ui-craft` L0 / L1 / L2):
  - L0 (Direct, 1-step): Model switcher, inline Hotkey keycaps, Audio I/O routing with
    1-click test/probe, and ONE unified left-to-right Visual + Audio Attention Flow.
  - L1 (Contextual, 2-step): Click any block, provider, or voiceprint indicator to open
    a light contextual inspector; click blank space or press Esc to dismiss.
  - L2 (Kitchen Drawer, 3-step): All low-frequency Schema settings, live voice waterfall
    telemetry, and raw `skyboard.toml` editor tucked into a single right slide-over drawer
    (0 footprint when closed).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
import tomllib
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from skyboard.config import (
    load_config,
    load_merged_schema,
    redacted_config,
    resolve_api_key,
    save_config,
    validate_config,
)

_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Skyboard</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #080c14;
    --surface: #0f1623;
    --surface-2: #151e2f;
    --line: rgba(148, 163, 184, 0.16);
    --line-strong: rgba(148, 163, 184, 0.30);
    --text: #e6edf7;
    --muted: #8496ae;
    --cyan: #22d3ee;
    --cyan-soft: rgba(34, 211, 238, 0.12);
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.12);
    --rose: #f87171;
    --rose-soft: rgba(248, 113, 113, 0.12);
    --ok: #34d399;
    --ok-soft: rgba(52, 211, 153, 0.12);
  }
  * { box-sizing: border-box; scrollbar-width: thin; scrollbar-color: rgba(148,163,184,0.24) transparent; }
  *::-webkit-scrollbar { width: 7px; height: 7px; }
  *::-webkit-scrollbar-track { background: transparent; }
  *::-webkit-scrollbar-thumb { background: rgba(148,163,184,0.24); border-radius: 99px; }
  *::-webkit-scrollbar-thumb:hover { background: rgba(148,163,184,0.40); }
  html, body { height: 100%; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 13.5px/1.5 "Segoe UI", "Microsoft YaHei UI", "PingFang SC", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  button, input, select, textarea { font: inherit; color: inherit; }

  /* Top bar — single calm line */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 54px;
    padding: 0 28px;
    background: rgba(8, 12, 20, 0.88);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--line);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 650;
    font-size: 15px;
    letter-spacing: 0.2px;
  }
  .brand-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--ok);
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.55);
  }
  .brand-model {
    font-weight: 400;
    font-size: 12.5px;
    color: var(--muted);
    margin-left: 4px;
  }
  .top-actions { display: flex; align-items: center; gap: 10px; }

  .btn {
    border: 1px solid var(--line);
    background: transparent;
    color: var(--text);
    padding: 6px 13px;
    border-radius: 7px;
    cursor: pointer;
    font-size: 13px;
    transition: border-color .15s, background .15s, color .15s;
  }
  .btn:hover { border-color: var(--line-strong); background: rgba(255,255,255,0.03); }
  .btn.primary {
    background: #0e7490;
    border-color: rgba(34, 211, 238, 0.5);
    color: #ecfeff;
    font-weight: 600;
  }
  .btn.primary:hover { background: #0891b2; }
  .btn.accent {
    background: rgba(34, 211, 238, 0.10);
    border-color: rgba(34, 211, 238, 0.42);
    color: #cffafe;
    font-weight: 500;
  }
  .btn.accent:hover { background: rgba(34, 211, 238, 0.18); border-color: var(--cyan); }
  .btn.save-btn {
    border-color: var(--line);
    color: var(--muted);
  }
  .btn.save-btn.dirty {
    background: #0e7490;
    border-color: var(--cyan);
    color: #ecfeff;
    font-weight: 600;
    box-shadow: 0 0 16px rgba(34, 211, 238, 0.22);
  }
  .btn.save-btn.dirty:hover { background: #0891b2; }
  .btn.ghost { border-color: transparent; color: var(--muted); }
  .btn.ghost:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  .btn.sm { padding: 4px 10px; font-size: 12px; }
  .btn.danger { color: #fca5a5; border-color: rgba(248, 113, 113, 0.35); }
  .btn.danger:hover { background: var(--rose-soft); border-color: var(--rose); }

  /* Main L0 Workspace — one continuous calm surface */
  .canvas {
    max-width: 1120px;
    margin: 0 auto;
    padding: 26px 28px 80px;
  }

  /* L0 Row 1: Essential Controls Strip (Model · Hotkeys · Audio) */
  .controls-strip {
    display: grid;
    grid-template-columns: minmax(205px, 0.85fr) minmax(335px, 1.38fr) minmax(285px, 1.12fr);
    gap: 0;
    border-bottom: 1px solid var(--line);
    padding-bottom: 24px;
    margin-bottom: 28px;
  }
  .ctrl-col {
    padding: 0 22px;
    border-left: 1px solid var(--line);
    display: flex;
    flex-direction: column;
    gap: 11px;
  }
  .ctrl-col:first-child { padding-left: 0; border-left: 0; }
  .ctrl-col:last-child { padding-right: 0; }
  .col-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.4px;
    color: var(--muted);
    text-transform: uppercase;
  }
  .link-btn {
    border: 0;
    background: transparent;
    color: var(--cyan);
    font-size: 12px;
    cursor: pointer;
    padding: 0;
  }
  .link-btn:hover { text-decoration: underline; }

  select, input[type="text"], input[type="password"], input[type="number"], textarea {
    width: 100%;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
    outline: none;
    transition: border-color .15s;
  }
  select:focus, input:focus, textarea:focus { border-color: var(--cyan); }

  .model-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }
  .status-dot {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
  }
  .status-dot::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
  }
  .status-dot.ok { color: var(--ok); }
  .status-dot.miss { color: var(--rose); }
  .status-btn {
    border: 0;
    background: transparent;
    padding: 0;
    cursor: pointer;
  }
  .status-btn:hover { text-decoration: underline; }

  /* Inline Hotkey Keycaps */
  .hk-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 7px;
  }
  .hk-item {
    display: flex;
    flex-direction: column;
    gap: 4px;
    text-align: left;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 7px 9px;
    cursor: pointer;
    transition: border-color .15s, background .15s;
  }
  .hk-item:hover { border-color: var(--line-strong); }
  .hk-item.recording {
    border-color: var(--amber);
    background: var(--amber-soft);
  }
  .hk-name { font-size: 11px; color: var(--muted); }
  .hk-key {
    font-family: ui-monospace, Consolas, monospace;
    font-size: 11.5px;
    letter-spacing: -0.2px;
    color: var(--text);
    white-space: nowrap;
  }
  .hk-item.recording .hk-key { color: var(--amber); }

  /* Audio Channel Inline Rows */
  .audio-rows { display: flex; flex-direction: column; gap: 8px; }
  .audio-row {
    display: grid;
    grid-template-columns: 44px 1fr auto;
    align-items: center;
    gap: 8px;
  }
  .audio-lbl { font-size: 12px; color: var(--muted); }
  .seg {
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 2px;
    gap: 2px;
  }
  .seg button {
    border: 0;
    background: transparent;
    color: var(--muted);
    padding: 3px 9px;
    border-radius: 4px;
    font-size: 12px;
    cursor: pointer;
  }
  .seg button.active {
    background: var(--surface-2);
    color: var(--text);
    font-weight: 600;
  }

  /* L0 Row 2: Unified Visual + Audio Attention Flow (Left -> Right Spatial Causal Language) */
  .flow-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 18px;
    flex-wrap: wrap;
  }
  .flow-title-wrap { display: flex; align-items: baseline; gap: 12px; }
  .flow-title { font-size: 15px; font-weight: 650; }
  .flow-legend {
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 11.5px;
    color: var(--muted);
  }
  .lg-item { display: inline-flex; align-items: center; gap: 5px; }
  .lg-line { width: 12px; height: 2px; border-radius: 1px; }
  .lg-gate { width: 3px; height: 11px; border-radius: 2px; }

  .flow-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .vp-trigger {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid var(--line);
    background: var(--surface);
    padding: 5px 11px;
    border-radius: 7px;
    font-size: 12px;
    cursor: pointer;
    transition: border-color .15s;
  }
  .vp-trigger:hover { border-color: var(--cyan); }
  .vp-dots { display: inline-flex; gap: 3px; }
  .vp-dot { width: 6px; height: 6px; border-radius: 50%; background: rgba(148,163,184,0.28); }
  .vp-dot.on { background: var(--ok); }

  .rails {
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .rail-wrap {
    display: grid;
    grid-template-columns: 92px 1fr auto;
    align-items: center;
    gap: 0;
    min-height: 68px;
  }
  .rail-source {
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding-right: 14px;
  }
  .rail-name { font-size: 13px; font-weight: 600; }
  .rail-sub { font-size: 11.5px; color: var(--muted); }

  /* Horizontal Causal Bus */
  .rail-bus {
    position: relative;
    display: flex;
    align-items: center;
    gap: 0;
    overflow-x: auto;
    scrollbar-width: none;
    padding: 8px 4px;
  }
  .rail-bus::-webkit-scrollbar { display: none; }

  .wire {
    flex: 0 0 22px;
    height: 1.5px;
    background: rgba(148, 163, 184, 0.28);
  }
  .wire.live { background: rgba(34, 211, 238, 0.45); }
  .wire.tail { flex: 1 1 28px; min-width: 24px; }

  /* Block Nodes — height unified (44px) for zero negative information */
  .blk {
    position: relative;
    flex: 0 0 auto;
    height: 44px;
    min-width: 118px;
    max-width: 200px;
    padding: 0 13px;
    border-radius: 6px;
    background: var(--surface);
    border: 1px solid var(--line);
    display: flex;
    flex-direction: column;
    justify-content: center;
    text-align: left;
    cursor: pointer;
    transition: border-color .15s, background .15s, opacity .15s;
  }
  .blk:hover { border-color: var(--line-strong); background: var(--surface-2); }
  .blk.selected { border-color: var(--cyan); box-shadow: 0 0 0 1px var(--cyan); }
  .blk.disabled { opacity: 0.72; border-left-color: rgba(148, 163, 184, 0.35); background: rgba(15, 22, 35, 0.55); }

  /* Semantic polarity visual grammar */
  .blk.pol-reinforce { border-left: 3px solid var(--cyan); }
  .blk.pol-modulate { border-left: 3px solid var(--amber); }
  .blk.pol-suppress {
    border-left: 4px solid var(--rose);
    background: rgba(248, 113, 113, 0.05);
  }
  /* Dynamic overlay blocks (temporary agent overlays) use dashed border */
  .blk.overlay { border-style: dashed; border-left-style: solid; }

  .blk-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .blk-title {
    font-size: 12.5px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .blk-ttl {
    font-family: ui-monospace, Consolas, monospace;
    font-size: 10.5px;
    color: var(--amber);
    flex-shrink: 0;
  }
  .blk-val {
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .rail-preset {
    padding-left: 14px;
    width: 148px;
  }
  .rail-preset select {
    padding: 5px 8px;
    font-size: 12px;
    color: var(--muted);
  }

  .rail-empty {
    font-size: 12px;
    color: var(--muted);
    padding: 0 12px;
  }

  /* L1 Contextual Inspector — appears only when a block / provider / voiceprint is clicked */
  .l1-wrap {
    margin-top: 20px;
    border-top: 1px solid var(--line);
    padding-top: 18px;
    display: none;
  }
  .l1-wrap.open { display: block; }
  .l1-panel {
    background: var(--surface);
    border: 1px solid var(--line-strong);
    border-top: 2px solid rgba(34, 211, 238, 0.55);
    border-radius: 9px;
    padding: 16px 20px;
    max-width: 580px;
  }
  .l1-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
  }
  .l1-title { font-size: 14px; font-weight: 650; }
  .l1-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  .l1-field label {
    display: block;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .l1-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px solid var(--line);
  }

  /* L2 Kitchen Drawer (slide-over from right, 0 footprint when closed) */
  .drawer-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(2, 6, 14, 0.55);
    z-index: 40;
    display: none;
  }
  .drawer-backdrop.open { display: block; }
  .drawer {
    position: fixed;
    top: 0;
    right: 0;
    bottom: 0;
    width: min(560px, 94vw);
    background: #0c1220;
    border-left: 1px solid var(--line-strong);
    z-index: 50;
    display: flex;
    flex-direction: column;
    transform: translateX(100%);
    transition: transform .2s ease;
  }
  .drawer.open { transform: translateX(0); }
  .drawer-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 20px;
    border-bottom: 1px solid var(--line);
  }
  .drawer-body {
    flex: 1;
    overflow-y: auto;
    padding: 16px 20px 32px;
  }
  .schema-group { margin-bottom: 20px; }
  .schema-group-title {
    font-size: 12px;
    font-weight: 650;
    color: var(--cyan);
    margin-bottom: 8px;
    letter-spacing: 0.3px;
  }
  .schema-row {
    display: grid;
    grid-template-columns: 0.95fr 1.15fr;
    gap: 12px;
    align-items: center;
    padding: 9px 0;
    border-top: 1px solid var(--line);
  }
  .schema-lbl { font-size: 12.5px; }
  .schema-key { font-family: ui-monospace, Consolas, monospace; font-size: 10.5px; color: #5b6e87; }
  textarea.toml {
    min-height: 460px;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 12.5px;
    line-height: 1.5;
  }

  .stat-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-top: 1px solid var(--line);
    font-size: 12.5px;
  }
  .stat-row:first-child { border-top: 0; }
  .mono { font-family: ui-monospace, Consolas, monospace; }

  .toast {
    position: fixed;
    right: 24px;
    bottom: 24px;
    padding: 9px 15px;
    border-radius: 7px;
    background: var(--surface-2);
    border: 1px solid var(--cyan);
    color: var(--text);
    box-shadow: 0 10px 28px rgba(0,0,0,0.45);
    opacity: 0;
    transform: translateY(6px);
    transition: opacity .18s, transform .18s;
    pointer-events: none;
    z-index: 60;
    font-size: 13px;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
  .toast.err { border-color: var(--rose); color: #fecaca; }

  @media (max-width: 900px) {
    .controls-strip { grid-template-columns: 1fr; gap: 18px; }
    .ctrl-col { padding: 14px 0 0; border-left: 0; border-top: 1px solid var(--line); }
    .ctrl-col:first-child { padding-top: 0; border-top: 0; }
    .rail-wrap { grid-template-columns: 1fr; gap: 8px; }
    .rail-preset { padding-left: 0; width: 100%; }
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-dot"></span>
      <span>Skyboard</span>
      <span class="brand-model" id="brandModel">加载中...</span>
    </div>
    <div class="top-actions">
      <button class="btn save-btn" id="saveBtn" onclick="saveConfig()">已同步</button>
      <button class="btn ghost" onclick="openDrawer('schema')">高级设置</button>
    </div>
  </header>

  <main class="canvas" id="mainCanvas">
    <!-- L0 Row 1: Essential Controls -->
    <section class="controls-strip" onclick="event.stopPropagation()">
      <!-- Model -->
      <div class="ctrl-col">
        <div class="col-head">
          <span>模型</span>
          <button class="link-btn" onclick="openL1('providers')">管理模型与密钥</button>
        </div>
        <select id="modelSelect" onchange="onModelChange(this.value)"></select>
        <div class="model-meta">
          <button class="status-btn status-dot ok" id="modelKeyState" onclick="openL1('providers')">就绪</button>
        </div>
      </div>

      <!-- Hotkeys -->
      <div class="ctrl-col">
        <div class="col-head">
          <span>快捷键</span>
          <span style="font-size:11px;font-weight:400">点击键帽直接录入</span>
        </div>
        <div class="hk-grid" id="hkGrid"></div>
      </div>

      <!-- Audio Channels -->
      <div class="ctrl-col">
        <div class="col-head">
          <span>AI 播报</span>
          <div class="seg" id="speakModeSeg"></div>
        </div>
        <div class="audio-rows">
          <div class="audio-row">
            <span class="audio-lbl">扬声器</span>
            <select id="audioOutSelect" onchange="onAudioRouteChange('output_device', this.value)"></select>
            <button class="btn sm" onclick="testAudioOutput()">试音</button>
          </div>
          <div class="audio-row">
            <span class="audio-lbl">麦克风</span>
            <select id="audioInSelect" onchange="onAudioRouteChange('input_device', this.value)"></select>
            <button class="btn sm" onclick="probeAudioInputs()">测麦</button>
          </div>
        </div>
      </div>
    </section>

    <!-- L0 Row 2: Unified Visual + Audio Attention Flow -->
    <section>
      <div class="flow-header" onclick="event.stopPropagation()">
        <div class="flow-title-wrap">
          <span class="flow-title">注意力流</span>
          <div class="flow-legend">
            <span class="lg-item"><span class="lg-gate" style="background:var(--cyan)"></span>触发</span>
            <span class="lg-item"><span class="lg-gate" style="background:var(--rose)"></span>拦截</span>
            <span class="lg-item"><span class="lg-gate" style="background:var(--amber)"></span>调节</span>
          </div>
        </div>
        <div class="flow-actions">
          <button class="vp-trigger" id="vpTrigger" onclick="openL1('voiceprint')">
            <span>声纹</span>
            <span class="vp-dots" id="vpDots"></span>
            <span id="vpLabel" style="color:var(--muted)">未录入</span>
          </button>
          <button class="btn sm" onclick="openL1('add_block')">+ 添加积木</button>
        </div>
      </div>

      <div class="rails" id="attentionRails"></div>
    </section>

    <!-- L1 Contextual Inspector -->
    <section class="l1-wrap" id="l1Wrap" onclick="event.stopPropagation()">
      <div class="l1-panel" id="l1Panel"></div>
    </section>
  </main>

  <!-- L2 Unified Kitchen Drawer -->
  <div class="drawer-backdrop" id="drawerBackdrop" onclick="closeDrawer()"></div>
  <aside class="drawer" id="kitchenDrawer">
    <div class="drawer-head">
      <div class="seg" id="drawerSeg">
        <button data-tab="schema" class="active" onclick="switchDrawerTab('schema')">全部参数</button>
        <button data-tab="telemetry" onclick="switchDrawerTab('telemetry')">语音遥测</button>
        <button data-tab="raw" onclick="switchDrawerTab('raw')">TOML 源码</button>
      </div>
      <button class="btn ghost sm" onclick="closeDrawer()">关闭</button>
    </div>
    <div class="drawer-body" id="drawerBody"></div>
  </aside>

  <div class="toast" id="toast"></div>

<script>
const TOKEN = __TOKEN_JSON__;
let STATE = null;
let ATTN = null;
let AUDIO = null;
let VSTATS = null;
let DIRTY = false;
let PENDING_KEYS = {};
let L1_CTX = null;      // { type: 'block'|'add_block'|'providers'|'voiceprint', ... }
let DRAWER_TAB = "schema";
let RECORDING_KEY = null;

const HOTKEY_SLOTS = [
  { key: "hotkey.summon", label: "召唤" },
  { key: "hotkey.voice", label: "语音" },
  { key: "hotkey.panic", label: "清屏" },
];

const BLOCK_LABELS = {
  // Visual
  attention_boost: "注视增敏",
  heartbeat: "定时唤醒",
  total_change: "区域总变动",
  change_rate: "变动速率",
  suppress_region: "区域抑制",
  suppress_while_text: "文字抑制",
  text_appear: "文字出现",
  text_gone: "文字消失",
  // Audio
  audio_wake_word: "唤醒词",
  audio_voiceprint_gate: "声纹门控",
  audio_end_of_turn: "话毕停顿",
  audio_attention_boost: "追问增敏",
  audio_energy_spike: "音量触发",
  audio_suppress: "静音抑制",
};

const VIS_PRESETS = [
  ["", "视觉配方"],
  ["passive", "默认待机"],
  ["watchful", "积极观察"],
  ["gaming", "游戏伴随"],
  ["quiet", "极静模式"],
];

const AUD_PRESETS = [
  ["", "音频配方"],
  ["wake_default", "唤醒词默认"],
  ["wake_with_followup", "唤醒+连说"],
  ["dictation_relaxed", "长句宽松"],
  ["manual_only", "仅快捷键"],
];

const PROV_TEMPLATES = {
  deepseek: { type: "openai_compat", base_url: "https://api.deepseek.com", model: "deepseek-chat", api_key_env: "DEEPSEEK_API_KEY" },
  gemini: { type: "gemini", base_url: "https://generativelanguage.googleapis.com", model: "gemini-2.5-flash", api_key_env: "GEMINI_API_KEY", supports_audio: true },
  openai: { type: "openai_compat", base_url: "https://api.openai.com/v1", model: "gpt-4.1-mini", api_key_env: "OPENAI_API_KEY" },
  local: { type: "openai_compat", base_url: "http://127.0.0.1:11434/v1", model: "qwen2.5-vl", api_key_env: "" },
};

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function getDotted(obj, dotted) {
  return dotted.split(".").reduce((acc, k) => (acc && acc[k] !== undefined ? acc[k] : undefined), obj);
}

function setDotted(obj, dotted, val) {
  const parts = dotted.split(".");
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = val;
}

function markDirty() {
  DIRTY = true;
  const btn = document.getElementById("saveBtn");
  btn.classList.add("dirty");
  btn.textContent = "保存并热生效";
}

function toast(msg, isErr) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.className = "toast show" + (isErr ? " err" : "");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 3200);
}

async function api(path, opts) {
  const sep = path.includes("?") ? "&" : "?";
  const r = await fetch(path + sep + "token=" + encodeURIComponent(TOKEN), Object.assign({
    headers: { "Content-Type": "application/json" }
  }, opts || {}));
  const data = await r.json().catch(() => ({ ok: false, error: "Invalid JSON" }));
  if (!r.ok || data.ok === false) throw new Error(data.error || ("HTTP " + r.status));
  return data;
}

function formatHotkeyLabel(spec) {
  const s = String(spec || "").trim().toLowerCase();
  const map = {
    double_rctrl: "双击右Ctrl",
    double_lctrl: "双击左Ctrl",
    double_rshift: "双击右Shift",
    double_lshift: "双击左Shift",
    double_ralt: "双击右Alt",
    double_lalt: "双击左Alt",
    double_esc: "双击Esc",
    "ctrl+space": "Ctrl+Space",
    "rctrl+space": "右Ctrl+Space",
    "lctrl+space": "左Ctrl+Space",
  };
  return map[s] || (spec || "未设置");
}

function humanVadBackend(code) {
  const m = {
    silero_onnx: "神经语音检测",
    adaptive_rms: "自适应底噪",
    static_rms: "静态阈值",
  };
  return m[String(code || "").toLowerCase()] || (code ? String(code) : "按需待机");
}

function blockDisplayTitle(b) {
  const kind = String(b.kind || "");
  if (kind === "audio_wake_word") {
    if (b.action === "interrupt") return "打断词";
    if (b.action === "stop") return "收尾词";
    return "唤醒词";
  }
  return BLOCK_LABELS[kind] || b.name || kind;
}

function blockDisplayVal(b) {
  const kind = String(b.kind || "");
  if (kind === "audio_wake_word") return (b.phrases || []).join(" / ") || "无";
  if (kind === "audio_voiceprint_gate") return b.enabled ? `阈值 ${b.threshold ?? 0.58}` : "未开启";
  if (kind === "audio_end_of_turn") return `${b.silence_debounce_sec ?? 0.8}s 停顿`;
  if (kind === "audio_attention_boost") return b.allow_followup_without_wake ? `免唤醒 ${b.half_life_s ?? 12}s` : `增敏 ${b.gain ?? 1.6}x`;
  if (kind === "audio_suppress") return b.reason || "静默";
  if (kind === "audio_energy_spike") return `RMS ≥ ${b.min_rms ?? 0.025}`;
  if (kind === "attention_boost") return `${b.gain ?? 2}x · ${b.half_life_s ?? 15}s`;
  if (kind === "heartbeat") return `每 ${b.interval_s ?? 120}s`;
  if (kind === "total_change") return `变动 ≥ ${Math.round((b.threshold ?? 0.08) * 100)}%`;
  if (kind === "change_rate") return `速率 ${b.min_rate ?? 0.02}`;
  if (kind === "suppress_region") return b.max_rate ? `≤ ${b.max_rate}/s` : "静音区域";
  if (kind === "suppress_while_text" || kind === "text_appear" || kind === "text_gone") return b.pattern || "文字";
  return b.name || "";
}

function renderAll() {
  if (!STATE) return;
  const cfg = STATE.config || {};
  const provs = cfg.providers || {};
  const curProv = getDotted(cfg, "general.default_provider") || Object.keys(provs)[0] || "";
  const pObj = provs[curProv] || {};

  // Brand model
  document.getElementById("brandModel").textContent = curProv === "none" ? "仅直控" : `${curProv} · ${pObj.model || ""}`;

  // Model selector
  const mSel = document.getElementById("modelSelect");
  const pNames = Object.keys(provs);
  mSel.innerHTML = pNames.map(n =>
    `<option value="${esc(n)}" ${n === curProv ? "selected" : ""}>${esc(n)} (${esc(provs[n]?.model || "")})</option>`
  ).join("") + `<option value="none" ${curProv === "none" ? "selected" : ""}>none（仅直控，不调快脑）</option>`;

  const kInfo = (STATE.key_info || {})[curProv];
  const kEl = document.getElementById("modelKeyState");
  if (curProv === "none") {
    kEl.className = "status-btn status-dot ok";
    kEl.textContent = "直控模式";
  } else if (kInfo && kInfo.ready) {
    kEl.className = "status-btn status-dot ok";
    kEl.textContent = kInfo.masked || "密钥已就绪";
  } else {
    kEl.className = "status-btn status-dot miss";
    kEl.textContent = "未配置密钥 · 点击填写";
  }

  // Hotkeys
  const hkGrid = document.getElementById("hkGrid");
  hkGrid.innerHTML = HOTKEY_SLOTS.map(slot => {
    const val = getDotted(cfg, slot.key) || "";
    const isRec = RECORDING_KEY === slot.key;
    return `<button class="hk-item ${isRec ? "recording" : ""}" onclick="startRecordHotkey('${slot.key}')">
      <span class="hk-name">${esc(slot.label)}</span>
      <span class="hk-key">${isRec ? "请按键…" : esc(formatHotkeyLabel(val))}</span>
    </button>`;
  }).join("");

  // Speak mode segmented toggle
  const curSpeak = String(getDotted(cfg, "voice.speak_mode") || "auto").toLowerCase();
  const smLabels = [["auto", "自动"], ["always", "始终"], ["off", "静音"]];
  document.getElementById("speakModeSeg").innerHTML = smLabels.map(([v, lbl]) =>
    `<button class="${curSpeak === v ? "active" : ""}" onclick="setSpeakMode('${v}')">${lbl}</button>`
  ).join("");

  // Audio selects
  const outSel = document.getElementById("audioOutSelect");
  const inSel = document.getElementById("audioInSelect");
  const activeOut = String(getDotted(cfg, "tts.default_device") || "");
  const activeIn = String(getDotted(cfg, "voice.input_device") || getDotted(cfg, "asr.default_input_device") || "");
  const outputs = (AUDIO && AUDIO.outputs) || [];
  const inputs = (AUDIO && AUDIO.inputs) || [];
  const buildOpts = (list, cur) => {
    let html = `<option value="default" ${!cur || cur === "default" ? "selected" : ""}>系统默认</option>`;
    let matched = !cur || cur === "default";
    for (const d of list) {
      const nm = String(d.name || "");
      const sel = cur && (nm === cur || nm.toLowerCase().includes(cur.toLowerCase()));
      if (sel) matched = true;
      html += `<option value="${esc(nm)}" ${sel ? "selected" : ""}>${esc(nm)}</option>`;
    }
    if (!matched && cur) html += `<option value="${esc(cur)}" selected>${esc(cur)}</option>`;
    return html;
  };
  outSel.innerHTML = buildOpts(outputs, activeOut);
  inSel.innerHTML = buildOpts(inputs, activeIn);

  // Voiceprint indicator
  const audSt = (ATTN && ATTN.audio) || {};
  const vp = audSt.voiceprint || {};
  const sc = Number(vp.sample_count || 0);
  const recN = Number(vp.recommended_samples || 3);
  const vpDots = document.getElementById("vpDots");
  vpDots.innerHTML = Array.from({ length: recN }, (_, i) => `<span class="vp-dot ${i < sc ? "on" : ""}"></span>`).join("");
  document.getElementById("vpLabel").textContent = vp.ready
    ? (audSt.voiceprint_gate_enabled ? "已开启" : "已录入")
    : (sc > 0 ? `${sc}/${recN}` : "未录入");

  // Unified Attention Rails
  renderRails();

  // Refresh open L1 or L2
  if (L1_CTX) renderL1();
  if (document.getElementById("kitchenDrawer").classList.contains("open")) renderDrawer();
}

function renderRails() {
  const host = document.getElementById("attentionRails");
  const visData = (ATTN && ATTN.visual) || {};
  const audData = (ATTN && ATTN.audio) || {};

  const visBlocks = (visData.blocks || []).map(b => ({ ...b, _modality: "visual", _layer: "base" }));
  const audBase = (audData.blocks || []).map(b => ({ ...b, _modality: "audio", _layer: "base" }));
  const audOv = (audData.overlay_blocks || []).map(b => ({ ...b, _modality: "audio", _layer: "overlay" }));
  const audBlocks = [...audBase, ...audOv];

  const renderNode = (b, idx) => {
    const pol = String(b.polarity || "reinforce");
    const isSel = L1_CTX && L1_CTX.type === "block" && L1_CTX.modality === b._modality && L1_CTX.layer === b._layer && L1_CTX.name === b.name;
    const ttl = b.ttl_rem_s != null ? `<span class="blk-ttl">剩 ${b.ttl_rem_s}s</span>` : "";
    return `<div class="wire ${b.enabled !== false ? "live" : ""}"></div>
      <button class="blk pol-${esc(pol)} ${b._layer === "overlay" ? "overlay" : ""} ${b.enabled === false ? "disabled" : ""} ${isSel ? "selected" : ""}"
        onclick="event.stopPropagation(); openBlockL1('${esc(b._modality)}','${esc(b._layer)}','${esc(b.name)}')">
        <div class="blk-top">
          <span class="blk-title">${esc(blockDisplayTitle(b))}</span>
          ${ttl}
        </div>
        <div class="blk-val">${esc(blockDisplayVal(b))}</div>
      </button>`;
  };

  const visSub = visData.sensitivity ? `灵敏度 ${Number(visData.sensitivity).toFixed(1)}x` : "屏幕流";
  const audSub = audData.vad_backend ? humanVadBackend(audData.vad_backend) : (audData.stream_running ? "聆听中" : "按需待机");

  host.innerHTML = `
    <div class="rail-wrap">
      <div class="rail-source">
        <span class="rail-name">视觉</span>
        <span class="rail-sub">${esc(visSub)}</span>
      </div>
      <div class="rail-bus">
        ${visBlocks.length ? visBlocks.map(renderNode).join("") : `<span class="rail-empty">当前无视觉积木</span>`}
        <div class="wire tail"></div>
      </div>
      <div class="rail-preset" onclick="event.stopPropagation()">
        <select onchange="applyPreset('visual', this.value); this.value='';">
          ${VIS_PRESETS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}
        </select>
      </div>
    </div>
    <div class="rail-wrap">
      <div class="rail-source">
        <span class="rail-name">音频</span>
        <span class="rail-sub">${esc(audSub)}</span>
      </div>
      <div class="rail-bus">
        ${audBlocks.length ? audBlocks.map(renderNode).join("") : `<span class="rail-empty">当前无音频积木</span>`}
        <div class="wire tail"></div>
      </div>
      <div class="rail-preset" onclick="event.stopPropagation()">
        <select onchange="applyPreset('audio', this.value); this.value='';">
          ${AUD_PRESETS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}
        </select>
      </div>
    </div>
  `;
}

/* --- L1 Contextual Popovers --- */
function closeL1() {
  L1_CTX = null;
  document.getElementById("l1Wrap").classList.remove("open");
  renderRails();
}

function openL1(type) {
  L1_CTX = { type };
  document.getElementById("l1Wrap").classList.add("open");
  renderL1();
}

function openBlockL1(modality, layer, name) {
  L1_CTX = { type: "block", modality, layer, name };
  document.getElementById("l1Wrap").classList.add("open");
  renderRails();
  renderL1();
}

function findBlock(modality, layer, name) {
  if (!ATTN) return null;
  const list = modality === "visual"
    ? ((ATTN.visual || {}).blocks || [])
    : (layer === "overlay" ? ((ATTN.audio || {}).overlay_blocks || []) : ((ATTN.audio || {}).blocks || []));
  return list.find(b => b.name === name) || null;
}

function renderL1() {
  const panel = document.getElementById("l1Panel");
  if (!L1_CTX) return;

  if (L1_CTX.type === "block") {
    const b = findBlock(L1_CTX.modality, L1_CTX.layer, L1_CTX.name);
    if (!b) { closeL1(); return; }
    const kind = String(b.kind || "");
    let fieldsHtml = `
      <div class="l1-field">
        <label>启用状态</label>
        <select id="b_enabled">
          <option value="true" ${b.enabled !== false ? "selected" : ""}>开启</option>
          <option value="false" ${b.enabled === false ? "selected" : ""}>暂停</option>
        </select>
      </div>`;
    if (kind === "audio_wake_word") {
      fieldsHtml += `
        <div class="l1-field">
          <label>触发动作</label>
          <select id="b_action">
            <option value="wake" ${b.action === "wake" ? "selected" : ""}>唤醒聆听</option>
            <option value="interrupt" ${b.action === "interrupt" ? "selected" : ""}>立即打断</option>
            <option value="stop" ${b.action === "stop" ? "selected" : ""}>提前结束</option>
          </select>
        </div>
        <div class="l1-field" style="grid-column:span 2">
          <label>词表（逗号分隔）</label>
          <input type="text" id="b_phrases" value="${esc((b.phrases || []).join(", "))}" />
        </div>`;
    } else if (kind === "audio_end_of_turn") {
      fieldsHtml += `
        <div class="l1-field">
          <label>话毕停顿（秒）</label>
          <input type="number" step="0.05" min="0.25" max="5" id="b_debounce" value="${esc(b.silence_debounce_sec ?? 0.8)}" />
        </div>
        <div class="l1-field">
          <label>动态底噪</label>
          <select id="b_dyn">
            <option value="true" ${b.dynamic_vad !== false ? "selected" : ""}>自适应开启</option>
            <option value="false" ${b.dynamic_vad === false ? "selected" : ""}>静态阈值</option>
          </select>
        </div>`;
    } else if (kind === "audio_voiceprint_gate") {
      fieldsHtml += `
        <div class="l1-field">
          <label>声纹匹配阈值 (0.3..0.9)</label>
          <input type="number" step="0.02" min="0.3" max="0.9" id="b_vp_thr" value="${esc(b.threshold ?? 0.58)}" />
        </div>`;
    } else if (kind === "audio_attention_boost") {
      fieldsHtml += `
        <div class="l1-field">
          <label>追问窗口（秒）</label>
          <input type="number" step="1" min="2" max="60" id="b_hl" value="${esc(b.half_life_s ?? 12)}" />
        </div>
        <div class="l1-field">
          <label>免唤醒追问</label>
          <select id="b_followup">
            <option value="true" ${b.allow_followup_without_wake ? "selected" : ""}>允许</option>
            <option value="false" ${!b.allow_followup_without_wake ? "selected" : ""}>关闭</option>
          </select>
        </div>`;
    } else if (kind === "heartbeat") {
      fieldsHtml += `
        <div class="l1-field">
          <label>唤醒间隔（秒）</label>
          <input type="number" step="5" min="5" max="3600" id="b_interval" value="${esc(b.interval_s ?? 120)}" />
        </div>`;
    } else if (kind === "text_appear" || kind === "text_gone" || kind === "suppress_while_text") {
      fieldsHtml += `
        <div class="l1-field" style="grid-column:span 2">
          <label>目标文字</label>
          <input type="text" id="b_pattern" value="${esc(b.pattern || "")}" />
        </div>`;
    } else if (kind === "total_change") {
      fieldsHtml += `
        <div class="l1-field">
          <label>变动阈值 (0.01..0.8)</label>
          <input type="number" step="0.01" min="0.01" max="0.8" id="b_thr" value="${esc(b.threshold ?? 0.08)}" />
        </div>`;
    } else if (kind === "attention_boost") {
      fieldsHtml += `
        <div class="l1-field">
          <label>增敏倍数</label>
          <input type="number" step="0.1" min="1" max="5" id="b_gain" value="${esc(b.gain ?? 2.0)}" />
        </div>
        <div class="l1-field">
          <label>半衰期（秒）</label>
          <input type="number" step="1" min="2" max="120" id="b_hl" value="${esc(b.half_life_s ?? 15)}" />
        </div>`;
    }
    panel.innerHTML = `
      <div class="l1-head">
        <span class="l1-title">${esc(blockDisplayTitle(b))}</span>
        <button class="btn ghost sm" onclick="closeL1()">收起</button>
      </div>
      <div class="l1-grid">${fieldsHtml}</div>
      <div class="l1-foot">
        <button class="btn sm danger" onclick="removeCurrentBlock()">移除积木</button>
        <button class="btn accent sm" onclick="saveCurrentBlock()">立即应用</button>
      </div>`;
    return;
  }

  if (L1_CTX.type === "add_block") {
    panel.innerHTML = `
      <div class="l1-head">
        <span class="l1-title">添加注意力积木</span>
        <button class="btn ghost sm" onclick="closeL1()">收起</button>
      </div>
      <div class="l1-grid">
        <div class="l1-field">
          <label>类型</label>
          <select id="nb_kind" onchange="updateNewBlockHint()">
            <optgroup label="音频">
              <option value="audio_wake_word">唤醒 / 打断词</option>
              <option value="audio_suppress">临时静音抑制</option>
              <option value="audio_attention_boost">免唤醒追问窗口</option>
            </optgroup>
            <optgroup label="视觉">
              <option value="text_appear">屏幕文字出现</option>
              <option value="text_gone">屏幕文字消失</option>
              <option value="heartbeat">定时唤醒</option>
              <option value="total_change">画面总变动</option>
            </optgroup>
          </select>
        </div>
        <div class="l1-field">
          <label>层级</label>
          <select id="nb_layer">
            <option value="overlay">临时叠加（可设过期）</option>
            <option value="base">写入默认底盘</option>
          </select>
        </div>
        <div class="l1-field">
          <label id="nb_param_lbl">词表 / 文字 / 数值</label>
          <input type="text" id="nb_param" placeholder="如：停, 等等" />
        </div>
        <div class="l1-field">
          <label>过期时间（秒，留空常驻）</label>
          <input type="number" id="nb_ttl" placeholder="如：120" />
        </div>
      </div>
      <div class="l1-foot">
        <span></span>
        <button class="btn accent sm" onclick="submitNewBlock()">添加到流</button>
      </div>`;
    return;
  }

  if (L1_CTX.type === "voiceprint") {
    const audSt = (ATTN && ATTN.audio) || {};
    const vp = audSt.voiceprint || {};
    const sc = Number(vp.sample_count || 0);
    const recN = Number(vp.recommended_samples || 3);
    panel.innerHTML = `
      <div class="l1-head">
        <span class="l1-title">声纹识别（已录 ${sc} / ${recN} 遍）</span>
        <button class="btn ghost sm" onclick="closeL1()">收起</button>
      </div>
      <div style="font-size:12.5px;color:var(--muted);margin-bottom:14px">
        录入 3 遍你的声音后，将仅响应本人唤醒词，防止旁人或外放声音误触发。
      </div>
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
        <button class="btn primary sm" id="vpEnrollBtn" onclick="doVoiceprint('enroll')">录入一遍</button>
        <button class="btn sm" id="vpTestBtn" onclick="doVoiceprint('test')" ${sc === 0 ? "disabled" : ""}>测试匹配</button>
        <button class="btn sm danger" onclick="doVoiceprint('clear')" ${sc === 0 ? "disabled" : ""}>清空重录</button>
        <span id="vpMsg" style="font-size:12px;color:var(--cyan)"></span>
      </div>`;
    return;
  }

  if (L1_CTX.type === "providers") {
    const provs = (STATE.config || {}).providers || {};
    const keys = Object.keys(provs);
    const rows = keys.map(name => {
      const p = provs[name] || {};
      const ki = (STATE.key_info || {})[name] || {};
      return `<div style="padding:10px 0;border-top:1px solid var(--line)">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
          <strong class="mono">${esc(name)}</strong>
          <span class="status-dot ${ki.ready ? "ok" : "miss"}">${esc(ki.ready ? (ki.masked || "就绪") : "缺密钥")}</span>
        </div>
        <div class="l1-grid">
          <div class="l1-field"><label>模型</label><input type="text" value="${esc(p.model || "")}" onchange="editProv('${esc(name)}','model',this.value)" /></div>
          <div class="l1-field"><label>更新密钥（写入 .env）</label><input type="password" placeholder="输入新 API Key" value="${esc(PENDING_KEYS[name] || "")}" onchange="setPendingKey('${esc(name)}',this.value)" /></div>
        </div>
      </div>`;
    }).join("");
    panel.innerHTML = `
      <div class="l1-head">
        <span class="l1-title">模型与密钥</span>
        <button class="btn ghost sm" onclick="closeL1()">收起</button>
      </div>
      <div>${rows}</div>
      <div class="l1-foot">
        <div style="display:flex;gap:8px;align-items:center">
          <input type="text" id="newProvName" placeholder="新名称" style="width:120px" />
          <select id="newProvTpl" style="width:140px">
            <option value="deepseek">DeepSeek</option>
            <option value="gemini">Gemini</option>
            <option value="openai">OpenAI 兼容</option>
            <option value="local">本地模型</option>
          </select>
          <button class="btn sm" onclick="addProvider()">新增</button>
        </div>
        <button class="btn primary sm" onclick="saveConfig()">保存并生效</button>
      </div>`;
  }
}

/* --- Actions --- */
function onModelChange(val) {
  setDotted(STATE.config, "general.default_provider", val);
  markDirty();
  renderAll();
}

function setSpeakMode(val) {
  setDotted(STATE.config, "voice.speak_mode", val);
  markDirty();
  renderAll();
}

function editProv(name, field, val) {
  if (!STATE.config.providers[name]) return;
  STATE.config.providers[name][field] = val.trim();
  markDirty();
}

function setPendingKey(name, val) {
  const v = val.trim();
  if (v) PENDING_KEYS[name] = v; else delete PENDING_KEYS[name];
  markDirty();
}

function addProvider() {
  const nm = (document.getElementById("newProvName").value || "").trim().replace(/[^A-Za-z0-9_-]/g, "");
  const tplKey = document.getElementById("newProvTpl").value;
  if (!nm) return toast("请输入名称", true);
  STATE.config.providers = STATE.config.providers || {};
  if (STATE.config.providers[nm]) return toast("名称已存在", true);
  STATE.config.providers[nm] = JSON.parse(JSON.stringify(PROV_TEMPLATES[tplKey] || PROV_TEMPLATES.openai));
  markDirty();
  renderAll();
}

async function onAudioRouteChange(field, val) {
  try {
    const body = { action: "set", persist: true };
    body[field] = val;
    AUDIO = await api("/api/audio", { method: "POST", body: JSON.stringify(body) });
    if (field === "output_device") setDotted(STATE.config, "tts.default_device", val === "default" ? "" : val);
    if (field === "input_device") setDotted(STATE.config, "asr.default_input_device", val === "default" ? "" : val);
    toast("✓ 音频通道已热切换");
    await refreshAttentionAndAudio();
  } catch (e) {
    toast("切换失败: " + e.message, true);
  }
}

async function testAudioOutput() {
  try {
    toast("正在向当前扬声器播试音…");
    await api("/api/audio", { method: "POST", body: JSON.stringify({ action: "test_output", tone_only: true }) });
    toast("✓ 已播放试音");
  } catch (e) {
    toast("试音失败: " + e.message, true);
  }
}

async function probeAudioInputs() {
  try {
    toast("正在探测活跃麦克风…");
    const r = await api("/api/audio", { method: "POST", body: JSON.stringify({ action: "probe_inputs", duration_sec: 0.5, max_devices: 6 }) });
    const top = (r.results || [])[0];
    if (top && top.name) {
      toast(`✓ 最高电平: ${top.name} (RMS ${top.rms})`);
    } else {
      toast("探测完成，未检测到明显输入电平");
    }
  } catch (e) {
    toast("探测失败: " + e.message, true);
  }
}

async function applyPreset(modality, preset) {
  if (!preset) return;
  try {
    ATTN = await api("/api/attention", {
      method: "POST",
      body: JSON.stringify({ action: "preset", modality, preset, layer: "base", persist: true }),
    });
    toast(`✓ 已切换配方`);
    renderAll();
  } catch (e) {
    toast("切换配方失败: " + e.message, true);
  }
}

async function saveCurrentBlock() {
  if (!L1_CTX || L1_CTX.type !== "block") return;
  const orig = findBlock(L1_CTX.modality, L1_CTX.layer, L1_CTX.name);
  if (!orig) return;
  const spec = Object.assign({}, orig);
  delete spec.polarity; delete spec.fired; delete spec.ttl_rem_s; delete spec._modality; delete spec._layer;
  const enEl = document.getElementById("b_enabled");
  if (enEl) spec.enabled = enEl.value === "true";
  const phEl = document.getElementById("b_phrases");
  if (phEl) spec.phrases = phEl.value.split(/[,，;\n]+/).map(s => s.trim()).filter(Boolean);
  const actEl = document.getElementById("b_action");
  if (actEl) spec.action = actEl.value;
  const dbEl = document.getElementById("b_debounce");
  if (dbEl) spec.silence_debounce_sec = parseFloat(dbEl.value) || 0.8;
  const dynEl = document.getElementById("b_dyn");
  if (dynEl) spec.dynamic_vad = dynEl.value === "true";
  const vpEl = document.getElementById("b_vp_thr");
  if (vpEl) spec.threshold = parseFloat(vpEl.value) || 0.58;
  const hlEl = document.getElementById("b_hl");
  if (hlEl) spec.half_life_s = parseFloat(hlEl.value) || 12;
  const fuEl = document.getElementById("b_followup");
  if (fuEl) spec.allow_followup_without_wake = fuEl.value === "true";
  const intEl = document.getElementById("b_interval");
  if (intEl) spec.interval_s = parseFloat(intEl.value) || 120;
  const patEl = document.getElementById("b_pattern");
  if (patEl) spec.pattern = patEl.value.trim();
  const thrEl = document.getElementById("b_thr");
  if (thrEl) spec.threshold = parseFloat(thrEl.value) || 0.08;
  const gainEl = document.getElementById("b_gain");
  if (gainEl) spec.gain = parseFloat(gainEl.value) || 2.0;

  try {
    ATTN = await api("/api/attention", {
      method: "POST",
      body: JSON.stringify({
        action: "add",
        modality: L1_CTX.modality,
        layer: L1_CTX.layer,
        blocks: [spec],
        persist: L1_CTX.layer === "base",
      }),
    });
    toast("✓ 积木已更新");
    closeL1();
    renderAll();
  } catch (e) {
    toast("更新失败: " + e.message, true);
  }
}

async function removeCurrentBlock() {
  if (!L1_CTX || L1_CTX.type !== "block") return;
  try {
    ATTN = await api("/api/attention", {
      method: "POST",
      body: JSON.stringify({
        action: "remove",
        modality: L1_CTX.modality,
        layer: L1_CTX.layer,
        remove: [L1_CTX.name],
        persist: L1_CTX.layer === "base",
      }),
    });
    toast("✓ 已移除积木");
    closeL1();
    renderAll();
  } catch (e) {
    toast("移除失败: " + e.message, true);
  }
}

function updateNewBlockHint() {
  const k = document.getElementById("nb_kind").value;
  const inp = document.getElementById("nb_param");
  const hints = {
    audio_wake_word: "如：停, 等等",
    audio_suppress: "原因，如：会议中",
    audio_attention_boost: "秒数，如：15",
    text_appear: "等待出现的文字",
    text_gone: "等待消失的文字",
    heartbeat: "间隔秒数，如：120",
    total_change: "阈值，如：0.08",
  };
  inp.placeholder = hints[k] || "";
}

async function submitNewBlock() {
  const kind = document.getElementById("nb_kind").value;
  const layer = document.getElementById("nb_layer").value;
  const raw = (document.getElementById("nb_param").value || "").trim();
  const ttlRaw = (document.getElementById("nb_ttl").value || "").trim();
  const spec = { kind, enabled: true };
  if (ttlRaw && !isNaN(Number(ttlRaw))) spec.ttl_s = Number(ttlRaw);
  if (kind === "audio_wake_word") {
    spec.phrases = raw ? raw.split(/[,，;\n]+/).map(s => s.trim()).filter(Boolean) : ["停", "等等"];
    spec.action = "interrupt";
    spec.name = "custom_kw_" + Date.now().toString(36).slice(-4);
  } else if (kind === "audio_suppress") {
    spec.reason = raw || "手动静音";
    spec.name = "manual_suppress";
  } else if (kind === "audio_attention_boost") {
    spec.half_life_s = Number(raw) || 15;
    spec.allow_followup_without_wake = true;
    spec.name = "followup_" + Date.now().toString(36).slice(-4);
  } else if (kind === "text_appear" || kind === "text_gone") {
    if (!raw) return toast("请输入要监听的文字", true);
    spec.pattern = raw;
    spec.name = kind + "_" + Date.now().toString(36).slice(-4);
  } else if (kind === "heartbeat") {
    spec.interval_s = Number(raw) || 120;
    spec.name = "heartbeat_" + Date.now().toString(36).slice(-4);
  } else if (kind === "total_change") {
    spec.threshold = Number(raw) || 0.08;
    spec.name = "change_" + Date.now().toString(36).slice(-4);
  }

  try {
    ATTN = await api("/api/attention", {
      method: "POST",
      body: JSON.stringify({ action: "add", modality: "all", layer, blocks: [spec], persist: layer === "base" }),
    });
    toast("✓ 已添加到注意力流");
    closeL1();
    renderAll();
  } catch (e) {
    toast("添加失败: " + e.message, true);
  }
}

async function doVoiceprint(act) {
  const msg = document.getElementById("vpMsg");
  if (msg) msg.textContent = act === "enroll" ? "请清晰说出唤醒词…" : (act === "test" ? "请说话测试…" : "处理中…");
  try {
    const r = await api("/api/voiceprint/" + act, { method: "POST", body: "{}" });
    if (act === "test") {
      if (msg) msg.textContent = r.passed ? `匹配通过 (${r.score})` : `未通过 (${r.score})`;
    } else {
      if (msg) msg.textContent = act === "enroll" ? "录入成功" : "已清空";
    }
    await refreshAttentionAndAudio();
    renderL1();
  } catch (e) {
    if (msg) msg.textContent = e.message;
    toast(e.message, true);
  }
}

/* --- Native event.code Hotkey Recorder --- */
let _hkLastTap = { code: "", ts: 0 };
const MOD_DOUBLE = {
  ControlRight: "double_rctrl", ControlLeft: "double_lctrl",
  ShiftRight: "double_rshift", ShiftLeft: "double_lshift",
  AltRight: "double_ralt", AltLeft: "double_lalt",
  Escape: "double_esc",
};
const SIDE_MOD_PREFIX = {
  ControlRight: "rctrl", ControlLeft: "lctrl",
  ShiftRight: "rshift", ShiftLeft: "lshift",
  AltRight: "ralt", AltLeft: "lalt",
};
const _heldModCodes = new Set();

function startRecordHotkey(dottedKey) {
  RECORDING_KEY = dottedKey;
  _hkLastTap = { code: "", ts: 0 };
  _heldModCodes.clear();
  renderAll();
}

function finishRecordHotkey(spec) {
  if (!RECORDING_KEY) return;
  setDotted(STATE.config, RECORDING_KEY, spec);
  RECORDING_KEY = null;
  _heldModCodes.clear();
  markDirty();
  renderAll();
  toast("已录入快捷键: " + formatHotkeyLabel(spec));
}

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !RECORDING_KEY) {
    if (document.getElementById("kitchenDrawer").classList.contains("open")) { closeDrawer(); return; }
    if (L1_CTX) { closeL1(); return; }
  }
  if (!RECORDING_KEY) return;
  e.preventDefault();
  e.stopPropagation();
  if (e.repeat) return;
  const code = e.code || "";
  if (SIDE_MOD_PREFIX[code]) _heldModCodes.add(code);
  if (MOD_DOUBLE[code] && _heldModCodes.size <= 1) {
    const now = performance.now();
    if (_hkLastTap.code === code && (now - _hkLastTap.ts) <= 550) {
      finishRecordHotkey(MOD_DOUBLE[code]);
      return;
    }
    _hkLastTap = { code, ts: now };
    return;
  }
  if (!SIDE_MOD_PREFIX[code]) {
    const mods = [];
    for (const mc of _heldModCodes) mods.push(SIDE_MOD_PREFIX[mc]);
    const mainKey = code.startsWith("Key") ? code.slice(3).toLowerCase()
      : code.startsWith("Digit") ? code.slice(5)
      : code.toLowerCase();
    const spec = mods.length ? (mods.join("+") + "+" + mainKey) : mainKey;
    finishRecordHotkey(spec);
  }
}, true);

window.addEventListener("keyup", (e) => {
  if (!RECORDING_KEY) return;
  _heldModCodes.delete(e.code || "");
}, true);

/* --- L2 Kitchen Drawer --- */
function openDrawer(tab) {
  DRAWER_TAB = tab || "schema";
  document.getElementById("drawerBackdrop").classList.add("open");
  document.getElementById("kitchenDrawer").classList.add("open");
  syncDrawerTabs();
  renderDrawer();
}

function closeDrawer() {
  document.getElementById("drawerBackdrop").classList.remove("open");
  document.getElementById("kitchenDrawer").classList.remove("open");
}

function switchDrawerTab(tab) {
  DRAWER_TAB = tab;
  syncDrawerTabs();
  renderDrawer();
}

function syncDrawerTabs() {
  document.querySelectorAll("#drawerSeg button").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tab === DRAWER_TAB);
  });
}

async function renderDrawer() {
  const body = document.getElementById("drawerBody");
  if (DRAWER_TAB === "schema") {
    const schema = (STATE && STATE.schema) || {};
    const fields = schema.fields || [];
    const prefixTitles = {
      hotkey: "快捷键",
      voice: "语音输入与唤醒",
      tts: "语音播报",
      asr: "语音识别",
      media: "音视频设备",
      watch: "视觉与屏幕监控",
      vision: "视觉与屏幕监控",
      peer_link: "直控与联机",
      dsh_bridge: "DSH 桥接",
      general: "常规",
      memory: "记忆存储",
      other: "其他参数",
    };
    const secs = {};
    for (const s of (schema.sections || schema.groups || [])) secs[s.id] = { title: s.title || s.label || prefixTitles[s.id] || s.id, fields: [] };
    for (const f of fields) {
      if (f.type === "hotkey" || f.type === "provider_select" || f.type === "audio_blocks_editor") continue;
      const prefix = String(f.key || "").split(".")[0] || "other";
      const gKey = f.section || f.group;
      const sid = (gKey && secs[gKey]) ? gKey : (prefixTitles[prefix] ? prefix : "other");
      if (!secs[sid]) secs[sid] = { title: prefixTitles[sid] || sid, fields: [] };
      secs[sid].fields.push(f);
    }
    let html = `<input type="text" id="schemaSearch" placeholder="搜索参数名或键名…" oninput="filterSchema(this.value)" style="margin-bottom:14px" />`;
    for (const sid of Object.keys(secs)) {
      const grp = secs[sid];
      if (!grp.fields.length) continue;
      html += `<div class="schema-group" data-group="${esc(sid)}"><div class="schema-group-title">${esc(grp.title)}</div>`;
      for (const f of grp.fields) {
        const val = getDotted(STATE.config, f.key);
        let ctrl = "";
        if (f.type === "bool") {
          ctrl = `<select onchange="editSchemaVal('${esc(f.key)}', this.value==='true')"><option value="true" ${val ? "selected" : ""}>开启</option><option value="false" ${!val ? "selected" : ""}>关闭</option></select>`;
        } else if (f.options && f.options.length) {
          ctrl = `<select onchange="editSchemaVal('${esc(f.key)}', this.value)">${f.options.map(o => `<option value="${esc(o.value)}" ${String(val) === String(o.value) ? "selected" : ""}>${esc(o.label || o.value)}</option>`).join("")}</select>`;
        } else if (f.type === "int" || f.type === "float") {
          ctrl = `<input type="number" step="${f.type === "int" ? "1" : "0.1"}" value="${esc(val ?? "")}" onchange="editSchemaVal('${esc(f.key)}', ${f.type === "int" ? "parseInt(this.value,10)" : "parseFloat(this.value)"})" />`;
        } else {
          ctrl = `<input type="text" value="${esc(val ?? "")}" onchange="editSchemaVal('${esc(f.key)}', this.value)" />`;
        }
        html += `<div class="schema-row" data-search="${esc((f.label || "") + " " + (f.key || "")).toLowerCase()}">
          <div><div class="schema-lbl">${esc(f.label || f.key)}</div><div class="schema-key">${esc(f.key)}</div></div>
          <div>${ctrl}</div>
        </div>`;
      }
      html += `</div>`;
    }
    body.innerHTML = html;
    return;
  }

  if (DRAWER_TAB === "telemetry") {
    try { VSTATS = await api("/api/voice/stats"); } catch (_) {}
    const rt = (STATE && STATE.runtime) || {};
    const m = (VSTATS && VSTATS.metrics) || {};
    const aud = (ATTN && ATTN.audio) || {};
    const fmtMs = (obj) => obj && obj.n ? `${obj.avg}ms (p90 ${obj.p90}ms)` : "—";
    body.innerHTML = `
      <div class="schema-group-title">运行时摘要</div>
      <div class="stat-row"><span>当前上下文</span><span class="mono">${Math.round((rt.last_prompt_tokens || 0) / 1000)}k / ${Math.round((rt.soft_limit_tokens || 65536) / 1000)}k · 缓 ${rt.cache_hit_pct || 0}%</span></div>
      <div class="stat-row"><span>VAD / EOT 引擎</span><span class="mono">${esc(aud.vad_backend || "adaptive_rms")} / ${esc(aud.eot_backend || "statistical")}</span></div>
      <div class="stat-row"><span>自适应底噪 / 阈值</span><span class="mono">${aud.noise_floor_rms ?? 0} / ${aud.effective_vad_threshold ?? 0}</span></div>
      <div class="schema-group-title" style="margin-top:18px">最近语音延迟瀑布 (${VSTATS ? VSTATS.count : 0} 条)</div>
      <div class="stat-row"><span>停顿判定 (EOT)</span><span class="mono">${fmtMs(m.eot_wait_ms)}</span></div>
      <div class="stat-row"><span>语音识别 (ASR)</span><span class="mono">${fmtMs(m.asr_ms)}</span></div>
      <div class="stat-row"><span>模型推理 (LLM)</span><span class="mono">${fmtMs(m.llm_total_ms)}</span></div>
      <div class="stat-row"><span>语音合成 (TTS)</span><span class="mono">${fmtMs(m.tts_synth_ms)}</span></div>
      <div class="stat-row"><span>首屏响应 / 首声</span><span class="mono">${fmtMs(m.first_visual_ms)} / ${fmtMs(m.first_audio_ms)}</span></div>
    `;
    return;
  }

  if (DRAWER_TAB === "raw") {
    try {
      const r = await api("/api/raw");
      body.innerHTML = `
        <textarea class="toml" id="rawToml">${esc(r.raw || "")}</textarea>
        <div style="display:flex;justify-content:flex-end;margin-top:12px">
          <button class="btn primary sm" onclick="saveRawToml()">保存 TOML 并热生效</button>
        </div>`;
    } catch (e) {
      body.innerHTML = `<div style="color:var(--rose)">读取失败: ${esc(e.message)}</div>`;
    }
  }
}

function filterSchema(q) {
  const s = (q || "").trim().toLowerCase();
  document.querySelectorAll(".schema-row").forEach(row => {
    row.style.display = (!s || row.dataset.search.includes(s)) ? "" : "none";
  });
}

function editSchemaVal(key, val) {
  if (typeof val === "number" && isNaN(val)) return;
  setDotted(STATE.config, key, val);
  markDirty();
}

async function saveRawToml() {
  try {
    const raw = document.getElementById("rawToml").value;
    await api("/api/raw", { method: "POST", body: JSON.stringify({ raw }) });
    toast("✓ TOML 已校验保存并热生效");
    await reloadAll();
  } catch (e) {
    toast("保存失败: " + e.message, true);
  }
}

async function saveConfig() {
  try {
    await api("/api/config", { method: "POST", body: JSON.stringify({ config: STATE.config, pending_keys: PENDING_KEYS }) });
    const kCount = Object.keys(PENDING_KEYS).length;
    PENDING_KEYS = {};
    DIRTY = false;
    const btn = document.getElementById("saveBtn");
    btn.classList.remove("dirty");
    btn.textContent = "已同步";
    toast(kCount ? `✓ 已更新 ${kCount} 个密钥并热生效` : "✓ 配置已保存并热生效");
    await reloadAll();
  } catch (e) {
    toast("保存失败: " + e.message, true);
  }
}

async function refreshAttentionAndAudio() {
  try { ATTN = await api("/api/attention"); } catch (_) {}
  try { AUDIO = await api("/api/audio"); } catch (_) {}
  renderAll();
}

async function reloadAll() {
  try {
    STATE = await api("/api/state");
    await refreshAttentionAndAudio();
  } catch (e) {
    toast("加载失败: " + e.message, true);
  }
}

// Click blank canvas to dismiss L1 inspector cleanly
document.getElementById("mainCanvas").addEventListener("click", () => {
  if (L1_CTX) closeL1();
});

reloadAll();
</script>
</body>
</html>
"""


def _mask_secret(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if len(s) >= 10:
        return f"{s[:4]}…{s[-4:]}"
    return "***"


def _upsert_env_key(env_path: Path, env_name: str, secret_val: str) -> None:
    """Safely update or append KEY=VALUE in project .env without touching other entries."""
    key = env_name.strip()
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
        raise ValueError(f"Invalid env var name: {key!r}")
    val = secret_val.strip().replace("\r", "").replace("\n", "")
    lines = env_path.read_text(encoding="utf-8-sig").splitlines() if env_path.exists() else []
    replaced = False
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            lhs = s.removeprefix("export ").split("=", 1)[0].strip()
            if lhs == key:
                out.append(f"{key}={val}")
                replaced = True
                continue
        out.append(ln)
    if not replaced:
        out.append(f"{key}={val}")
    tmp = env_path.with_suffix(".env.tmp")
    tmp.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    tmp.replace(env_path)
    os.environ[key] = val


class OnDemandConfigServer:
    """Ephemeral 127.0.0.1 Unified Config & Attention Workspace server (idle auto-shutdown)."""

    def __init__(
        self,
        root: Path,
        config_path: Path,
        *,
        on_applied: Callable[[dict[str, Any]], None],
        get_runtime_stats: Callable[[], dict[str, Any]],
        voice_handlers: dict[str, Callable[..., dict[str, Any]]] | None = None,
        attention_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        audio_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        voice_stats_handler: Callable[[], dict[str, Any]] | None = None,
        idle_timeout_sec: float = 600.0,
    ):
        self.root = root
        self.config_path = config_path
        self.on_applied = on_applied
        self.get_runtime_stats = get_runtime_stats
        self.voice_handlers = voice_handlers or {}
        self.attention_handler = attention_handler
        self.audio_handler = audio_handler
        self.voice_stats_handler = voice_stats_handler
        self.idle_timeout_sec = idle_timeout_sec
        self._lock = threading.Lock()
        self._cfg_lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._token = ""
        self._url = ""
        self._last_hit = 0.0

    def open_in_browser(self) -> str:
        url = self.ensure_started()
        webbrowser.open(url)
        return url

    def ensure_started(self) -> str:
        with self._lock:
            if self._server is not None and self._url:
                self._last_hit = time.monotonic()
                return self._url

            self._token = secrets.token_urlsafe(16)
            self._last_hit = time.monotonic()
            parent = self

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, _fmt, *_args):
                    return

                def _check_auth(self) -> bool:
                    qs = parse_qs(urlparse(self.path).query)
                    tok = (qs.get("token") or [""])[0]
                    return secrets.compare_digest(tok, parent._token)

                def _send_json(self, code: int, obj: dict[str, Any]):
                    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def do_GET(self):
                    parent._last_hit = time.monotonic()
                    parsed = urlparse(self.path)
                    if not self._check_auth():
                        self._send_json(403, {"ok": False, "error": "Invalid token"})
                        return
                    if parsed.path in ("/", "/index.html"):
                        html = _HTML_TEMPLATE.replace("__TOKEN_JSON__", json.dumps(parent._token)).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(html)))
                        self.end_headers()
                        self.wfile.write(html)
                        return
                    if parsed.path == "/api/state":
                        cfg = load_config(parent.config_path)
                        schema = load_merged_schema(parent.root, cfg)
                        key_status: dict[str, bool] = {}
                        key_info: dict[str, dict[str, Any]] = {}
                        for name, p in (cfg.get("providers") or {}).items():
                            if not isinstance(p, dict):
                                continue
                            raw_k = resolve_api_key(p, parent.root)
                            is_local = "127.0.0.1" in str(p.get("base_url") or "") or "localhost" in str(p.get("base_url") or "")
                            ready = bool(raw_k or is_local)
                            key_status[name] = ready
                            key_info[name] = {
                                "ready": ready,
                                "masked": _mask_secret(raw_k) if raw_k else ("本地免 Key" if is_local else ""),
                            }
                        self._send_json(200, {
                            "ok": True,
                            "config_path": str(parent.config_path),
                            "schema": schema,
                            "config": redacted_config(cfg),
                            "key_status": key_status,
                            "key_info": key_info,
                            "runtime": parent.get_runtime_stats(),
                        })
                        return
                    if parsed.path == "/api/raw":
                        raw = parent.config_path.read_text(encoding="utf-8-sig") if parent.config_path.exists() else ""
                        self._send_json(200, {"ok": True, "raw": raw})
                        return
                    if parsed.path == "/api/attention":
                        if parent.attention_handler is not None:
                            try:
                                res = parent.attention_handler({"action": "status", "modality": "all"})
                                self._send_json(200, res)
                            except Exception as e:
                                self._send_json(400, {"ok": False, "error": str(e)})
                        else:
                            cfg = load_config(parent.config_path)
                            self._send_json(200, {
                                "ok": True,
                                "visual": {"blocks": [], "sensitivity": 1.0},
                                "audio": {
                                    "blocks": (cfg.get("voice") or {}).get("attention_blocks") or [],
                                    "overlay_blocks": [],
                                    "voiceprint": {"enrolled": False, "ready": False, "sample_count": 0, "recommended_samples": 3},
                                },
                            })
                        return
                    if parsed.path == "/api/audio":
                        if parent.audio_handler is not None:
                            try:
                                self._send_json(200, parent.audio_handler({"action": "status"}))
                            except Exception as e:
                                self._send_json(400, {"ok": False, "error": str(e)})
                        else:
                            self._send_json(200, {"ok": True, "active": {}, "outputs": [], "inputs": [], "loopbacks": []})
                        return
                    if parsed.path == "/api/voice/stats":
                        if parent.voice_stats_handler is not None:
                            try:
                                self._send_json(200, {"ok": True, **parent.voice_stats_handler()})
                            except Exception as e:
                                self._send_json(400, {"ok": False, "error": str(e)})
                        else:
                            self._send_json(200, {"ok": True, "count": 0, "metrics": {}})
                        return
                    if parsed.path == "/api/voiceprint/status":
                        fn = parent.voice_handlers.get("status")
                        if fn is None:
                            self._send_json(200, {"ok": True, "voiceprint": {"enrolled": False, "ready": False, "sample_count": 0, "recommended_samples": 3}})
                        else:
                            self._send_json(200, {"ok": True, **fn()})
                        return
                    self._send_json(404, {"ok": False, "error": "Not found"})

                def do_POST(self):
                    parent._last_hit = time.monotonic()
                    parsed = urlparse(self.path)
                    if not self._check_auth():
                        self._send_json(403, {"ok": False, "error": "Invalid token"})
                        return
                    n = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")

                    if parsed.path == "/api/config":
                        try:
                            new_cfg = body.get("config")
                            pending_keys = body.get("pending_keys") or {}
                            if not isinstance(new_cfg, dict):
                                raise ValueError("Missing config object")
                            with parent._cfg_lock:
                                disk_cfg = load_config(parent.config_path)
                                provs = new_cfg.get("providers") or {}
                                for pname, pval in provs.items():
                                    if isinstance(pval, dict) and str(pval.get("api_key") or "").endswith("***"):
                                        orig = ((disk_cfg.get("providers") or {}).get(pname) or {}).get("api_key")
                                        if orig:
                                            pval["api_key"] = orig
                                        else:
                                            pval.pop("api_key", None)
                                if isinstance(pending_keys, dict):
                                    env_path = parent.root / ".env"
                                    for pname, raw_key in pending_keys.items():
                                        s_key = str(raw_key or "").strip()
                                        if not s_key or pname not in provs or not isinstance(provs[pname], dict):
                                            continue
                                        env_name = str(provs[pname].get("api_key_env") or "").strip()
                                        if not env_name:
                                            slug = re.sub(r"[^A-Z0-9]+", "_", str(pname).upper()).strip("_") or "CUSTOM"
                                            env_name = f"{slug}_API_KEY"
                                            provs[pname]["api_key_env"] = env_name
                                        _upsert_env_key(env_path, env_name, s_key)
                                        provs[pname].pop("api_key", None)
                                save_config(parent.config_path, new_cfg)
                                parent.on_applied(load_config(parent.config_path))
                            self._send_json(200, {"ok": True})
                        except Exception as e:
                            self._send_json(400, {"ok": False, "error": str(e)})
                        return

                    if parsed.path == "/api/raw":
                        try:
                            raw = str(body.get("raw") or "")
                            parsed_toml = tomllib.loads(raw)
                            with parent._cfg_lock:
                                merged = load_config(parent.config_path)
                                errs = validate_config({**merged, **parsed_toml})
                                if errs:
                                    raise ValueError("; ".join(errs))
                                tmp = parent.config_path.with_suffix(".toml.tmp")
                                tmp.write_text(raw, encoding="utf-8")
                                tmp.replace(parent.config_path)
                                parent.on_applied(load_config(parent.config_path))
                            self._send_json(200, {"ok": True})
                        except Exception as e:
                            self._send_json(400, {"ok": False, "error": str(e)})
                        return

                    if parsed.path == "/api/attention":
                        if parent.attention_handler is None:
                            self._send_json(400, {"ok": False, "error": "Attention engine unavailable"})
                            return
                        try:
                            res = parent.attention_handler(body)
                            self._send_json(200 if res.get("ok", True) else 400, res)
                        except Exception as e:
                            self._send_json(400, {"ok": False, "error": str(e)})
                        return

                    if parsed.path == "/api/audio":
                        if parent.audio_handler is None:
                            self._send_json(400, {"ok": False, "error": "Audio routing unavailable"})
                            return
                        try:
                            res = parent.audio_handler(body)
                            self._send_json(200 if res.get("ok", True) else 400, res)
                        except Exception as e:
                            self._send_json(400, {"ok": False, "error": str(e)})
                        return

                    if parsed.path in ("/api/voiceprint/enroll", "/api/voiceprint/test", "/api/voiceprint/clear"):
                        act = parsed.path.rsplit("/", 1)[-1]
                        fn = parent.voice_handlers.get(act)
                        if fn is None:
                            self._send_json(400, {"ok": False, "error": "Voice engine unavailable"})
                            return
                        try:
                            res = fn(body)
                            self._send_json(200 if res.get("ok") else 400, res)
                        except Exception as e:
                            self._send_json(400, {"ok": False, "error": str(e)})
                        return

                    self._send_json(404, {"ok": False, "error": "Not found"})

            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            port = srv.server_address[1]
            self._server = srv
            self._url = f"http://127.0.0.1:{port}/?token={self._token}"
            threading.Thread(target=srv.serve_forever, name="skyboard-config-ui", daemon=True).start()
            threading.Thread(target=self._idle_reaper, name="skyboard-config-reaper", daemon=True).start()
            print(f"[ConfigUI] started on-demand at http://127.0.0.1:{port}/", flush=True)
            return self._url

    def _idle_reaper(self):
        while True:
            time.sleep(15.0)
            with self._lock:
                if self._server is None:
                    return
                if time.monotonic() - self._last_hit >= self.idle_timeout_sec:
                    srv = self._server
                    self._server = None
                    self._url = ""
                    threading.Thread(target=srv.shutdown, daemon=True).start()
                    print("[ConfigUI] idle shutdown (zero resident overhead)", flush=True)
                    return

    def stop(self):
        with self._lock:
            srv = self._server
            self._server = None
            self._url = ""
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
