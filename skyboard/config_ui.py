# -*- coding: utf-8 -*-
"""
On-demand localhost Schema-Driven Configuration UI (`/ui`).

Zero resident overhead: starts an ephemeral `127.0.0.1` HTTP server only when the user
runs `/ui`, opens it in the default browser, and shuts down cleanly after idle timeout
or explicit close. Renders directly from `config_schema.json` + plugin schemas, while
reading/writing pure values in `skyboard.toml`.

Includes a native `event.code` Hotkey Recorder that reliably captures double-tap
modifiers (`double_rctrl`, `double_rshift`, `double_ralt`, `double_esc`) as well as
standard combos (`ctrl+alt+space`, `f9`, etc.).
"""

from __future__ import annotations

import json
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
    patch_config_key,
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
<title>Skyboard · Schema Config</title>
<style>
  :root {
    --bg: #0b101b;
    --panel: #111827;
    --panel-2: #161f33;
    --line: #23304a;
    --text: #e5edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --accent-2: #22d3ee;
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 14px/1.55 "Segoe UI", "Microsoft YaHei UI", system-ui, sans-serif;
  }
  .shell {
    max-width: 960px;
    margin: 0 auto;
    padding: 28px 24px 72px;
  }
  header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 22px;
  }
  h1 {
    margin: 0;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }
  .sub { color: var(--muted); font-size: 12.5px; margin-top: 4px; }
  .toolbar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  button {
    font: inherit;
    border: 1px solid var(--line);
    background: var(--panel-2);
    color: var(--text);
    padding: 7px 14px;
    border-radius: 7px;
    cursor: pointer;
    transition: border-color .15s, background .15s;
  }
  button:hover { border-color: var(--accent); }
  button.primary {
    background: #0e7490;
    border-color: var(--accent-2);
    color: #ecfeff;
    font-weight: 600;
  }
  button.primary:hover { background: #0891b2; }
  button.ghost { background: transparent; color: var(--muted); }
  .tabs { display: flex; gap: 6px; margin-bottom: 18px; flex-wrap: wrap; }
  .tab {
    padding: 6px 13px;
    border-radius: 6px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-size: 13px;
  }
  .tab.active {
    background: var(--panel-2);
    border-color: var(--line);
    color: var(--text);
    font-weight: 600;
  }
  .section {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }
  .section-head { margin-bottom: 14px; }
  .section-title { font-size: 15px; font-weight: 700; }
  .section-desc { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
  .row {
    display: grid;
    grid-template-columns: minmax(220px, 1fr) minmax(260px, 1.25fr);
    gap: 16px;
    align-items: start;
    padding: 12px 0;
    border-top: 1px solid rgba(35, 48, 74, 0.55);
  }
  .row:first-of-type { border-top: 0; padding-top: 4px; }
  .field-label { font-weight: 600; font-size: 13.5px; }
  .field-key { font-family: ui-monospace, Consolas, monospace; font-size: 11px; color: #64748b; }
  .field-desc { font-size: 12px; color: var(--muted); margin-top: 3px; }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%;
    background: #0d1424;
    border: 1px solid var(--line);
    color: var(--text);
    padding: 7px 10px;
    border-radius: 6px;
    font: inherit;
  }
  input:focus, select:focus, textarea:focus { outline: none; border-color: var(--accent); }
  textarea.toml {
    min-height: 440px;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 13px;
    line-height: 1.5;
  }
  .toggle {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    user-select: none;
  }
  .toggle input { width: 17px; height: 17px; accent-color: var(--accent-2); }
  .hk-box { display: flex; flex-direction: column; gap: 8px; }
  .hk-line { display: flex; gap: 8px; align-items: center; }
  .hk-display {
    flex: 1;
    padding: 7px 11px;
    border-radius: 6px;
    background: #0d1424;
    border: 1px solid var(--line);
    font-family: ui-monospace, Consolas, monospace;
    font-size: 13px;
    color: var(--accent-2);
  }
  .hk-display.recording {
    border-color: var(--warn);
    color: var(--warn);
    background: rgba(251, 191, 36, 0.08);
  }
  .presets { display: flex; flex-wrap: wrap; gap: 6px; }
  .preset {
    font-size: 11.5px;
    padding: 3px 9px;
    border-radius: 999px;
    background: #0d1424;
    color: var(--muted);
    border: 1px solid var(--line);
  }
  .preset:hover { color: var(--text); border-color: var(--accent); }
  .preset.on { color: #ecfeff; border-color: var(--accent-2); background: rgba(14,116,144,0.35); }
  .prov-card {
    padding: 12px 14px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: #0d1424;
    margin-bottom: 12px;
  }
  .prov-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }
  .badge {
    font-size: 11.5px;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--line);
  }
  .badge.ok { color: var(--ok); border-color: rgba(52,211,153,0.4); }
  .badge.miss { color: var(--err); border-color: rgba(248,113,113,0.4); }
  .prov-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }
  .prov-grid label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 3px; }
  .toast {
    position: fixed;
    right: 22px;
    bottom: 22px;
    padding: 10px 16px;
    border-radius: 8px;
    background: var(--panel-2);
    border: 1px solid var(--accent);
    color: var(--text);
    box-shadow: 0 12px 28px rgba(0,0,0,0.45);
    opacity: 0;
    transform: translateY(8px);
    transition: opacity .2s, transform .2s;
    pointer-events: none;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
  .toast.err { border-color: var(--err); color: #fecaca; }
  .statline {
    font-size: 12px;
    color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
  }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div>
      <h1>Skyboard 配置台</h1>
      <div class="sub" id="subtitle">Schema 驱动 · 实际值直写 skyboard.toml · 保存即热生效</div>
      <div class="statline" id="statline"></div>
    </div>
    <div class="toolbar">
      <button class="ghost" onclick="reloadAll()">刷新</button>
      <button class="primary" id="saveBtn" onclick="saveCurrent()">保存并热生效</button>
    </div>
  </header>

  <div class="tabs" id="tabs"></div>
  <main id="content"></main>
</div>
<div class="toast" id="toast"></div>

<script>
const TOKEN = __TOKEN_JSON__;
let STATE = null;
let ACTIVE_TAB = "schema";
let RECORDING_KEY = null;
let LAST_MOD_TAP = { code: "", ts: 0 };

const HK_LABELS = {
  double_rctrl: "双击右 Ctrl",
  double_lctrl: "双击左 Ctrl",
  double_rshift: "双击右 Shift",
  double_lshift: "双击左 Shift",
  double_ralt: "双击右 Alt",
  double_lalt: "双击左 Alt",
  double_esc: "双击 Esc",
  "ctrl+alt+space": "Ctrl+Alt+Space",
  "ctrl+shift+space": "Ctrl+Shift+Space",
  f8: "F8", f9: "F9", pause: "Pause",
};

const MOD_CODES = {
  ControlRight: "double_rctrl",
  ControlLeft: "double_lctrl",
  ShiftRight: "double_rshift",
  ShiftLeft: "double_lshift",
  AltRight: "double_ralt",
  AltLeft: "double_lalt",
  Escape: "double_esc",
};

function toast(msg, isErr=false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.className = "toast show" + (isErr ? " err" : "");
  clearTimeout(window.__tt);
  window.__tt = setTimeout(() => { el.className = "toast"; }, 2600);
}

async function api(path, opts={}) {
  const sep = path.includes("?") ? "&" : "?";
  const r = await fetch(path + sep + "token=" + encodeURIComponent(TOKEN), {
    ...opts,
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
  });
  const d = await r.json();
  if (!r.ok || d.ok === false) throw new Error(d.error || ("HTTP " + r.status));
  return d;
}

function getPath(obj, dotted, fallback) {
  let cur = obj;
  for (const p of dotted.split(".")) {
    if (cur && typeof cur === "object" && p in cur) cur = cur[p];
    else return fallback;
  }
  return cur;
}

function setPath(obj, dotted, val) {
  const parts = dotted.split(".");
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = val;
}

function fmtHotkey(v) {
  if (!v) return "(未设置)";
  return HK_LABELS[v] ? `${HK_LABELS[v]}  [${v}]` : v;
}

function startRecord(key) {
  if (RECORDING_KEY === key) { RECORDING_KEY = null; render(); return; }
  RECORDING_KEY = key;
  LAST_MOD_TAP = { code: "", ts: 0 };
  render();
}

window.addEventListener("keydown", (e) => {
  if (!RECORDING_KEY) return;
  e.preventDefault();
  e.stopPropagation();
  if (e.repeat) return;

  // Modifier or Escape: watch for double-tap on keyup!
  if (MOD_CODES[e.code]) return;

  // Standard combo or single function key (F8/F9/Pause)
  const mods = [];
  if (e.ctrlKey) mods.push("ctrl");
  if (e.altKey) mods.push("alt");
  if (e.shiftKey) mods.push("shift");
  let k = e.code.toLowerCase();
  if (k.startsWith("key")) k = k.slice(3);
  else if (k.startsWith("digit")) k = k.slice(5);
  else if (k === "space") k = "space";
  const val = mods.length ? [...mods, k].join("+") : k;
  setPath(STATE.config, RECORDING_KEY, val);
  toast(`已录制: ${fmtHotkey(val)}`);
  RECORDING_KEY = null;
  render();
}, true);

window.addEventListener("keyup", (e) => {
  if (!RECORDING_KEY) return;
  const mapped = MOD_CODES[e.code];
  if (!mapped) return;
  e.preventDefault();
  e.stopPropagation();
  const now = performance.now();
  if (LAST_MOD_TAP.code === e.code && (now - LAST_MOD_TAP.ts) < 520) {
    setPath(STATE.config, RECORDING_KEY, mapped);
    toast(`已录制双击: ${fmtHotkey(mapped)}`);
    RECORDING_KEY = null;
    LAST_MOD_TAP = { code: "", ts: 0 };
    render();
  } else {
    LAST_MOD_TAP = { code: e.code, ts: now };
    toast(`再敲一次 ${e.code} 完成双击录制...`);
  }
}, true);

function renderTabs() {
  const tabs = [
    { id: "schema", label: "结构化配置 (Schema)" },
    { id: "providers", label: "模型服务商" },
    { id: "raw", label: "原始 TOML" },
  ];
  document.getElementById("tabs").innerHTML = tabs.map(t =>
    `<button class="tab ${ACTIVE_TAB===t.id?'active':''}" onclick="switchTab('${t.id}')">${t.label}</button>`
  ).join("");
}

async function switchTab(id) {
  ACTIVE_TAB = id;
  RECORDING_KEY = null;
  if (id === "raw") {
    const r = await api("/api/raw");
    STATE.raw_toml = r.raw;
  }
  render();
}

function renderFieldControl(f) {
  const val = getPath(STATE.config, f.key, f.default);
  const kAttr = f.key.replace(/"/g, "&quot;");
  if (f.type === "bool") {
    return `<label class="toggle"><input type="checkbox" ${val?'checked':''} onchange="onChange('${kAttr}', this.checked)" /><span>${val?'已开启':'已关闭'}</span></label>`;
  }
  if (f.type === "enum" || f.type === "provider_select") {
    const opts = f.type === "provider_select"
      ? Object.keys(STATE.config.providers || {}).map(p => ({ value: p, label: `${p} (${(STATE.config.providers[p]||{}).model||''})` }))
      : (f.options || []);
    return `<select onchange="onChange('${kAttr}', this.value)">` +
      opts.map(o => `<option value="${o.value}" ${String(val)===String(o.value)?'selected':''}>${o.label}</option>`).join("") +
      `</select>`;
  }
  if (f.type === "int" || f.type === "number") {
    const step = f.step || (f.type === "int" ? 1 : 0.1);
    return `<input type="number" value="${val ?? ''}" min="${f.min ?? ''}" max="${f.max ?? ''}" step="${step}" onchange="onChange('${kAttr}', ${f.type==='int'?'parseInt(this.value,10)':'parseFloat(this.value)'})" />`;
  }
  if (f.type === "hotkey") {
    const isRec = RECORDING_KEY === f.key;
    const presets = (f.presets || []).map(p =>
      `<button type="button" class="preset ${val===p.value?'on':''}" onclick="onChange('${kAttr}', '${p.value}')">${p.label}</button>`
    ).join("");
    return `<div class="hk-box">
      <div class="hk-line">
        <div class="hk-display ${isRec?'recording':''}">${isRec ? '请直接连敲两下修饰键（如右Ctrl/右Shift）或按组合键...' : fmtHotkey(val)}</div>
        <button type="button" onclick="startRecord('${kAttr}')">${isRec?'取消':'录制'}</button>
      </div>
      <div class="presets">${presets}</div>
    </div>`;
  }
  return `<input type="text" value="${String(val ?? '').replace(/"/g, '&quot;')}" onchange="onChange('${kAttr}', this.value)" />`;
}

function onChange(key, val) {
  if (typeof val === "number" && Number.isNaN(val)) return;
  setPath(STATE.config, key, val);
  render();
}

function onProvChange(name, field, val) {
  if (!STATE.config.providers[name]) return;
  STATE.config.providers[name][field] = val;
}

function render() {
  renderTabs();
  const s = STATE.runtime || {};
  document.getElementById("statline").textContent =
    `config=${STATE.config_path} | provider=${s.provider||'-'} | tokens=${s.last_prompt_tokens||0}/${getPath(STATE.config,'general.context_soft_limit_tokens',65536)} | cache=${s.cache_pct||0}% | collector=${s.collector||'-'}`;

  const main = document.getElementById("content");
  if (ACTIVE_TAB === "raw") {
    main.innerHTML = `<div class="section">
      <div class="section-head"><div class="section-title">skyboard.toml 原始值</div>
      <div class="section-desc">直接编辑 TOML 并点右上角保存，保存前自动校验语法与结构。</div></div>
      <textarea class="toml" id="rawToml"></textarea>
    </div>`;
    document.getElementById("rawToml").value = STATE.raw_toml || "";
    return;
  }

  if (ACTIVE_TAB === "providers") {
    const provs = STATE.config.providers || {};
    const keyStatus = STATE.key_status || {};
    main.innerHTML = `<div class="section">
      <div class="section-head"><div class="section-title">模型服务商 ([providers.*])</div>
      <div class="section-desc">密钥从项目 .env 或环境变量读取，此处绝不回显明文 Key。</div></div>` +
      Object.entries(provs).map(([name, p]) => {
        const hasKey = !!keyStatus[name];
        const thinkingRow = p.kind === "openai_compat"
          ? `<div><label>Thinking 模式 (DeepSeek)</label><select onchange="onProvChange('${name}','thinking',this.value)">
               <option value="" ${!p.thinking?'selected':''}>默认</option>
               <option value="disabled" ${p.thinking==='disabled'?'selected':''}>disabled（极速 ~0.9s）</option>
               <option value="enabled" ${p.thinking==='enabled'?'selected':''}>enabled（深度思考）</option>
             </select></div>`
          : `<div><label>Thinking Level (Gemini)</label><input type="text" value="${p.thinking_level||''}" onchange="onProvChange('${name}','thinking_level',this.value)" /></div>`;
        return `<div class="prov-card">
          <div class="prov-head">
            <strong>${name} <span class="field-key">(${p.kind})</span></strong>
            <span class="badge ${hasKey?'ok':'miss'}">${hasKey?'Key 已就绪':'未检测到 Key'}</span>
          </div>
          <div class="prov-grid">
            <div><label>Model</label><input type="text" value="${p.model||''}" onchange="onProvChange('${name}','model',this.value)" /></div>
            <div><label>Base URL</label><input type="text" value="${p.base_url||''}" onchange="onProvChange('${name}','base_url',this.value)" /></div>
            <div><label>API Key 环境变量名</label><input type="text" value="${p.api_key_env||''}" onchange="onProvChange('${name}','api_key_env',this.value)" /></div>
            <div><label>HTTP 代理 (可选)</label><input type="text" value="${p.proxy||''}" onchange="onProvChange('${name}','proxy',this.value)" /></div>
            ${thinkingRow}
            <div><label>Max Tokens</label><input type="number" value="${p.max_tokens||1400}" onchange="onProvChange('${name}','max_tokens',parseInt(this.value,10))" /></div>
          </div>
        </div>`;
      }).join("") + `</div>`;
    return;
  }

  const groups = STATE.schema.groups || [];
  const fields = STATE.schema.fields || [];
  main.innerHTML = groups.map(g => {
    const gFields = fields.filter(f => f.group === g.id);
    if (!gFields.length) return "";
    return `<div class="section">
      <div class="section-head">
        <div class="section-title">${g.title}</div>
        <div class="section-desc">${g.description || ''}</div>
      </div>
      ${gFields.map(f => `<div class="row">
        <div>
          <div class="field-label">${f.label}</div>
          <div class="field-key">${f.key}</div>
          <div class="field-desc">${f.description || ''}</div>
        </div>
        <div>${renderFieldControl(f)}</div>
      </div>`).join("")}
    </div>`;
  }).join("");
}

async function saveCurrent() {
  try {
    if (ACTIVE_TAB === "raw") {
      const raw = document.getElementById("rawToml").value;
      await api("/api/raw", { method: "POST", body: JSON.stringify({ raw }) });
      toast("✓ TOML 已校验保存并热生效");
      await reloadAll();
      return;
    }
    await api("/api/config", { method: "POST", body: JSON.stringify({ config: STATE.config }) });
    toast("✓ 配置已写入 skyboard.toml 并热生效");
    await reloadAll();
  } catch (e) {
    toast("保存失败: " + e.message, true);
  }
}

async function reloadAll() {
  try {
    STATE = await api("/api/state");
    render();
  } catch (e) {
    toast("加载失败: " + e.message, true);
  }
}

reloadAll();
</script>
</body>
</html>
"""


class OnDemandConfigServer:
    """Ephemeral 127.0.0.1 Schema Config UI server (idle auto-shutdown, zero resident overhead)."""

    def __init__(
        self,
        root: Path,
        config_path: Path,
        *,
        on_applied: Callable[[dict[str, Any]], None],
        get_runtime_stats: Callable[[], dict[str, Any]],
        idle_timeout_sec: float = 600.0,
    ):
        self.root = root
        self.config_path = config_path
        self.on_applied = on_applied
        self.get_runtime_stats = get_runtime_stats
        self.idle_timeout_sec = idle_timeout_sec
        self._lock = threading.Lock()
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
                        key_status = {
                            name: bool(resolve_api_key(p, parent.root) or "127.0.0.1" in str(p.get("base_url") or ""))
                            for name, p in (cfg.get("providers") or {}).items()
                            if isinstance(p, dict)
                        }
                        self._send_json(200, {
                            "ok": True,
                            "config_path": str(parent.config_path),
                            "schema": schema,
                            "config": redacted_config(cfg),
                            "key_status": key_status,
                            "runtime": parent.get_runtime_stats(),
                        })
                        return
                    if parsed.path == "/api/raw":
                        raw = parent.config_path.read_text(encoding="utf-8-sig") if parent.config_path.exists() else ""
                        self._send_json(200, {"ok": True, "raw": raw})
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
                            if not isinstance(new_cfg, dict):
                                raise ValueError("Missing config object")
                            # Preserve any real direct api_key on disk if masked by redacted_config
                            disk_cfg = load_config(parent.config_path)
                            for pname, pval in (new_cfg.get("providers") or {}).items():
                                if isinstance(pval, dict) and str(pval.get("api_key") or "").endswith("***"):
                                    orig = ((disk_cfg.get("providers") or {}).get(pname) or {}).get("api_key")
                                    if orig:
                                        pval["api_key"] = orig
                                    else:
                                        pval.pop("api_key", None)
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
                            merged = load_config(parent.config_path)
                            # Validate full merged semantics before replacing file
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
            except Exception:
                pass
