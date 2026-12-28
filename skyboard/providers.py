# -*- coding: utf-8 -*-
"""
Unified Multimodal LLM Providers:
- `openai_compat`: DeepSeek (native vision + automatic prefix KV cache), OpenAI, OpenRouter, Ollama, vLLM.
- `gemini`: Google Gemini GenerateContent API (supports thinkingLevel, thoughtSignature echo, warm proxy pool).
"""

from __future__ import annotations

import json
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skyboard.config import resolve_api_key

try:
    import urllib3  # type: ignore
except Exception:
    urllib3 = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class ModelTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    model: str = ""
    raw_gemini_parts: list[dict[str, Any]] | None = None


class _HttpPool:
    """Keep-alive HTTP client with optional proxy (uses urllib3 if installed, else urllib)."""

    def __init__(self, proxy: str = "", timeout_sec: float = 45.0):
        self.proxy = proxy.strip()
        self.timeout_sec = timeout_sec
        self._pool = None
        if urllib3 is not None:
            t = urllib3.Timeout(connect=10.0, read=timeout_sec)
            if self.proxy:
                self._pool = urllib3.ProxyManager(self.proxy, maxsize=6, retries=False, timeout=t)
            else:
                self._pool = urllib3.PoolManager(maxsize=6, retries=False, timeout=t)

    def post_json(self, url: str, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, str]:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs = {"Content-Type": "application/json", **headers}
        if self._pool is not None:
            r = self._pool.request("POST", url, body=raw, headers=hdrs)
            return r.status, r.data.decode("utf-8", errors="replace")
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({"http": self.proxy, "https": self.proxy}))
            if self.proxy
            else urllib.request.build_opener()
        )
        req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
        try:
            with opener.open(req, timeout=self.timeout_sec) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="replace")


class BaseProvider:
    def __init__(self, name: str, cfg: dict[str, Any], root: Path):
        self.name = name
        self.cfg = cfg
        self.root = root
        self.model = str(cfg.get("model") or "")
        self.base_url = str(cfg.get("base_url") or "").rstrip("/")
        self.supports_vision = bool(cfg.get("supports_vision", True))
        self.temperature = float(cfg.get("temperature", 0.1))
        self.max_tokens = int(cfg.get("max_tokens", 1400))
        self.proxy = str(cfg.get("proxy") or "").strip()
        self.http = _HttpPool(proxy=self.proxy)

    def api_key(self) -> str:
        return resolve_api_key(self.cfg, self.root)

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        raise NotImplementedError


class OpenAICompatProvider(BaseProvider):
    """Works with DeepSeek (native vision!), OpenAI, OpenRouter, Ollama, vLLM."""

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        key = self.api_key()
        if not key and "127.0.0.1" not in self.base_url and "localhost" not in self.base_url:
            raise RuntimeError(
                f"Provider '{self.name}' missing API key (set env '{self.cfg.get('api_key_env', '')}' or api_key in skyboard.toml)"
            )

        oai_msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            role = m["role"]
            if role == "user":
                imgs = [im for im in (m.get("images") or []) if im.get("b64")]
                if imgs and self.supports_vision:
                    parts: list[dict[str, Any]] = []
                    if m.get("text"):
                        parts.append({"type": "text", "text": m["text"]})
                    for im in imgs:
                        if im.get("label"):
                            parts.append({"type": "text", "text": f"[image: {im['label']}]"})
                        parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{im['b64']}"},
                        })
                    oai_msgs.append({"role": "user", "content": parts})
                else:
                    oai_msgs.append({"role": "user", "content": m.get("text") or ""})
            elif role == "assistant":
                am: dict[str, Any] = {"role": "assistant", "content": m.get("text") or ""}
                tcs = m.get("tool_calls") or []
                if tcs:
                    am["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc.get("raw_arguments")
                                or json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                        for tc in tcs
                    ]
                oai_msgs.append(am)
            elif role == "tool":
                oai_msgs.append({
                    "role": "tool",
                    "tool_call_id": m["tool_call_id"],
                    "content": m.get("content") or "{}",
                })
                # Extra images returned by tools (e.g. zoom_crop / grab_av_recent) travel in a tiny follow-up user turn
                extra_imgs = [im for im in (m.get("images") or []) if im.get("b64")]
                if extra_imgs and self.supports_vision:
                    iparts: list[dict[str, Any]] = [{"type": "text", "text": "[工具附带放大/回放图]"}]
                    for im in extra_imgs:
                        if im.get("label"):
                            iparts.append({"type": "text", "text": im["label"]})
                        iparts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{im['b64']}"},
                        })
                    oai_msgs.append({"role": "user", "content": iparts})

        oai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tools
        ]

        body: dict[str, Any] = {
            "model": self.model,
            "messages": oai_msgs,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        thinking = str(self.cfg.get("thinking") or "").strip().lower()
        if thinking in ("disabled", "enabled"):
            body["thinking"] = {"type": thinking}
        if oai_tools:
            body["tools"] = oai_tools
            body["tool_choice"] = "auto"

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        t0 = time.perf_counter()
        status, text = self.http.post_json(url, body, headers)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if status != 200:
            raise RuntimeError(f"{self.name} HTTP {status}: {text[:500]}")

        data = json.loads(text)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        tcs_out: list[ToolCall] = []
        for raw_tc in msg.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                parsed_args = {}
            tcs_out.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str(fn.get("name") or ""),
                    arguments=parsed_args,
                    raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(parsed_args, ensure_ascii=False),
                )
            )

        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        cached_tok = int(
            usage.get("prompt_cache_hit_tokens")
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or 0
        )
        out_tok = int(usage.get("completion_tokens") or 0)

        return ModelTurn(
            text=content,
            tool_calls=tcs_out,
            usage={"prompt": prompt_tok, "cached": cached_tok, "output": out_tok},
            latency_ms=latency_ms,
            model=self.model,
        )


def _clean_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip keys Gemini functionDeclarations rejects (e.g. additionalProperties, default)."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("additionalProperties", "default", "$schema"):
            continue
        if isinstance(v, dict):
            out[k] = _clean_gemini_schema(v)
        elif isinstance(v, list):
            out[k] = [_clean_gemini_schema(x) if isinstance(x, dict) else x for x in v]
        else:
            out[k] = v
    return out


class GeminiProvider(BaseProvider):
    """Direct Gemini GenerateContent API with function calling & thoughtSignature preservation."""

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        key = self.api_key()
        if not key:
            raise RuntimeError(
                f"Provider '{self.name}' missing API key (set env '{self.cfg.get('api_key_env', '')}' or api_key in skyboard.toml)"
            )

        contents: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "user":
                parts: list[dict[str, Any]] = []
                if m.get("text"):
                    parts.append({"text": m["text"]})
                if self.supports_vision:
                    for im in m.get("images") or []:
                        if not im.get("b64"):
                            continue
                        if im.get("label"):
                            parts.append({"text": f"[image: {im['label']}]"})
                        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": im["b64"]}})
                if parts:
                    contents.append({"role": "user", "parts": parts})
            elif role == "assistant":
                if m.get("_gemini_parts"):
                    contents.append({"role": "model", "parts": m["_gemini_parts"]})
                else:
                    parts = []
                    if m.get("text"):
                        parts.append({"text": m["text"]})
                    for tc in m.get("tool_calls") or []:
                        parts.append({"functionCall": {"name": tc["name"], "args": tc.get("arguments") or {}}})
                    if parts:
                        contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                try:
                    resp_obj = json.loads(m.get("content") or "{}")
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except Exception:
                    resp_obj = {"result": m.get("content") or ""}
                tparts: list[dict[str, Any]] = [
                    {"functionResponse": {"name": m.get("name") or "tool", "response": resp_obj}}
                ]
                if self.supports_vision:
                    for im in m.get("images") or []:
                        if im.get("label"):
                            tparts.append({"text": f"[image: {im['label']}]"})
                        tparts.append({"inline_data": {"mime_type": "image/jpeg", "data": im["b64"]}})
                # Merge consecutive user/tool responses into a single Gemini user turn
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].extend(tparts)
                else:
                    contents.append({"role": "user", "parts": tparts})

        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_tokens,
        }
        thinking = str(self.cfg.get("thinking_level") or "").strip().upper()
        if thinking:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking}

        body: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": _clean_gemini_schema(t["parameters"]),
                        }
                        for t in tools
                    ]
                }
            ]

        url = f"{self.base_url}/models/{self.model}:generateContent?key={key}"
        t0 = time.perf_counter()
        status, text = self.http.post_json(url, body, {})
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if status != 200:
            raise RuntimeError(f"{self.name} HTTP {status}: {text[:500]}")

        data = json.loads(text)
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"{self.name} empty candidates: {text[:300]}")
        raw_parts = (cands[0].get("content") or {}).get("parts") or []
        texts: list[str] = []
        tcs_out: list[ToolCall] = []
        for p in raw_parts:
            if "text" in p and p["text"]:
                texts.append(p["text"])
            elif "functionCall" in p:
                fc = p["functionCall"]
                args = fc.get("args") or {}
                tcs_out.append(
                    ToolCall(
                        id=f"gcall_{uuid.uuid4().hex[:8]}",
                        name=str(fc.get("name") or ""),
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    )
                )

        usage = data.get("usageMetadata") or {}
        return ModelTurn(
            text="\n".join(texts).strip(),
            tool_calls=tcs_out,
            usage={
                "prompt": int(usage.get("promptTokenCount") or 0),
                "cached": int(usage.get("cachedContentTokenCount") or 0),
                "output": int(usage.get("candidatesTokenCount") or 0),
            },
            latency_ms=latency_ms,
            model=self.model,
            raw_gemini_parts=raw_parts,
        )


def build_provider(name: str, cfg: dict[str, Any], root: Path) -> BaseProvider:
    provs = cfg.get("providers") or {}
    if name not in provs:
        raise KeyError(f"Unknown provider '{name}'. Available: {list(provs.keys())}")
    pcfg = provs[name]
    kind = pcfg.get("kind")
    if kind == "openai_compat":
        return OpenAICompatProvider(name, pcfg, root)
    if kind == "gemini":
        return GeminiProvider(name, pcfg, root)
    raise ValueError(f"Unsupported provider kind: {kind}")
