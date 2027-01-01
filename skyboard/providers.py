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
    reasoning_content: str | None = None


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

    def _is_stale_conn_error(self, exc: Exception) -> bool:
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return True
        name = type(exc).__name__
        msg = str(exc).lower()
        if name in ("ProtocolError", "RemoteDisconnected", "NewConnectionError"):
            return True
        if "connection aborted" in msg or "remote end closed connection" in msg or "write operation timed out" in msg:
            return True
        return False

    def post_json(self, url: str, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, str]:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs = {"Content-Type": "application/json", **headers}
        if self._pool is not None:
            for attempt in range(2):
                try:
                    r = self._pool.request("POST", url, body=raw, headers=hdrs)
                    return r.status, r.data.decode("utf-8", errors="replace")
                except Exception as exc:
                    if attempt == 0 and self._is_stale_conn_error(exc):
                        try:
                            self._pool.clear()
                        except Exception:
                            pass
                        continue
                    raise
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({"http": self.proxy, "https": self.proxy}))
            if self.proxy
            else urllib.request.build_opener(urllib.request.ProxyHandler({}))
        )
        req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
        for attempt in range(2):
            try:
                with opener.open(req, timeout=self.timeout_sec) as resp:
                    return resp.status, resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode("utf-8", errors="replace")
            except Exception as exc:
                if attempt == 0 and self._is_stale_conn_error(exc):
                    continue
                raise


class BaseProvider:
    def __init__(self, name: str, cfg: dict[str, Any], root: Path):
        self.name = name
        self.cfg = cfg
        self.root = root
        self.model = str(cfg.get("model") or "")
        self.base_url = str(cfg.get("base_url") or "").rstrip("/")
        self.supports_vision = bool(cfg.get("supports_vision", True))
        default_audio = str(cfg.get("kind") or "").strip().lower() == "gemini"
        self.supports_audio = bool(cfg.get("supports_audio", default_audio))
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
        pending_tool_imgs: list[dict[str, str]] = []

        def _build_image_parts(prefix_text: str, imgs: list[dict[str, str]]) -> list[dict[str, Any]]:
            parts: list[dict[str, Any]] = []
            if prefix_text:
                parts.append({"type": "text", "text": prefix_text})
            for im in imgs:
                if not im.get("b64"):
                    continue
                if im.get("label"):
                    parts.append({"type": "text", "text": f"[image: {im['label']}]"})
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{im['b64']}"},
                })
            return parts

        def _append_user_msg(parts: list[dict[str, Any]] | str) -> None:
            if oai_msgs and oai_msgs[-1].get("role") == "user":
                prev = oai_msgs[-1]["content"]
                prev_parts = prev if isinstance(prev, list) else ([{"type": "text", "text": prev}] if prev else [])
                new_parts = parts if isinstance(parts, list) else ([{"type": "text", "text": parts}] if parts else [])
                oai_msgs[-1]["content"] = prev_parts + new_parts
            else:
                oai_msgs.append({"role": "user", "content": parts})

        def _flush_pending_tool_imgs() -> None:
            nonlocal pending_tool_imgs
            if pending_tool_imgs and self.supports_vision:
                iparts = _build_image_parts("[工具附带放大/回放图]", pending_tool_imgs)
                if iparts:
                    _append_user_msg(iparts)
            pending_tool_imgs = []

        # Per DeepSeek thinking spec, reasoning_content is only echoed for assistant turns after the latest user message.
        last_user_idx = -1
        for idx, m in enumerate(messages):
            if m.get("role") == "user":
                last_user_idx = idx

        for idx, m in enumerate(messages):
            role = m["role"]
            if role != "tool" and pending_tool_imgs:
                _flush_pending_tool_imgs()

            if role == "user":
                imgs = [im for im in (m.get("images") or []) if im.get("b64")]
                auds = [au for au in (m.get("audios") or []) if au.get("b64")]
                if (imgs and self.supports_vision) or (auds and self.supports_audio):
                    parts = _build_image_parts(str(m.get("text") or ""), imgs if self.supports_vision else [])
                    if self.supports_audio:
                        for au in auds:
                            if au.get("label"):
                                parts.append({"type": "text", "text": f"[audio: {au['label']}]"})
                            parts.append({
                                "type": "input_audio",
                                "input_audio": {
                                    "data": au["b64"],
                                    "format": str(au.get("format") or "wav"),
                                },
                            })
                    _append_user_msg(parts if parts else "")
                else:
                    _append_user_msg(str(m.get("text") or ""))
            elif role == "assistant":
                tcs = m.get("tool_calls") or []
                txt = str(m.get("text") or "")
                am: dict[str, Any] = {"role": "assistant", "content": txt}
                if idx > last_user_idx and m.get("_reasoning_content") is not None:
                    am["reasoning_content"] = str(m["_reasoning_content"])
                if tcs:
                    formatted_tcs: list[dict[str, Any]] = []
                    for tc in tcs:
                        raw_a = tc.get("raw_arguments")
                        if isinstance(raw_a, str) and raw_a.strip():
                            try:
                                json.loads(raw_a)
                                arg_str = raw_a
                            except Exception:
                                arg_str = json.dumps(tc.get("arguments") or {}, ensure_ascii=False)
                        else:
                            arg_str = json.dumps(tc.get("arguments") or {}, ensure_ascii=False)
                        formatted_tcs.append({
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": arg_str,
                            },
                        })
                    am["tool_calls"] = formatted_tcs
                elif not txt:
                    am["content"] = " "
                oai_msgs.append(am)
            elif role == "tool":
                oai_msgs.append({
                    "role": "tool",
                    "tool_call_id": m["tool_call_id"],
                    "content": m.get("content") or "{}",
                })
                # Defer tool-attached images until ALL contiguous `role: tool` responses finish,
                # so a synthetic `role: user` turn NEVER splits an assistant's tool_calls block!
                extra_imgs = [im for im in (m.get("images") or []) if im.get("b64")]
                if extra_imgs and self.supports_vision:
                    pending_tool_imgs.extend(extra_imgs)

        if pending_tool_imgs:
            _flush_pending_tool_imgs()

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
        reasoning_content = msg.get("reasoning_content")
        tcs_out: list[ToolCall] = []
        for raw_tc in msg.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(parsed_args, dict):
                        parsed_args = {"value": parsed_args}
                    norm_raw = raw_args if raw_args.strip() else "{}"
                except Exception:
                    parsed_args = {}
                    norm_raw = "{}"
            elif isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
                norm_raw = json.dumps(parsed_args, ensure_ascii=False)
            else:
                parsed_args = {}
                norm_raw = "{}"
            tcs_out.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str(fn.get("name") or ""),
                    arguments=parsed_args,
                    raw_arguments=norm_raw,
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
            reasoning_content=str(reasoning_content) if reasoning_content is not None else None,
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
        pending_tool_imgs: list[dict[str, str]] = []

        def _append_gemini_user(parts: list[dict[str, Any]]) -> None:
            if not parts:
                return
            if contents and contents[-1]["role"] == "user":
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": "user", "parts": parts})

        def _flush_gemini_tool_imgs() -> None:
            nonlocal pending_tool_imgs
            if pending_tool_imgs and self.supports_vision:
                iparts: list[dict[str, Any]] = []
                for im in pending_tool_imgs:
                    if not im.get("b64"):
                        continue
                    if im.get("label"):
                        iparts.append({"text": f"[image: {im['label']}]"})
                    iparts.append({"inline_data": {"mime_type": "image/jpeg", "data": im["b64"]}})
                _append_gemini_user(iparts)
            pending_tool_imgs = []

        for m in messages:
            role = m["role"]
            if role != "tool" and pending_tool_imgs:
                _flush_gemini_tool_imgs()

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
                if self.supports_audio:
                    for au in m.get("audios") or []:
                        if not au.get("b64"):
                            continue
                        if au.get("label"):
                            parts.append({"text": f"[audio: {au['label']}]"})
                        parts.append({
                            "inline_data": {
                                "mime_type": str(au.get("mime_type") or "audio/wav"),
                                "data": au["b64"],
                            }
                        })
                _append_gemini_user(parts)
            elif role == "assistant":
                if m.get("_gemini_parts"):
                    patched_parts: list[dict[str, Any]] = []
                    for pt in m["_gemini_parts"]:
                        if isinstance(pt, dict) and "functionCall" in pt and not pt.get("thoughtSignature"):
                            pt_copy = dict(pt)
                            pt_copy["thoughtSignature"] = "skip_thought_signature_validator"
                            patched_parts.append(pt_copy)
                        else:
                            patched_parts.append(pt)
                    contents.append({"role": "model", "parts": patched_parts})
                else:
                    parts = []
                    if m.get("text"):
                        parts.append({"text": m["text"]})
                    for tc in m.get("tool_calls") or []:
                        parts.append({
                            "functionCall": {"name": tc["name"], "args": tc.get("arguments") or {}},
                            "thoughtSignature": "skip_thought_signature_validator",
                        })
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
                _append_gemini_user(tparts)
                if self.supports_vision:
                    for im in m.get("images") or []:
                        if im.get("b64"):
                            pending_tool_imgs.append(im)

        if pending_tool_imgs:
            _flush_gemini_tool_imgs()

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
            if p.get("thought"):
                continue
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


class NullProvider(BaseProvider):
    """No-op provider for pure direct-control Skyboard deployments (zero fast-brain LLM calls)."""

    def __init__(self, root: Path):
        super().__init__("none", {"model": "none", "base_url": "", "supports_vision": False}, root)

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        raise RuntimeError(
            "Fast brain is disabled (default_provider='none'); use Peer-Link direct control (/api/tool, /api/events) or switch provider."
        )


def build_provider(name: str, cfg: dict[str, Any], root: Path) -> BaseProvider:
    if (name or "").strip().lower() == "none":
        return NullProvider(root)
    provs = cfg.get("providers") or {}
    if name not in provs:
        raise KeyError(f"Unknown provider '{name}'. Available: {list(provs.keys())}")
    pcfg = provs[name]
    kind = pcfg.get("kind")
    if kind == "none":
        return NullProvider(root)
    if kind == "openai_compat":
        return OpenAICompatProvider(name, pcfg, root)
    if kind == "gemini":
        return GeminiProvider(name, pcfg, root)
    raise ValueError(f"Unsupported provider kind: {kind}")
