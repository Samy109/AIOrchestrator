"""Async streaming Ollama client with native tool calling, live telemetry & model discovery."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import httpx

from .models import OllamaModelInfo


class ToolsNotSupportedError(RuntimeError):
    """Raised when an Ollama model explicitly rejects tool-calling requests."""


class ToolCallStreamError(RuntimeError):
    """Raised when Ollama fails to parse a model's malformed tool-call arguments."""


class RepetitionLoopError(RuntimeError):
    """Raised when a model gets trapped in a verbatim repetition loop during streaming."""


def _detect_repetition_loop(text: str, min_block: int = 100, max_block: int = 900) -> bool:
    """Return True if the tail of text consists of the exact same 100..900-char block repeated 3x."""
    n = len(text)
    if n < min_block * 3:
        return False
    tail = text[-(max_block * 3 + 64) :]
    tn = len(tail)
    # Check candidate block lengths from min_block up to tn // 3
    limit = min(max_block, tn // 3)
    # Use the last 32 chars as a fast anchor to find prior occurrences
    anchor = tail[-32:]
    pos = tail.rfind(anchor, 0, tn - 32)
    while pos != -1:
        period = (tn - 32) - pos
        if min_block <= period <= limit:
            b1 = tail[tn - period :]
            b2 = tail[tn - 2 * period : tn - period]
            b3 = tail[tn - 3 * period : tn - 2 * period]
            if b1 == b2 == b3:
                return True
        if period > limit:
            break
        pos = tail.rfind(anchor, 0, pos)
    return False


def _is_tool_parse_error(msg: str) -> bool:
    low = msg.lower()
    return (
        "invalid arguments in call to tool" in low
        or "error parsing tool" in low
        or "failed to parse tool" in low
        or "repair failed to produce valid json" in low
        or "xml syntax error" in low
        or "\\u003cfunction" in low
        or "<function" in low
        or "\\u003cparameter" in low
        or "<parameter" in low
        or "\\u003ctool_call" in low
        or "<tool_call" in low
    )


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: Any = None
    parse_error: str = ""


@dataclass
class StreamMetrics:
    content: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_sec: float = 0.0
    ttft_ms: float = 0.0
    load_duration_ms: float = 0.0
    elapsed_sec: float = 0.0


TokenCallback = Callable[[str, str, float, int, str], Awaitable[None] | None]
# args: (delta_content, delta_thinking, live_tps, token_count, phase)


def _parse_tool_call_item(raw_tc: dict[str, Any]) -> ToolCall:
    fn = raw_tc.get("function") or {}
    name = str(fn.get("name") or "").strip()
    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        return ToolCall(name=name, arguments=raw_args, raw_arguments=raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return ToolCall(name=name, arguments=parsed, raw_arguments=raw_args)
            return ToolCall(
                name=name,
                arguments={},
                raw_arguments=raw_args,
                parse_error="Tool arguments JSON must be an object.",
            )
        except json.JSONDecodeError as exc:
            return ToolCall(
                name=name,
                arguments={},
                raw_arguments=raw_args,
                parse_error=f"Malformed tool JSON arguments: {exc}",
            )
    if raw_args is None:
        return ToolCall(name=name, arguments={}, raw_arguments=None)
    return ToolCall(
        name=name,
        arguments={},
        raw_arguments=raw_args,
        parse_error=f"Unexpected arguments type: {type(raw_args).__name__}",
    )


class OllamaClient:
    """Async client for local Ollama REST API with real-time token streaming & tool calling."""

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url.rstrip("/")
        self._ctx_cache: dict[str, Optional[int]] = {}

    def set_base_url(self, base_url: str) -> None:
        url = base_url.rstrip("/")
        if url != self.base_url:
            self.base_url = url
            self._ctx_cache.clear()

    async def check_health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    async def fetch_model_context_length(self, model_name: str) -> Optional[int]:
        if model_name in self._ctx_cache:
            return self._ctx_cache[model_name]
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    f"{self.base_url}/api/show",
                    json={"name": model_name},
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                model_info = data.get("model_info", {}) or {}
                for k, v in model_info.items():
                    if k.endswith(".context_length") and isinstance(v, int):
                        self._ctx_cache[model_name] = v
                        return v
        except Exception:
            pass
        self._ctx_cache[model_name] = None
        return None

    async def list_models(self, include_context: bool = True) -> list[OllamaModelInfo]:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            raw_models = resp.json().get("models", [])

        models: list[OllamaModelInfo] = []
        for m in raw_models:
            details = m.get("details", {}) or {}
            models.append(
                OllamaModelInfo(
                    name=m.get("name", ""),
                    size_bytes=int(m.get("size", 0) or 0),
                    parameter_size=str(details.get("parameter_size", "") or ""),
                    quantization=str(details.get("quantization_level", "") or ""),
                    family=str(details.get("family", "") or ""),
                )
            )

        if include_context and models:
            ctx_results = await asyncio.gather(
                *(self.fetch_model_context_length(m.name) for m in models),
                return_exceptions=True,
            )
            for m, ctx in zip(models, ctx_results):
                if isinstance(ctx, int):
                    m.context_length = ctx

        return sorted(models, key=lambda x: x.name.lower())

    async def list_running_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/api/ps")
                if resp.status_code == 200:
                    return [m.get("name", "") for m in resp.json().get("models", [])]
        except Exception:
            pass
        return []

    async def unload_other_models(self, keep_model: str) -> list[str]:
        """Unload any other models currently resident in VRAM/RAM before loading keep_model."""
        running = await self.list_running_models()
        unloaded: list[str] = []
        to_unload = [m for m in running if m and m != keep_model]
        if not to_unload:
            return unloaded
        async with httpx.AsyncClient(timeout=15.0) as client:
            for m in to_unload:
                try:
                    await client.post(
                        f"{self.base_url}/api/generate",
                        json={"model": m, "keep_alive": 0, "prompt": ""},
                    )
                    unloaded.append(m)
                except Exception:
                    continue
        if unloaded:
            await asyncio.sleep(0.4)
        return unloaded

    async def stream_chat(
        self,
        model: str,
        system_prompt: str = "",
        user_prompt: str = "",
        *,
        messages: Optional[list[dict[str, Any]]] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        num_ctx: int = 16384,
        temperature: float = 0.35,
        keep_alive: str = "10m",
        on_token: Optional[TokenCallback] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> StreamMetrics:
        """Stream a chat completion (with optional native tool calling) from Ollama."""
        chat_messages = (
            messages
            if messages is not None
            else [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        payload: dict[str, Any] = {
            "model": model,
            "messages": chat_messages,
            "stream": True,
            "keep_alive": keep_alive,
            "options": {
                "num_ctx": int(num_ctx),
                "temperature": float(temperature),
                "repeat_penalty": 1.05,
                "repeat_last_n": 256,
            },
        }
        if tools:
            payload["tools"] = tools

        metrics = StreamMetrics()
        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        token_chunks = 0
        recent_ticks: list[tuple[float, int]] = []
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        collected_tool_calls: list[ToolCall] = []
        in_think_tag = False

        if on_token:
            res = on_token("", "", 0.0, 0, "loading_model")
            if asyncio.iscoroutine(res):
                await res

        timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", f"{self.base_url}/api/chat", json=payload
            ) as resp:
                if resp.status_code != 200:
                    body_text = (await resp.aread()).decode("utf-8", errors="replace")
                    if "does not support tools" in body_text.lower():
                        raise ToolsNotSupportedError(
                            f"Model '{model}' does not support tool calling: {body_text[:250]}"
                        )
                    if _is_tool_parse_error(body_text):
                        raise ToolCallStreamError(body_text[:300])
                    raise RuntimeError(
                        f"Ollama error ({resp.status_code}) for model '{model}': {body_text[:400]}"
                    )

                async for line in resp.aiter_lines():
                    if cancel_event and cancel_event.is_set():
                        raise asyncio.CancelledError("Run stopped by user")
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if chunk.get("error"):
                        err_msg = str(chunk["error"])
                        if "does not support tools" in err_msg.lower():
                            raise ToolsNotSupportedError(err_msg)
                        if _is_tool_parse_error(err_msg):
                            raise ToolCallStreamError(err_msg)
                        raise RuntimeError(f"Ollama stream error: {err_msg}")

                    msg = chunk.get("message") or {}
                    raw_content = msg.get("content") or ""
                    raw_thinking = msg.get("thinking") or ""
                    raw_tcs = msg.get("tool_calls") or []

                    delta_content = ""
                    delta_thinking = raw_thinking

                    if raw_content:
                        text = raw_content
                        while text:
                            if not in_think_tag:
                                idx = text.find("<think>")
                                if idx == -1:
                                    delta_content += text
                                    text = ""
                                else:
                                    delta_content += text[:idx]
                                    in_think_tag = True
                                    text = text[idx + len("<think>"):]
                            else:
                                idx = text.find("</think>")
                                if idx == -1:
                                    delta_thinking += text
                                    text = ""
                                else:
                                    delta_thinking += text[:idx]
                                    in_think_tag = False
                                    text = text[idx + len("</think>"):]

                    now = time.perf_counter()
                    if (delta_content or delta_thinking or raw_tcs) and first_token_time is None:
                        first_token_time = now
                        metrics.ttft_ms = (first_token_time - start_time) * 1000.0

                    if delta_content:
                        content_parts.append(delta_content)
                        token_chunks += 1
                    if delta_thinking:
                        thinking_parts.append(delta_thinking)
                        token_chunks += 1
                    if raw_tcs:
                        for raw_tc in raw_tcs:
                            if isinstance(raw_tc, dict):
                                collected_tool_calls.append(_parse_tool_call_item(raw_tc))
                        token_chunks += len(raw_tcs)

                    # Detect runaway verbatim repetition loops every 40 chunks
                    if token_chunks > 0 and token_chunks % 40 == 0:
                        if delta_thinking and _detect_repetition_loop("".join(thinking_parts)):
                            raise RepetitionLoopError(
                                f"Model '{model}' entered a verbatim thinking repetition loop."
                            )
                        if delta_content and _detect_repetition_loop("".join(content_parts)):
                            raise RepetitionLoopError(
                                f"Model '{model}' entered a verbatim output repetition loop."
                            )

                    # Rolling 1.5s window tok/s so speed stays accurate and responsive
                    if delta_content or delta_thinking or raw_tcs:
                        recent_ticks.append((now, token_chunks))
                        cutoff = now - 1.5
                        while len(recent_ticks) > 2 and recent_ticks[0][0] < cutoff:
                            recent_ticks.pop(0)
                    if len(recent_ticks) >= 2 and (recent_ticks[-1][0] - recent_ticks[0][0]) > 0.05:
                        live_tps = (recent_ticks[-1][1] - recent_ticks[0][1]) / (
                            recent_ticks[-1][0] - recent_ticks[0][0]
                        )
                    else:
                        gen_elapsed = max((now - (first_token_time or now)), 0.001)
                        live_tps = token_chunks / gen_elapsed if first_token_time else 0.0
                    phase = (
                        "calling_tool"
                        if raw_tcs
                        else ("thinking" if (delta_thinking and not delta_content) else "generating")
                    )

                    if (delta_content or delta_thinking or raw_tcs) and on_token:
                        res = on_token(delta_content, delta_thinking, live_tps, token_chunks, phase)
                        if asyncio.iscoroutine(res):
                            await res

                    if chunk.get("done"):
                        metrics.prompt_tokens = int(chunk.get("prompt_eval_count", 0) or 0)
                        metrics.completion_tokens = int(chunk.get("eval_count", token_chunks) or token_chunks)
                        eval_ns = int(chunk.get("eval_duration", 0) or 0)
                        load_ns = int(chunk.get("load_duration", 0) or 0)
                        metrics.load_duration_ms = load_ns / 1_000_000.0
                        if eval_ns > 0 and metrics.completion_tokens > 0:
                            metrics.tokens_per_sec = metrics.completion_tokens / (eval_ns / 1_000_000_000.0)
                        else:
                            metrics.tokens_per_sec = live_tps
                        break

        metrics.content = "".join(content_parts)
        metrics.thinking = "".join(thinking_parts)
        metrics.tool_calls = collected_tool_calls
        metrics.elapsed_sec = time.perf_counter() - start_time
        return metrics
