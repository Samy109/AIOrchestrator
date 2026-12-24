"""Async streaming Ollama client with native tool calling, live telemetry & model discovery."""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import httpx

from .models import OllamaModelInfo


class ToolsNotSupportedError(RuntimeError):
    """Raised when an Ollama model explicitly rejects tool-calling requests."""


class ToolCallStreamError(RuntimeError):
    """Raised when Ollama fails to parse a model's malformed tool-call arguments."""


class OllamaTransientError(RuntimeError):
    """A dropped connection, timeout or server-side failure that is worth retrying."""


class OllamaOfflineError(OllamaTransientError):
    """Nothing is listening at the configured Ollama URL."""


class ThinkingNotSupportedError(RuntimeError):
    """The model rejected the requested thinking setting."""


class ModelUnavailableError(RuntimeError):
    """The requested model is not installed."""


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
    prompt_eval_ms: float = 0.0
    elapsed_sec: float = 0.0
    truncated: bool = False  # Generation hit the context/output limit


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


def _error_from(status: int, body: str, model: str) -> RuntimeError:
    """Map an Ollama error to the exception that tells the agent loop how to react."""
    low = body.lower()
    if "does not support tools" in low:
        return ToolsNotSupportedError(f"Model '{model}' does not support tool calling")
    if "support thinking" in low or "think value" in low:
        return ThinkingNotSupportedError(f"Model '{model}' rejected the thinking setting: {body[:200]}")
    if _is_tool_parse_error(body):
        return ToolCallStreamError(body[:400])
    if status == 404 or ("model" in low and "not found" in low):
        return ModelUnavailableError(f"Model '{model}' is not installed in Ollama: {body[:200]}")
    message = f"Ollama error ({status}) for model '{model}': {body[:400]}"
    return OllamaTransientError(message) if status >= 500 else RuntimeError(message)


class _ThinkSplitter:
    """Separates inline <think>...</think> from content, even when a tag is split across chunks."""

    def __init__(self) -> None:
        self._thinking = False
        self._held = ""

    def feed(self, text: str) -> tuple[str, str]:
        content, thinking = "", ""
        text = self._held + text
        self._held = ""
        while text:
            tag = "</think>" if self._thinking else "<think>"
            before, found, after = text.partition(tag)
            if not found:
                hold = next((n for n in range(len(tag) - 1, 0, -1) if text.endswith(tag[:n])), 0)
                before = text[: len(text) - hold]
                self._held = text[len(text) - hold :]
            if self._thinking:
                thinking += before
            else:
                content += before
            if not found:
                break
            self._thinking = not self._thinking
            text = after
        return content, thinking

    def flush(self) -> tuple[str, str]:
        held, self._held = self._held, ""
        return ("", held) if self._thinking else (held, "")


def _keep_alive_value(raw: str) -> str | int:
    """Ollama needs bare numbers (0, -1, 300) as JSON numbers; durations like '10m' stay strings."""
    try:
        return int(raw.strip())
    except ValueError:
        return raw.strip() or "10m"


def _same_model(a: str, b: str) -> bool:
    return a == b or a.removesuffix(":latest") == b.removesuffix(":latest")


# Tokens read per step when a model is split between GPU and system RAM. Each step has to bring the part that sits in RAM
# to the GPU, so larger steps make that trip less often: 2.1x faster reading for a 95B model, at the same writing speed.
SPLIT_MODEL_BATCH = 2048


class OllamaClient:
    """Async client for the Ollama REST API, reusing one connection pool per event loop."""

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = ""
        self._ctx_cache: dict[str, int] = {}
        self._marks_cache: dict[str, Optional[tuple[str, str]]] = {}
        self._batch_cache: dict[str, Optional[int]] = {}
        self._http: Optional[httpx.AsyncClient] = None
        self._http_loop: Optional[asyncio.AbstractEventLoop] = None
        self.set_base_url(base_url)

    def set_base_url(self, base_url: str) -> None:
        url = base_url.strip().rstrip("/") or "http://localhost:11434"
        if "://" not in url:
            url = f"http://{url}"
        if url != self.base_url:
            self.base_url = url
            self._ctx_cache.clear()
            self._marks_cache.clear()
            self._batch_cache.clear()

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http is None or self._http.is_closed or self._http_loop is not loop:
            self._http = httpx.AsyncClient(timeout=8.0)
            self._http_loop = loop
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and self._http_loop is asyncio.get_running_loop():
            await self._http.aclose()
        self._http = None

    async def _fetch_context_length(self, model_name: str) -> Optional[int]:
        if model_name in self._ctx_cache:
            return self._ctx_cache[model_name]
        try:
            resp = await self._client().post(f"{self.base_url}/api/show", json={"model": model_name})
            resp.raise_for_status()
            info = resp.json().get("model_info") or {}
        except (httpx.HTTPError, ValueError):
            return None  # Not cached: the next refresh may succeed
        for key, value in info.items():
            if key.endswith(".context_length") and isinstance(value, int):
                self._ctx_cache[model_name] = value
                return value
        return None

    async def _thinking_marks(self, model: str) -> Optional[tuple[str, str]]:
        """The markers to send earlier thinking in, or None when Ollama passes it to the model by itself.

        Imported models often lack the "thinking" capability. Ollama then drops the thinking from the history
        without an error, and the model works everything out again on every turn."""
        if model in self._marks_cache:
            return self._marks_cache[model]
        try:
            resp = await self._client().post(f"{self.base_url}/api/show", json={"model": model})
            resp.raise_for_status()
            info = resp.json()
        except (httpx.HTTPError, ValueError):
            return None  # Not cached: the next turn may succeed
        capabilities = info.get("capabilities")
        marks = None
        if isinstance(capabilities, list) and "thinking" not in capabilities:
            marks = ("[THINK]", "[/THINK]") if "[THINK]" in str(info.get("template") or "") else ("<think>", "</think>")
        self._marks_cache[model] = marks
        return marks

    async def _with_thinking(self, model: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not any(m.get("thinking") for m in messages) or not (marks := await self._thinking_marks(model)):
            return messages
        start, end = marks
        out = []
        for m in messages:
            if thinking := m.get("thinking"):
                m = {k: v for k, v in m.items() if k != "thinking"}
                m["content"] = f"{start}{thinking.replace(start, '').replace(end, '')}{end}{m.get('content') or ''}"
            out.append(m)
        return out

    async def list_models(self, include_context: bool = True) -> list[OllamaModelInfo]:
        resp = await self._client().get(f"{self.base_url}/api/tags")
        resp.raise_for_status()
        models: list[OllamaModelInfo] = []
        for m in resp.json().get("models") or []:
            details = m.get("details") or {}
            ctx = details.get("context_length")
            models.append(
                OllamaModelInfo(
                    name=m.get("name") or "",
                    size_bytes=int(m.get("size") or 0),
                    parameter_size=str(details.get("parameter_size") or ""),
                    quantization=str(details.get("quantization_level") or ""),
                    family=str(details.get("family") or ""),
                    context_length=ctx if isinstance(ctx, int) and ctx > 0 else None,
                    capabilities=[str(c) for c in m.get("capabilities") or []],
                )
            )
        if include_context:
            # Older servers omit context_length from /api/tags
            unknown = [m for m in models if m.context_length is None]
            for m, ctx in zip(unknown, await asyncio.gather(*(self._fetch_context_length(m.name) for m in unknown))):
                m.context_length = ctx
        return sorted((m for m in models if m.name), key=lambda m: m.name.lower())

    async def _running(self) -> list[dict[str, Any]]:
        try:
            resp = await self._client().get(f"{self.base_url}/api/ps", timeout=3.0)
            resp.raise_for_status()
            return [m for m in resp.json().get("models") or [] if m.get("name")]
        except (httpx.HTTPError, ValueError):
            return []

    async def list_running_models(self) -> list[str]:
        return [m["name"] for m in await self._running()]

    async def _batch_size(self, model: str) -> Optional[int]:
        """The batch size to ask for, or None for Ollama's default. Known once Ollama has placed the model, and then
        kept, because every change makes Ollama load the model again."""
        if model not in self._batch_cache:
            loaded = next((m for m in await self._running() if _same_model(m["name"], model)), None)
            if loaded is None:
                return None
            on_gpu, total = int(loaded.get("size_vram") or 0), int(loaded.get("size") or 0)
            self._batch_cache[model] = SPLIT_MODEL_BATCH if 0 < on_gpu < total else None
        return self._batch_cache[model]

    async def unload_other_models(self, keep_model: str) -> list[str]:
        """Unload every other resident model and wait for its VRAM to be released."""
        unloaded: list[str] = []
        for name in await self.list_running_models():
            if _same_model(name, keep_model):
                continue
            try:
                await self._client().post(
                    f"{self.base_url}/api/generate", json={"model": name, "keep_alive": 0}, timeout=15.0
                )
                unloaded.append(name)
            except httpx.HTTPError:
                continue
        for _ in range(25 if unloaded else 0):
            if not set(unloaded) & set(await self.list_running_models()):
                break
            await asyncio.sleep(0.2)
        return unloaded

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        num_ctx: int = 16384,
        temperature: float = 0.35,
        keep_alive: str = "10m",
        think: str = "",
        schema: Optional[dict[str, Any]] = None,
        on_token: Optional[TokenCallback] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> StreamMetrics:
        """Stream a chat completion (with optional native tool calling) from Ollama."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": await self._with_thinking(model, messages),
            "stream": True,
            "keep_alive": _keep_alive_value(keep_alive),
            "options": {
                "num_ctx": int(num_ctx),
                "temperature": float(temperature),
                "repeat_penalty": 1.05,
                "repeat_last_n": 256,
                "num_predict": int(num_ctx),  # Backstop against endless generation
            },
        }
        if batch := await self._batch_size(model):
            payload["options"]["num_batch"] = batch
        if tools:
            payload["tools"] = tools
        if schema:
            payload["format"] = schema
        if think:
            payload["think"] = False if think == "off" else think

        metrics = StreamMetrics()
        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        token_chunks = 0
        next_loop_check = 40
        live_tps = 0.0
        finished = False
        recent_ticks: deque[tuple[float, int]] = deque()
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        splitter = _ThinkSplitter()

        async def notify(content: str, thinking: str, phase: str) -> None:
            if on_token:
                res = on_token(content, thinking, live_tps, token_chunks, phase)
                if asyncio.iscoroutine(res):
                    await res

        await notify("", "", "loading_model")
        timeout = httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=10.0)
        try:
            async with self._client().stream(
                "POST", f"{self.base_url}/api/chat", json=payload, timeout=timeout
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _error_from(resp.status_code, body, model)

                async for line in resp.aiter_lines():
                    if cancel_event and cancel_event.is_set():
                        raise asyncio.CancelledError("Run stopped by user")
                    try:
                        chunk = json.loads(line) if line else {}
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise _error_from(500, str(chunk["error"]), model)

                    msg = chunk.get("message") or {}
                    content, inline_thinking = splitter.feed(msg.get("content") or "")
                    thinking = (msg.get("thinking") or "") + inline_thinking
                    if chunk.get("done"):
                        tail_content, tail_thinking = splitter.flush()
                        content += tail_content
                        thinking += tail_thinking
                    raw_calls = [tc for tc in msg.get("tool_calls") or [] if isinstance(tc, dict)]

                    if content or thinking or raw_calls:
                        now = time.perf_counter()
                        if first_token_time is None:
                            first_token_time = now
                            metrics.ttft_ms = (now - start_time) * 1000.0
                        if content:
                            content_parts.append(content)
                        if thinking:
                            thinking_parts.append(thinking)
                        metrics.tool_calls.extend(_parse_tool_call_item(tc) for tc in raw_calls)
                        token_chunks += bool(content) + bool(thinking) + len(raw_calls)

                        if token_chunks >= next_loop_check:
                            next_loop_check = token_chunks + 40
                            parts, kind = (thinking_parts, "thinking") if thinking else (content_parts, "output")
                            if _detect_repetition_loop(_tail_text(parts, 2_800)):
                                raise RepetitionLoopError(f"Model '{model}' entered a verbatim {kind} repetition loop.")

                        # Rolling 1.5s window keeps the readout accurate and responsive
                        recent_ticks.append((now, token_chunks))
                        while len(recent_ticks) > 2 and recent_ticks[0][0] < now - 1.5:
                            recent_ticks.popleft()
                        span = now - recent_ticks[0][0]
                        if span > 0.05:
                            live_tps = (token_chunks - recent_ticks[0][1]) / span
                        await notify(
                            content,
                            thinking,
                            "calling_tool" if raw_calls else ("thinking" if thinking and not content else "generating"),
                        )

                    if chunk.get("done"):
                        finished = True
                        metrics.truncated = chunk.get("done_reason") == "length"
                        metrics.prompt_tokens = int(chunk.get("prompt_eval_count") or 0)
                        metrics.completion_tokens = int(chunk.get("eval_count") or token_chunks)
                        metrics.load_duration_ms = int(chunk.get("load_duration") or 0) / 1e6
                        metrics.prompt_eval_ms = int(chunk.get("prompt_eval_duration") or 0) / 1e6
                        eval_ns = int(chunk.get("eval_duration") or 0)
                        metrics.tokens_per_sec = metrics.completion_tokens / (eval_ns / 1e9) if eval_ns else live_tps
                        break
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaOfflineError(f"Cannot reach Ollama at {self.base_url}. Is it running?") from exc
        except httpx.TransportError as exc:
            raise OllamaTransientError(f"Connection to Ollama failed ({type(exc).__name__}): {exc}") from exc

        if not finished:
            raise OllamaTransientError("Ollama closed the stream before the response was complete.")
        metrics.content = "".join(content_parts)
        metrics.thinking = "".join(thinking_parts)
        metrics.elapsed_sec = time.perf_counter() - start_time
        return metrics


def _tail_text(parts: list[str], limit: int) -> str:
    """Join only as many trailing parts as needed, keeping long streams linear."""
    size = 0
    start = len(parts)
    while start > 0 and size < limit:
        start -= 1
        size += len(parts[start])
    return "".join(parts[start:])
