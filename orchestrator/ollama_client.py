"""Async streaming Ollama client with live telemetry & model discovery."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import httpx

from .models import OllamaModelInfo


@dataclass
class StreamMetrics:
    content: str = ""
    thinking: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_sec: float = 0.0
    ttft_ms: float = 0.0
    load_duration_ms: float = 0.0
    elapsed_sec: float = 0.0


TokenCallback = Callable[[str, str, float, int, str], Awaitable[None] | None]
# args: (delta_content, delta_thinking, live_tps, token_count, phase)


class OllamaClient:
    """Async client for local Ollama REST API with real-time token streaming."""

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

    async def stream_chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        num_ctx: int = 16384,
        temperature: float = 0.35,
        keep_alive: str = "10m",
        on_token: Optional[TokenCallback] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> StreamMetrics:
        """Stream a chat completion from Ollama and emit live tokens & speed metrics."""
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "keep_alive": keep_alive,
            "options": {
                "num_ctx": int(num_ctx),
                "temperature": float(temperature),
            },
        }

        metrics = StreamMetrics()
        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        token_chunks = 0
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        in_think_tag = False

        # Notify loading phase immediately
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
                    body = await resp.aread()
                    raise RuntimeError(
                        f"Ollama error ({resp.status_code}) for model '{model}': "
                        f"{body.decode('utf-8', errors='replace')[:400]}"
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
                        raise RuntimeError(f"Ollama stream error: {chunk['error']}")

                    msg = chunk.get("message") or {}
                    raw_content = msg.get("content") or ""
                    raw_thinking = msg.get("thinking") or ""

                    # Handle inline <think>...</think> tags if model puts them in content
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
                    if (delta_content or delta_thinking) and first_token_time is None:
                        first_token_time = now
                        metrics.ttft_ms = (first_token_time - start_time) * 1000.0

                    if delta_content:
                        content_parts.append(delta_content)
                        token_chunks += 1
                    if delta_thinking:
                        thinking_parts.append(delta_thinking)
                        token_chunks += 1

                    gen_elapsed = max((now - (first_token_time or now)), 0.001)
                    live_tps = token_chunks / gen_elapsed if first_token_time else 0.0
                    phase = "thinking" if (delta_thinking and not delta_content) else "generating"

                    if (delta_content or delta_thinking) and on_token:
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
        metrics.elapsed_sec = time.perf_counter() - start_time
        return metrics
