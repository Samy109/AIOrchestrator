"""Context-window budgeting: keeps a role's conversation inside num_ctx without thrashing the KV cache.

Messages are strictly append-only until the high-water mark is crossed. Compaction then goes down to a
*low*-water mark in one go, so Ollama's cached prefix is invalidated once per many turns instead of on
every turn. The caller must keep the returned list as its new history.

Tool messages carry a private "_meta" dict (tool, path, range, command) that never reaches the model.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

Message = dict[str, Any]
ReadKey = tuple[str, Optional[int], Optional[int]]

CHARS_PER_TOKEN = 3  # Conservative guess, used until the model has reported a real count
_LOW_WATER = 0.6
_NOTE_MARK = "\n\n## Progress So Far (earlier turns were condensed)\n"


def count_chars(messages: list[Message]) -> int:
    chars = 0
    for m in messages:
        chars += len(m.get("content") or "") + len(m.get("thinking") or "")
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return chars


def estimate_tokens(messages: list[Message], chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return int(count_chars(messages) / chars_per_token)


def measured_chars_per_token(chars: int, tokens: int) -> Optional[float]:
    """The real ratio for this model and text. None if the count cannot cover the whole prompt."""
    ratio = chars / tokens if tokens else 0.0
    return ratio if 1.0 <= ratio <= 8.0 else None


def message_budget(num_ctx: int) -> int:
    """History allowance: scales with the configured context, leaving room for tool schemas and the reply."""
    return max(1024, int(num_ctx * 0.75))


def char_share(num_ctx: int, fraction: float) -> int:
    """Characters corresponding to a fraction of the context window."""
    return int(num_ctx * CHARS_PER_TOKEN * fraction)


def tool_output_limit(num_ctx: int) -> int:
    """Largest single tool result, so that one file read can never flood the window."""
    return max(3_000, min(char_share(num_ctx, 0.25), 120_000))


def clip(text: str, limit: int, note: str = "... [truncated]") -> str:
    return text if len(text) <= limit else f"{text[:max(0, limit)].rstrip()}\n{note}"


def clip_middle(text: str, limit: int) -> str:
    """Clip to limit, favouring the tail where compiler errors and test summaries live."""
    if len(text) <= limit:
        return text
    head = limit // 4
    return f"{text[:head]}\n... [middle of output truncated] ...\n{text[-(limit - head):]}"


def code_block(content: str, language: str = "") -> str:
    """Fence content with more backticks than it contains, so nested Markdown cannot break out."""
    longest = max((len(run) for run in re.findall(r"`{3,}", content)), default=2)
    fence = "`" * (longest + 1)
    return f"{fence}{language}\n{content}\n{fence}"


def for_model(messages: list[Message]) -> list[Message]:
    """Strip private keys before sending."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def _meta(m: Message) -> dict[str, Any]:
    return m.get("_meta") or {}


def _read_key(meta: dict[str, Any]) -> Optional[ReadKey]:
    if meta.get("tool") != "read_file":
        return None
    return (meta["path"].lower(), meta.get("start"), meta.get("end"))


def _supersede_stale(msgs: list[Message]) -> None:
    """Stub out reads that were later edited or repeated, and commands that were later re-run."""
    commands: set[str] = set()
    modified: set[str] = set()
    reads: set[ReadKey] = set()
    for m in reversed(msgs[2:]):
        meta = _meta(m)
        tool = meta.get("tool")
        if tool in ("write_file", "edit_file"):
            modified.add(meta["path"].lower())
        elif tool == "run_command":
            key = " ".join(meta["command"].lower().split())
            if key in commands and len(m["content"]) > 300:
                m["content"] = f"$ {meta['command']}\n[superseded by a newer run of the same command below]"
            commands.add(key)
        elif (rkey := _read_key(meta)) is not None:
            if (rkey[0] in modified or rkey in reads) and len(m["content"]) > 300:
                m["content"] = f"{meta['path']}: [superseded by a newer edit or read below]"
            reads.add(rkey)


def compact(
    messages: list[Message],
    num_ctx: int,
    *,
    chars_per_token: float = CHARS_PER_TOKEN,
    forget_read: Callable[[ReadKey], None] = lambda key: None,
    progress_note: str = "",
) -> list[Message]:
    """Return messages unchanged while under budget, else a condensed copy.

    messages[0] (system) and messages[1] (task) always survive. forget_read is called for each read
    whose content is no longer visible, so the caller can allow it to be read again."""
    def size(items: list[Message]) -> int:
        return estimate_tokens(items, chars_per_token)

    high = message_budget(num_ctx)
    if size(messages) <= high:
        return messages
    low = int(high * _LOW_WATER)
    msgs = [dict(m) for m in messages]

    def evict(m: Message) -> None:
        if (key := _read_key(_meta(m))) is not None:
            forget_read(key)

    def condense(items: list[Message]) -> None:
        for m in items:
            if m.get("role") == "tool" and len(m["content"]) > 1_200:
                evict(m)
                m["content"] = "[older tool output condensed; call the tool again if you need it]"

    _supersede_stale(msgs)
    if size(msgs) <= low:
        return msgs

    # Tool output goes before reasoning: a file is read again in seconds, a decision takes minutes to work out again
    condense(msgs[2:-14])
    if size(msgs) <= low:
        return msgs

    for m in msgs[2:-8]:
        m.pop("thinking", None)
    if size(msgs) <= low:
        return msgs

    # Prefer a generous recent window; shrink it only if the conversation still would not fit.
    for keep, target in ((14, low), (8, high), (4, high), (2, high)):
        condense(msgs[2:-keep])
        if size(msgs) <= target:
            return msgs
        dropped = False
        while len(msgs) - 2 > keep and size(msgs) > target:
            evict(msgs.pop(2))
            while len(msgs) > 2 and msgs[2].get("role") == "tool":  # never orphan tool results
                evict(msgs.pop(2))
            dropped = True
        if dropped and progress_note:
            base = msgs[1]["content"].split(_NOTE_MARK)[0]
            msgs[1]["content"] = base + _NOTE_MARK + progress_note
        if size(msgs) <= high:
            return msgs

    # Even the last exchange is too big: clip its bodies.
    for m in msgs[2:]:
        m.pop("thinking", None)
        evict(m)
        m["content"] = clip_middle(m.get("content") or "", int(high * chars_per_token) // 6)
    return msgs
