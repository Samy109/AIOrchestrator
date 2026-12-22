"""Recover tool calls that a model printed as plain text instead of emitting natively."""
from __future__ import annotations

import json
import re
from typing import Any, Collection, Optional

from .ollama_client import ToolCall

_TAGGED_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.DOTALL)
_FENCED_RE = re.compile(r"```(?:json|tool_call)?\s*\n?(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_XML_FN_RE = re.compile(r"<function=([\w.-]+)>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _from_json(raw: str, allowed: Collection[str]) -> Optional[ToolCall]:
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("function"), dict):
        data = data["function"]
    name = data.get("name")
    args = data.get("arguments", data.get("parameters"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(name, str) or name not in allowed or not isinstance(args, dict):
        return None
    return ToolCall(name=name, arguments=args)


def recover_tool_calls(text: str, allowed: Collection[str]) -> list[ToolCall]:
    """Parse tagged, XML-style, fenced or bare-JSON calls. Only names in `allowed` are accepted."""
    calls = [
        ToolCall(name=m.group(1), arguments=dict(_XML_PARAM_RE.findall(m.group(2))))
        for m in _XML_FN_RE.finditer(text)
        if m.group(1) in allowed
    ]
    if calls:
        return calls
    for pattern in (_TAGGED_RE, _FENCED_RE):
        calls = [c for raw in pattern.findall(text) if (c := _from_json(raw, allowed))]
        if calls:
            return calls
    bare = _from_json(text.strip(), allowed)
    return [bare] if bare else []
