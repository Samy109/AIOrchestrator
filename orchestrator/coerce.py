"""Tolerant coercion of tool arguments: local models routinely send "false", "90/100" or "a.py, b.py"."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

_TRUE = {"true", "yes", "y", "1", "pass", "passed", "approve", "approved", "ok"}
_FALSE = {"false", "no", "n", "0", "fail", "failed", "reject", "rejected", "none", "null", ""}
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def as_bool(value: Any) -> Optional[bool]:
    """Return the boolean a model meant, or None when it is genuinely ambiguous."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower().rstrip(".!")
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
    return None


def as_int(value: Any) -> Optional[int]:
    """Return the first integer in value ("12", "12-40" and "90/100" all work), else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return int(value)
        except (ValueError, OverflowError):
            return None
    match = re.search(r"-?\d+", str(value))
    return int(match.group()) if match else None


def as_score(value: Any, default: int) -> int:
    if isinstance(value, float) and 0 < value < 1:
        value = value * 100
    score = as_int(value)
    return max(0, min(100, default if score is None else score))


def as_text(value: Any) -> str:
    """Stringify a text argument; objects become JSON, never a Python repr."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=False)
    return str(value)


def as_str_list(value: Any, *, split_commas: bool = False) -> list[str]:
    """Accept a real list, a JSON-encoded list, or a bulleted/newline (optionally comma) string."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                pass
        if isinstance(value, str):
            value = re.split(r"[\n,]" if split_commas else r"\n", text)
    elif isinstance(value, dict):
        value = list(value.values())
    elif not isinstance(value, (list, tuple)):
        value = [value]

    items: list[str] = []
    for raw in value:
        if isinstance(raw, dict):
            raw = next(
                (raw[k] for k in ("path", "description", "text", "issue", "title") if raw.get(k)),
                json.dumps(raw, ensure_ascii=False),
            )
        item = _BULLET_RE.sub("", "" if raw is None else str(raw)).strip()
        if item:
            items.append(item)
    return items
