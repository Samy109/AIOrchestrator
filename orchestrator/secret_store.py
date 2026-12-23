"""Keeps the web search key out of config.json: encrypted for this Windows account, never logged or shown."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

from . import storage

_ENTROPY = b"ai-orchestrator web search"


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data: bytes, protect: bool) -> bytes:
    def blob(raw: bytes) -> _Blob:
        return _Blob(len(raw), ctypes.cast(ctypes.create_string_buffer(raw, len(raw)), ctypes.POINTER(ctypes.c_char)))

    source, entropy, out = blob(data), blob(_ENTROPY), _Blob()
    crypt = ctypes.windll.crypt32
    call = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 1, ctypes.byref(out)):
        raise OSError("Windows could not process the saved key.")
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(out.data, ctypes.c_void_p))


def _file() -> Path:
    return storage.DATA_DIR / "search_key.bin"


def can_save() -> bool:
    return os.name == "nt"


def save_key(key: str) -> None:
    """Store a key, or remove the stored one when it is empty."""
    if not key.strip():
        _file().unlink(missing_ok=True)
        return
    if not can_save():
        raise OSError("Set the TAVILY_API_KEY or OLLAMA_API_KEY environment variable instead: saving a key needs Windows.")
    storage.DATA_DIR.mkdir(parents=True, exist_ok=True)
    _file().write_bytes(_dpapi(key.strip().encode("utf-8"), protect=True))


def load_key() -> str:
    if can_save() and _file().is_file():
        try:
            return _dpapi(_file().read_bytes(), protect=False).decode("utf-8")
        except (OSError, ValueError):
            return ""  # Copied from another account or computer
    return (os.environ.get("TAVILY_API_KEY") or os.environ.get("OLLAMA_API_KEY") or "").strip()
