"""A scripted Ollama server speaking real HTTP, so tests cover the client as well as the engine."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Optional, Union


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"tool_calls": [{"function": {"name": name, "arguments": args}}]}


def text(content: str) -> dict[str, Any]:
    return {"content": content}


Reply = Union[dict[str, Any], int, str]  # message, HTTP status, or "drop" (cut the stream)


class FakeOllama:
    def __init__(
        self,
        script: Union[list[Reply], Callable[[dict[str, Any]], Reply]],
        models: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self.script = script
        self.models = models or [{"name": "m1", "capabilities": ["tools"]}]
        self.chats: list[dict[str, Any]] = []
        self.paths: list[str] = []

    async def __aenter__(self) -> "FakeOllama":
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.server.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode()
            path = head.split(" ")[1]
            self.paths.append(path)
            sizes = [int(h.split(":")[1]) for h in head.split("\r\n") if h.lower().startswith("content-length")]
            body = json.loads(await reader.readexactly(sizes[0])) if sizes else {}
            status, payload = 200, b"{}"
            if path == "/api/tags":
                payload = json.dumps({"models": self.models}).encode()
            elif path == "/api/ps":
                payload = b'{"models": []}'
            elif path == "/api/show":
                payload = json.dumps(next((m for m in self.models if m["name"] == body["model"]), {})).encode()
            elif path == "/api/chat":
                self.chats.append(body)
                reply = self.script(body) if callable(self.script) else self.script.pop(0)
                if isinstance(reply, int):
                    status, payload = reply, b'{"error": "model runner has unexpectedly stopped"}'
                elif reply == "no-think":
                    status, payload = 400, b'{"error": "\\"m1\\" does not support thinking"}'
                elif reply == "drop":
                    payload = json.dumps({"message": {"content": "partial"}}).encode() + b"\n"
                else:
                    done = {"done": True, "prompt_eval_count": 10, "eval_count": 5, "eval_duration": 10**8}
                    payload = b"".join(json.dumps(c).encode() + b"\n" for c in ({"message": reply}, done))
            header = f"HTTP/1.1 {status} X\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
            writer.write(header.encode() + payload)
            await writer.drain()
        finally:
            writer.close()
