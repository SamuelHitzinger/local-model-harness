"""Conversions between OpenAI chat payloads and harness types."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from lmh.models.profile import Sampling
from lmh.parsing.toolcalls import _make_call
from lmh.protocol.messages import Message, ToolCall, ToolSpec


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content parts; images are not supported yet
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def messages_from_openai(raw: list[dict[str, Any]]) -> list[Message]:
    out: list[Message] = []
    for m in raw:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        if role == "assistant":
            calls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                calls.append(
                    _make_call(fn.get("name", ""), fn.get("arguments", "{}"), tc.get("id"))
                )
            out.append(
                Message(
                    role="assistant",
                    content=_text(m.get("content")),
                    reasoning=m.get("reasoning_content") or m.get("reasoning"),
                    tool_calls=calls,
                )
            )
        elif role == "tool":
            out.append(
                Message(
                    role="tool",
                    content=_text(m.get("content")),
                    tool_call_id=m.get("tool_call_id"),
                    name=m.get("name"),
                )
            )
        else:
            out.append(Message(role=role, content=_text(m.get("content"))))
    # Fill tool names on results from the matching call (OpenAI omits them).
    names = {c.id: c.name for m in out for c in m.tool_calls}
    for m in out:
        if m.role == "tool" and not m.name:
            m.name = names.get(m.tool_call_id or "", "tool")
    return out


def tools_from_openai(raw: list[dict[str, Any]] | None) -> list[ToolSpec]:
    specs = []
    for t in raw or []:
        fn = t.get("function", t)
        specs.append(
            ToolSpec(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters=fn.get("parameters") or {"type": "object", "properties": {}},
            )
        )
    return specs


def sampling_from_openai(body: dict[str, Any]) -> Sampling:
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
    return Sampling(
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        top_k=body.get("top_k"),
        min_p=body.get("min_p"),
        presence_penalty=body.get("presence_penalty"),
        max_tokens=max_tokens,
        seed=body.get("seed"),
    )


def tool_calls_to_openai(calls: list[ToolCall]) -> list[dict[str, Any]]:
    return [
        {
            "index": i,
            "id": c.id,
            "type": "function",
            "function": {"name": c.name, "arguments": c.arguments_json()},
        }
        for i, c in enumerate(calls)
    ]


class ChunkWriter:
    """Builds ``chat.completion.chunk`` SSE lines."""

    def __init__(self, model: str) -> None:
        self.id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        self.model = model
        self.created = int(time.time())

    def chunk(self, delta: dict[str, Any], finish_reason: str | None = None, **extra: Any) -> str:
        data = {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            **extra,
        }
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    def completion(
        self, message: Message, finish_reason: str, usage: dict[str, int]
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": message.content or None}
        if message.reasoning:
            msg["reasoning_content"] = message.reasoning
        if message.tool_calls:
            msg["tool_calls"] = tool_calls_to_openai(message.tool_calls)
        return {
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": usage,
        }
