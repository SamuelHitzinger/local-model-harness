"""Conversation primitives.

These types are deliberately independent of any wire format. Providers translate
them to/from their API (OpenAI chat format, prompted text, ...).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


class ToolSpec(BaseModel):
    """A tool as advertised to the model (name + JSON-schema parameters)."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolCall(BaseModel):
    """A request from the model to invoke a tool."""

    id: str = Field(default_factory=new_call_id)
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Set when the model produced arguments we could not parse as a JSON object.
    parse_error: str | None = None

    def arguments_json(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False)


class Message(BaseModel):
    role: Role
    content: str = ""
    # Chain-of-thought produced by reasoning models, kept separate from content.
    reasoning: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    # For role == "tool": which call this is the result of, and the tool name.
    tool_call_id: str | None = None
    name: str | None = None

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str = "", **kw: Any) -> Message:
        return cls(role="assistant", content=content, **kw)

    @classmethod
    def tool(cls, call: ToolCall, content: str) -> Message:
        return cls(role="tool", content=content, tool_call_id=call.id, name=call.name)


class Conversation(BaseModel):
    """An ordered list of messages plus an optional system prompt."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    system: str | None = None
    messages: list[Message] = Field(default_factory=list)

    def add(self, message: Message) -> Message:
        self.messages.append(message)
        return message

    def extend(self, messages: list[Message]) -> None:
        self.messages.extend(messages)

    def last(self) -> Message | None:
        return self.messages[-1] if self.messages else None
