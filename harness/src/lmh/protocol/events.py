"""Streaming events.

Two layers emit events:

* Providers emit ``ProviderEvent`` while a single model response streams in.
* The agent loop emits ``AgentEvent`` (a superset) across a multi-step run that
  may include tool executions.

Every event has a ``type`` discriminator so they serialize cleanly to SSE/JSON.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from lmh.protocol.messages import Message, ToolCall


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


# --- provider-level -----------------------------------------------------------


class TextDelta(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ReasoningDelta(BaseModel):
    type: Literal["reasoning"] = "reasoning"
    text: str


class ToolCallsReady(BaseModel):
    """All tool calls of one model response, emitted once they are complete."""

    type: Literal["tool_calls"] = "tool_calls"
    calls: list[ToolCall]


class Done(BaseModel):
    """End of one model response. ``message`` is the fully assembled reply."""

    type: Literal["done"] = "done"
    message: Message
    finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)


ProviderEvent = Annotated[
    TextDelta | ReasoningDelta | ToolCallsReady | Done, Field(discriminator="type")
]


# --- agent-level --------------------------------------------------------------


class StepStart(BaseModel):
    type: Literal["step"] = "step"
    step: int


class ToolStarted(BaseModel):
    type: Literal["tool_start"] = "tool_start"
    call: ToolCall


class ToolFinished(BaseModel):
    type: Literal["tool_end"] = "tool_end"
    call: ToolCall
    output: str
    is_error: bool = False
    duration_s: float = 0.0


class TurnComplete(BaseModel):
    """The agent finished: ``message`` is the final assistant answer."""

    type: Literal["turn_complete"] = "turn_complete"
    message: Message
    new_messages: list[Message]
    steps: int
    usage: Usage = Field(default_factory=Usage)


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


AgentEvent = Annotated[
    TextDelta
    | ReasoningDelta
    | ToolCallsReady
    | Done
    | StepStart
    | ToolStarted
    | ToolFinished
    | TurnComplete
    | ErrorEvent,
    Field(discriminator="type"),
]
