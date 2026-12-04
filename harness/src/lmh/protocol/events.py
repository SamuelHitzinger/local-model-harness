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
    prompt_tokens: int = 0  # includes cached_tokens
    completion_tokens: int = 0
    # Server-reported details when available (llama-server, some OpenAI-compatible APIs):
    cached_tokens: int = 0  # prompt tokens served from the KV/prompt cache
    prompt_ms: float = 0.0  # time spent processing the (uncached) prompt
    gen_ms: float = 0.0  # time spent generating
    requests: int = 0  # model requests summed into this usage

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else None

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            prompt_ms=self.prompt_ms + other.prompt_ms,
            gen_ms=self.gen_ms + other.gen_ms,
            requests=self.requests + other.requests,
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
    # The user's message as the model saw it (e.g. with recalled memories attached), if it
    # differs from the input. Store it in place of the original to keep prompt caching.
    user_message: Message | None = None


class PlanUpdated(BaseModel):
    """The model created or updated its task plan (``update_plan`` tool)."""

    type: Literal["plan"] = "plan"
    steps: list[dict[str, str]]


class MemoryRecalled(BaseModel):
    """Memories / notes the harness attached to the user's message."""

    type: Literal["memory"] = "memory"
    items: list[str]


class ContextCompacted(BaseModel):
    """Older messages were replaced by a summary (or dropped) to fit the context."""

    type: Literal["compacted"] = "compacted"
    dropped_messages: int
    summary: str | None = None
    cached: bool = False


class Verification(BaseModel):
    """Result of checking a draft answer; ``ok=False`` means the agent revises it."""

    type: Literal["verify"] = "verify"
    ok: bool
    problems: list[str] = Field(default_factory=list)
    draft: str = ""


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
    | PlanUpdated
    | MemoryRecalled
    | ContextCompacted
    | Verification
    | ErrorEvent,
    Field(discriminator="type"),
]
