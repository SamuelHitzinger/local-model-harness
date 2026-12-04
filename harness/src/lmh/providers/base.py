from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, Field

from lmh.protocol.events import Usage


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body

    @property
    def looks_like_tools_unsupported(self) -> bool:
        """Heuristic: did the server reject the request because of ``tools``?"""
        text = (self.body or str(self)).lower()
        return self.status in (400, 422, 500) and "tool" in text


class RawDelta(BaseModel):
    """One streamed chunk, as close to the wire as possible."""

    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None


class Provider(ABC):
    name: str

    @abstractmethod
    def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[RawDelta]:
        """Stream an OpenAI-shaped chat completion request."""

    @abstractmethod
    async def list_models(self) -> list[str]: ...

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None
