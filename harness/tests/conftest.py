from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from lmh.providers.base import Provider, RawDelta


class ScriptedProvider(Provider):
    """Replays scripted responses; each response is a list of RawDelta or a str."""

    name = "fake"

    def __init__(self, responses: list[list[RawDelta] | str], *, chunk: int = 3) -> None:
        self.responses = list(responses)
        self.payloads: list[dict[str, Any]] = []
        self.chunk = chunk

    async def list_models(self) -> list[str]:
        return ["fake-model"]

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[RawDelta]:
        self.payloads.append(payload)
        resp = self.responses.pop(0)
        if isinstance(resp, str):  # stream text in small chunks to stress the parser
            for i in range(0, len(resp), self.chunk):
                yield RawDelta(content=resp[i : i + self.chunk])
            yield RawDelta(finish_reason="stop")
        else:
            for d in resp:
                yield d


@pytest.fixture
def scripted():
    return ScriptedProvider
