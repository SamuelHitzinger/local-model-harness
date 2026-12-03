"""OpenAI-compatible chat completions over HTTP (streaming SSE)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from lmh.protocol.events import Usage
from lmh.providers.base import Provider, ProviderError, RawDelta


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        name: str,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=hdrs,
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    async def list_models(self) -> list[str]:
        try:
            r = await self._client.get("/models", timeout=httpx.Timeout(15.0, connect=4.0))
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(
                f"{self.name}: cannot list models at {self.base_url}: {type(e).__name__} {e}".strip()
            ) from e
        return [m["id"] for m in r.json().get("data", [])]

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[RawDelta]:
        body = {**payload, "stream": True}
        body.setdefault("stream_options", {"include_usage": True})
        try:
            async with self._client.stream("POST", "/chat/completions", json=body) as resp:
                if resp.status_code >= 400:
                    text = (await resp.aread()).decode(errors="replace")
                    raise ProviderError(
                        f"{self.name}: HTTP {resp.status_code}: {text[:500]}",
                        status=resp.status_code,
                        body=text,
                    )
                async for line in resp.aiter_lines():
                    delta = _parse_sse_line(line)
                    if delta is _STOP:
                        break
                    if delta is not None:
                        yield delta
        except httpx.HTTPError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e

    async def aclose(self) -> None:
        await self._client.aclose()


_STOP = RawDelta()


def _parse_sse_line(line: str) -> RawDelta | None:
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return _STOP
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        return None
    if "error" in chunk:
        err = chunk["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        raise ProviderError(f"stream error: {msg}", body=json.dumps(chunk))

    out = RawDelta()
    if chunk.get("usage"):
        u = chunk["usage"]
        out.usage = Usage(
            prompt_tokens=u.get("prompt_tokens") or 0,
            completion_tokens=u.get("completion_tokens") or 0,
        )
    for choice in chunk.get("choices") or []:
        d = choice.get("delta") or choice.get("message") or {}
        out.content = d.get("content") or None
        # llama.cpp / DeepSeek / vLLM use reasoning_content; Ollama/OpenRouter use reasoning.
        out.reasoning = d.get("reasoning_content") or d.get("reasoning") or None
        out.tool_calls = d.get("tool_calls") or []
        out.finish_reason = choice.get("finish_reason")
        break
    return out
