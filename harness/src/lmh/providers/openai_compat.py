"""OpenAI-compatible chat completions over HTTP (streaming SSE)."""

from __future__ import annotations

import contextlib
import json
import os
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
        # Skip helper models (lmh-runner marks rerankers/embedders with "kind").
        return [m["id"] for m in r.json().get("data", []) if m.get("kind", "chat") == "chat"]

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[RawDelta]:
        body = {**payload, "stream": True}
        body.setdefault("stream_options", {"include_usage": True})
        dump = _Dump.open(self.name, body)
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
                        if dump:
                            dump.add(delta)
                        yield delta
        except httpx.HTTPError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e
        finally:
            if dump:
                dump.close()

    async def aclose(self) -> None:
        await self._client.aclose()


_STOP = RawDelta()


class _Dump:
    """Debug aid: with ``LMH_DUMP_REQUESTS=path.jsonl`` every request body and the raw
    streamed reply are appended as one JSON line (for replaying against other servers)."""

    def __init__(self, path: str, provider: str, body: dict[str, Any]) -> None:
        self.path, self.provider, self.body = path, provider, body
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.finish: str | None = None
        self.usage: Usage | None = None

    @classmethod
    def open(cls, provider: str, body: dict[str, Any]) -> _Dump | None:
        path = os.environ.get("LMH_DUMP_REQUESTS")
        return cls(path, provider, body) if path else None

    def add(self, d: RawDelta) -> None:
        self.content.append(d.content or "")
        self.reasoning.append(d.reasoning or "")
        self.finish = d.finish_reason or self.finish
        self.usage = d.usage or self.usage

    def close(self) -> None:
        record = {
            "provider": self.provider,
            "request": self.body,
            "response": {
                "content": "".join(self.content),
                "reasoning": "".join(self.reasoning),
                "finish_reason": self.finish,
                "usage": self.usage.model_dump() if self.usage else None,
            },
        }
        with contextlib.suppress(OSError), open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _usage(u: dict[str, Any], t: dict[str, Any]) -> Usage:
    """OpenAI ``usage`` plus llama-server ``timings`` (cache hits, prefill/decode time)."""
    details = u.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or t.get("cache_n") or 0
    prompt = u.get("prompt_tokens") or ((t.get("prompt_n") or 0) + (t.get("cache_n") or 0))
    return Usage(
        prompt_tokens=prompt or 0,
        completion_tokens=u.get("completion_tokens") or t.get("predicted_n") or 0,
        cached_tokens=cached,
        prompt_ms=float(t.get("prompt_ms") or 0.0),
        gen_ms=float(t.get("predicted_ms") or 0.0),
        requests=1,
    )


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
    if chunk.get("usage") or chunk.get("timings"):
        out.usage = _usage(chunk.get("usage") or {}, chunk.get("timings") or {})
    for choice in chunk.get("choices") or []:
        d = choice.get("delta") or choice.get("message") or {}
        out.content = d.get("content") or None
        # llama.cpp / DeepSeek / vLLM use reasoning_content; Ollama/OpenRouter use reasoning.
        out.reasoning = d.get("reasoning_content") or d.get("reasoning") or None
        out.tool_calls = d.get("tool_calls") or []
        out.finish_reason = choice.get("finish_reason")
        break
    return out
