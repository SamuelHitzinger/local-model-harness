"""ModelClient = profile + provider. The one place a request is built."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from lmh.models import formatting
from lmh.models.profile import ModelProfile, Sampling
from lmh.parsing.assembler import ResponseAssembler
from lmh.protocol.events import ProviderEvent, Usage
from lmh.protocol.messages import Message, ToolSpec
from lmh.providers.base import Provider, ProviderError

log = logging.getLogger(__name__)


class ModelClient:
    def __init__(self, profile: ModelProfile, provider: Provider) -> None:
        self.profile = profile
        self.provider = provider
        # Resolved tool strategy; "auto" starts native and may downgrade.
        self.tool_strategy = (
            profile.tool_mode if profile.tool_mode in ("prompted", "template") else "native"
        )

    def build_payload(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        sampling: Sampling | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = self.profile
        tools = tools if (tools and p.tool_mode != "off") else []
        prompted = bool(tools) and self.tool_strategy == "prompted"

        system_parts = [s for s in (p.system_prompt, system) if s]
        if prompted:
            system_parts.append(formatting.render_prompted_tools(tools))
        convert = formatting.to_prompted if prompted else formatting.to_native
        wire = convert([m for m in messages if m.role != "system"], p)
        # Leading system messages from the conversation are merged in, in order.
        system_parts = [m.content for m in messages if m.role == "system"] + system_parts
        if system_parts:
            wire.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})

        payload: dict[str, Any] = {"model": p.model, "messages": wire}
        payload.update(p.sampling.merged(sampling).to_payload())
        tmpl = dict(p.chat_template_kwargs)
        if tools and self.tool_strategy == "template":
            # The model's own chat template renders the tools; the server's tool
            # parser stays off and the harness parses calls from the text.
            tmpl["tools"] = [t.to_openai() for t in tools]
        elif tools and not prompted:
            payload["tools"] = [t.to_openai() for t in tools]
        if p.stop:
            payload["stop"] = p.stop

        if p.thinking is not None:
            tmpl.setdefault("enable_thinking", p.thinking)
        if p.reasoning_effort:
            payload["reasoning_effort"] = p.reasoning_effort
            tmpl.setdefault("reasoning_effort", p.reasoning_effort)
        if tmpl:
            payload["chat_template_kwargs"] = tmpl
        payload.update(p.extra_body)
        if extra:
            payload.update(extra)
        return payload

    async def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        sampling: Sampling | None = None,
        extra: dict[str, Any] | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        """Stream one model response as clean provider events (ends with ``Done``)."""
        try:
            async for ev in self._stream_once(messages, system, tools, sampling, extra):
                yield ev
        except _RetryPrompted:
            log.info("%s: server rejected native tools; switching to prompted", self.profile.name)
            self.tool_strategy = "prompted"
            async for ev in self._stream_once(messages, system, tools, sampling, extra):
                yield ev

    async def _stream_once(self, messages, system, tools, sampling, extra):
        payload = self.build_payload(
            messages, system=system, tools=tools, sampling=sampling, extra=extra
        )
        asm = ResponseAssembler(
            reasoning_tags=self.profile.reasoning_tags,
            starts_in_reasoning=self.profile.reasoning_starts_open,
            known_tools=[t.name for t in tools or []],
        )
        finish_reason: str | None = None
        usage = Usage()
        started = False
        try:
            async for d in self.provider.stream_chat(payload):
                started = True
                if d.reasoning:
                    for ev in asm.feed_reasoning(d.reasoning):
                        yield ev
                if d.content:
                    for ev in asm.feed_content(d.content):
                        yield ev
                for tc in d.tool_calls:
                    asm.feed_native_tool_call(tc)
                if d.finish_reason:
                    finish_reason = d.finish_reason
                if d.usage:
                    usage = d.usage
        except ProviderError as e:
            if (
                not started
                and "tools" in payload
                and self.profile.tool_mode == "auto"
                and e.looks_like_tools_unsupported
            ):
                raise _RetryPrompted from e
            raise
        for ev in asm.finish(finish_reason, usage):
            yield ev

    async def complete(self, messages: list[Message], **kw: Any) -> Message:
        """Non-streaming convenience: return the assembled assistant message."""
        result: Message | None = None
        async for ev in self.stream(messages, **kw):
            if ev.type == "done":
                result = ev.message
        assert result is not None
        return result


class _RetryPrompted(Exception):
    pass
