"""ModelClient = profile + provider. The one place a request is built."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

from lmh.models import formatting
from lmh.models.grammar import TOOL_FORMATS, json_grammar, tool_call_grammar
from lmh.models.profile import ModelProfile, Sampling
from lmh.models.schema_hints import hinted_parameters
from lmh.parsing.assembler import ResponseAssembler
from lmh.parsing.repetition import RepetitionGuard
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
        # Turned off if the server rejects the "grammar" field.
        self.grammar_enabled = profile.grammar
        self._grammar_cache: dict[tuple[str, ...], str] = {}
        # How to ask for JSON output (verifier etc.): "schema" = response_format,
        # "grammar" = GBNF, "none" = parse leniently. Template-strategy models run
        # with --special, where llama-server's json_schema parser chokes on the
        # end-of-turn token, so they start with the grammar. Downgraded on errors.
        self.json_mode = (
            "grammar" if self.tool_strategy == "template" and self.grammar_enabled else "schema"
        )

    def grammar_format(self, tools: list[ToolSpec] | None) -> str | None:
        """Tool-call syntax to constrain with a grammar, or None."""
        if not tools or not self.grammar_enabled or self.profile.tool_mode == "off":
            return None
        if self.tool_strategy == "prompted":
            return "hermes"
        if self.tool_strategy == "template" and self.profile.tool_format in TOOL_FORMATS:
            return self.profile.tool_format
        return None

    def json_output(self, name: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Request fields that constrain the reply to ``schema`` (per ``json_mode``)."""
        if self.json_mode == "schema":
            return {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": name, "schema": schema},
                }
            }
        if self.json_mode == "grammar":
            return {"grammar": json_grammar(schema)}
        return {}

    def downgrade_json_mode(self) -> bool:
        """Step to the next ``json_mode`` after a failure; False if none is left."""
        order = ["schema", "grammar", "none"]
        i = order.index(self.json_mode) + 1
        if i >= len(order):
            return False
        log.info(
            "%s: JSON output via %s failed; trying %s", self.profile.name, self.json_mode, order[i]
        )
        self.json_mode = order[i]
        return True

    def _grammar(
        self, fmt: str, tools: list[ToolSpec], calls: bool = True, starts_open: bool = False
    ) -> str:
        key = (fmt, str(calls), str(starts_open), *(t.model_dump_json() for t in tools))
        if key not in self._grammar_cache:
            p = self.profile
            self._grammar_cache[key] = tool_call_grammar(
                tools,
                fmt,
                p.reasoning_tags,
                reasoning_starts_open=p.reasoning_starts_open or starts_open,
                calls=calls,
            )
        return self._grammar_cache[key]

    def _rendered_tool(self, t: ToolSpec) -> dict[str, Any]:
        """The tool as the model sees it (grammars use the original)."""
        if not self.profile.schema_hints:
            return t.to_openai()
        return t.model_copy(update={"parameters": hinted_parameters(t.parameters)}).to_openai()

    def build_payload(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        sampling: Sampling | None = None,
        extra: dict[str, Any] | None = None,
        allow_calls: bool = True,
        thinking: bool | None = None,
        prefill_reasoning: bool = False,
    ) -> dict[str, Any]:
        """``allow_calls=False`` keeps the tools in the prompt (prompt-cache friendly) but
        asks for a text answer: tool_choice "none" natively, a text-only grammar otherwise."""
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

        prefill_reasoning = prefill_reasoning and bool(p.reasoning_tags)
        if prefill_reasoning:
            # Start the reply inside the model's reasoning block (vLLM continues the
            # final message): Apertus 8B skips reasoning when tools are offered otherwise.
            wire.append({"role": "assistant", "content": p.reasoning_tags[0][0]})
        payload: dict[str, Any] = {"model": p.model, "messages": wire}
        if prefill_reasoning:
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
            thinking = True
        payload.update(p.sampling.merged(sampling).to_payload())
        if "max_tokens" not in payload and p.max_output_tokens:
            payload["max_tokens"] = p.max_output_tokens
        tmpl = dict(p.chat_template_kwargs)
        if tools and self.tool_strategy == "template":
            # The model's own chat template renders the tools; the server's tool
            # parser stays off and the harness parses calls from the text.
            tmpl["tools"] = [self._rendered_tool(t) for t in tools]
        elif tools and not prompted:
            payload["tools"] = [self._rendered_tool(t) for t in tools]
            if not allow_calls:
                payload["tool_choice"] = "none"
        if p.stop:
            payload["stop"] = p.stop
        if fmt := self.grammar_format(tools):
            payload["grammar"] = self._grammar(
                fmt, tools, calls=allow_calls, starts_open=prefill_reasoning
            )

        if thinking is not None:  # an explicit per-request choice wins
            tmpl["enable_thinking"] = thinking
        elif p.thinking is not None:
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
        allow_calls: bool = True,
        thinking: bool | None = None,
        prefill_reasoning: bool = False,
    ) -> AsyncIterator[ProviderEvent]:
        """Stream one model response as clean provider events (ends with ``Done``).

        If the server rejects a feature before producing output (native tools in
        auto mode, or the grammar field), the client downgrades and retries.
        """
        for attempt in range(3):
            try:
                once = self._stream_once(
                    messages, system, tools, sampling, extra, allow_calls, thinking,
                    prefill_reasoning,
                )  # fmt: skip
                async with contextlib.aclosing(once):  # a caller leaving early closes the request
                    async for ev in once:
                        yield ev
                return
            except (_RetryPrompted, _RetryNoGrammar) as retry:
                if attempt == 2 or not isinstance(retry.__cause__, ProviderError):
                    raise retry.__cause__ from None  # downgrading didn't help
                if isinstance(retry, _RetryPrompted):
                    log.info("%s: server rejected native tools; using prompted", self.profile.name)
                    self.tool_strategy = "prompted"
                else:
                    log.info("%s: server rejected grammar; disabling it", self.profile.name)
                    self.grammar_enabled = False

    async def _stream_once(
        self, messages, system, tools, sampling, extra, allow_calls=True, thinking=None,
        prefill_reasoning=False,
    ):  # fmt: skip
        payload = self.build_payload(
            messages,
            system=system,
            tools=tools,
            sampling=sampling,
            extra=extra,
            allow_calls=allow_calls,
            thinking=thinking,
            prefill_reasoning=prefill_reasoning,
        )
        asm = ResponseAssembler(
            reasoning_tags=self.profile.reasoning_tags,
            starts_in_reasoning=self.profile.reasoning_starts_open or prefill_reasoning,
            known_tools=[t.name for t in tools or []],
        )
        finish_reason: str | None = None
        usage = Usage()
        started = False
        guards = (
            {"text": RepetitionGuard(), "reasoning": RepetitionGuard()}
            if self.profile.stop_repetition
            else {}
        )
        looped: str | None = None
        try:
            stream = self.provider.stream_chat(payload)
            async with contextlib.aclosing(stream):  # closing = the server stops generating
                async for d in stream:
                    started = True
                    evs = []
                    if d.reasoning:
                        evs += asm.feed_reasoning(d.reasoning)
                    if d.content:
                        evs += asm.feed_content(d.content)
                    for ev in evs:
                        yield ev
                        channel = ev.type if ev.type in ("text", "reasoning") else None
                        if channel and guards and guards[channel].feed(ev.text):
                            looped = channel
                            break  # nothing after the trigger
                    if looped:
                        # Leaving the stream closes the connection: the server stops too.
                        g = guards[looped]
                        log.warning(
                            "%s: cut a repetition loop (%d x %r)",
                            self.profile.name, g.repeats, g.unit[:40],
                        )  # fmt: skip
                        asm.trim(looped, g.excess_chars)
                        finish_reason = "repetition"
                        break
                    for tc in d.tool_calls:
                        asm.feed_native_tool_call(tc)
                    if d.finish_reason and not looped:
                        finish_reason = d.finish_reason
                    if d.usage:
                        # Some servers split usage and timings over chunks: keep what each has.
                        usage = Usage(
                            **{k: v or getattr(usage, k) for k, v in d.usage.model_dump().items()}
                        )
        except ProviderError as e:
            if (
                not started
                and "tools" in payload
                and self.profile.tool_mode == "auto"
                and e.looks_like_tools_unsupported
            ):
                raise _RetryPrompted from e
            from_caller = bool(extra and "grammar" in extra)  # e.g. the verifier's JSON
            if not started and "grammar" in payload and not from_caller and _mentions(e, "grammar"):
                raise _RetryNoGrammar from e
            raise
        if not usage.requests:
            usage = usage.model_copy(update={"requests": 1})  # count it even without usage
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


def _mentions(e: ProviderError, word: str) -> bool:
    return e.status in (400, 422) and word in (e.body or str(e)).lower()


class _RetryPrompted(Exception):
    pass


class _RetryNoGrammar(Exception):
    pass
