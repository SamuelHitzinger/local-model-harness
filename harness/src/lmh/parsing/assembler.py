"""Assemble one model response from a stream of raw deltas.

The assembler is where "any model" compatibility lives. It accepts *both*:

* structured deltas from servers that already split reasoning / tool calls
  (``reasoning_content``, ``tool_calls`` in OpenAI format), and
* raw text that still contains ``<think>`` blocks or textual tool calls,

and always produces the same clean events: reasoning deltas, text deltas, and a
final list of tool calls.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from lmh.parsing.splitter import Channel, TagRule, TagStreamSplitter
from lmh.parsing.toolcalls import _make_call, extract_tool_calls, parse_tool_block
from lmh.protocol.events import (
    Done,
    ProviderEvent,
    ReasoningDelta,
    TextDelta,
    ToolCallsReady,
    Usage,
)
from lmh.protocol.messages import Message, ToolCall

# Delimiters that open a tool call in text. Content after them is withheld from
# the visible text stream and parsed at the end of the response.
TOOL_TAGS: list[TagRule] = [
    TagRule("<tool_call>", "</tool_call>", Channel.TOOL, keep_tags=True),
    TagRule("<|tools_prefix|>", "<|tools_suffix|>", Channel.TOOL, keep_tags=True),
    TagRule("[TOOL_CALLS]", "\x00never\x00", Channel.TOOL, keep_tags=True),
    TagRule("<|python_tag|>", "\x00never\x00", Channel.TOOL, keep_tags=True),
]


# End-of-turn tokens of common chat templates. Servers that output special tokens
# (llama-server --special, needed to see Apertus' reasoning markers) may emit them;
# they and anything after them are dropped.
END_TOKENS: tuple[str, ...] = (
    "<|assistant_end|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|end|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|return|>",
)


@dataclass
class _NativeCall:
    id: str | None = None
    name: str = ""
    arguments: str = ""


@dataclass
class ResponseAssembler:
    reasoning_tags: list[tuple[str, str]] = field(default_factory=lambda: [("<think>", "</think>")])
    starts_in_reasoning: bool = False
    parse_text_tool_calls: bool = True
    known_tools: Iterable[str] | None = None
    end_tokens: Iterable[str] = END_TOKENS

    def __post_init__(self) -> None:
        rules = [TagRule(o, c, Channel.REASONING) for o, c in self.reasoning_tags]
        if self.parse_text_tool_calls:
            rules += TOOL_TAGS
        rules += [TagRule(t, "\x00never\x00", Channel.DROP) for t in self.end_tokens]
        start = rules[0] if (self.starts_in_reasoning and self.reasoning_tags) else None
        self._splitter = TagStreamSplitter(rules, start_rule=start)
        self._rules = rules
        self._preopened = start is not None  # until content or separated reasoning arrives
        self._known = list(self.known_tools) if self.known_tools is not None else None
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._tool_text: list[str] = []
        self._native: dict[int, _NativeCall] = {}

    # -- feeding -------------------------------------------------------------

    def feed_content(self, text: str) -> list[ProviderEvent]:
        self._preopened = False
        return self._route(self._splitter.feed(text))

    def feed_reasoning(self, text: str) -> list[ProviderEvent]:
        """Reasoning that the server already separated out."""
        if self._preopened:
            # The server parses reasoning itself, so the content that follows is the
            # answer, not the rest of a pre-opened reasoning block.
            self._splitter = TagStreamSplitter(self._rules)
            self._preopened = False
        self._reasoning.append(text)
        return [ReasoningDelta(text=text)]

    def feed_native_tool_call(self, delta: dict[str, Any]) -> None:
        """Accumulate an OpenAI-style streamed ``tool_calls[i]`` delta."""
        idx = delta.get("index", len(self._native))
        call = self._native.setdefault(idx, _NativeCall())
        if delta.get("id"):
            call.id = delta["id"]
        fn = delta.get("function") or {}
        if fn.get("name"):
            call.name += fn["name"]
        if fn.get("arguments") is not None:
            args = fn["arguments"]
            call.arguments += args if isinstance(args, str) else _dumps(args)

    def _route(self, parts: list[tuple[Channel, str]]) -> list[ProviderEvent]:
        events: list[ProviderEvent] = []
        for channel, text in parts:
            if channel is Channel.REASONING:
                self._reasoning.append(text)
                events.append(ReasoningDelta(text=text))
            elif channel is Channel.REASONING_END:
                # A chat template pre-opened the reasoning block; everything we
                # took for text so far was actually reasoning.
                if not self._reasoning and self._text:
                    self._reasoning, self._text = self._text, []
            elif channel is Channel.DROP:
                continue
            elif channel is Channel.TOOL:
                self._tool_text.append(text)
            else:
                self._text.append(text)
                events.append(TextDelta(text=text))
        return events

    def trim(self, channel: str, n: int) -> None:
        """Drop the last ``n`` characters of the text or reasoning seen so far (used
        to cut a repetition loop)."""
        parts = self._text if channel == "text" else self._reasoning
        joined = "".join(parts)
        parts[:] = [joined[: max(0, len(joined) - n)]] if n > 0 else parts

    # -- finishing -----------------------------------------------------------

    def finish(
        self, finish_reason: str | None = None, usage: Usage | None = None
    ) -> list[ProviderEvent]:
        events = self._route(self._splitter.flush())
        text = "".join(self._text)
        reasoning = "".join(self._reasoning)

        calls = self._native_calls()
        if not calls and self._tool_text:
            _, calls = extract_tool_calls("".join(self._tool_text), self._known)
            if not calls:  # delimited block we could not parse: show it as text
                text += "".join(self._tool_text)
        if not calls and self.parse_text_tool_calls and self._known:
            text, calls = extract_tool_calls(text, self._known)

        message = Message(
            role="assistant",
            content=text.strip(),
            reasoning=reasoning.strip() or None,
            tool_calls=calls,
        )
        if calls:
            events.append(ToolCallsReady(calls=calls))
            if finish_reason in (None, "stop"):
                finish_reason = "tool_calls"
        events.append(Done(message=message, finish_reason=finish_reason, usage=usage or Usage()))
        return events

    def _native_calls(self) -> list[ToolCall]:
        calls = []
        for idx in sorted(self._native):
            nc = self._native[idx]
            if not nc.name:
                continue
            call = _make_call(nc.name, nc.arguments, call_id=nc.id)
            calls.append(call)
        # Some servers put a whole textual call into the name/arguments fields.
        if len(calls) == 1 and calls[0].name.startswith("<tool_call>"):
            return parse_tool_block(calls[0].name.removeprefix("<tool_call>"), self._known)
        return calls


def _dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)
