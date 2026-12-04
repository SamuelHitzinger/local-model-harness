"""Keep conversations inside the model's context window.

Strategy, cheapest first:
1. Shrink old tool outputs (keep head + tail) outside the current turn.
2. Summarise whole older turns into one summary (needs a ``summarize`` callback),
   then drop them. Summaries are cached by the exact messages they replace, so a
   stateless client re-sending the same history (e.g. an OpenAI-API frontend)
   reuses them instead of paying for a new summary every turn. Cut points are
   sticky: an already-summarised cut is reused while the rest still fits, and a
   new cut leaves headroom so compaction doesn't run again on the next turn.
3. Drop the oldest messages (never splitting an assistant tool-call message
   from its results, always keeping the latest user message).

Token counts are estimated (chars / 3.5), which errs on the safe side.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from lmh.models.formatting import HARNESS
from lmh.protocol.messages import Message

CHARS_PER_TOKEN = 3.5
SUMMARY_HEADER = "Summary of the earlier part of this conversation (older messages were removed):"

# (previous summary or None, messages to fold in) -> new summary
Summarizer = Callable[[str | None, list[Message]], Awaitable[str]]


def estimate_tokens(messages: list[Message], system: str | None = None) -> int:
    chars = len(system or "")
    # Reasoning of earlier turns is normally not sent back (keep_reasoning="current_turn"
    # or "none"), so only the current turn's reasoning counts.
    current = _index_of_last_user(messages)
    for i, m in enumerate(messages):
        chars += len(m.content) + 16
        if i > current:
            chars += len(m.reasoning or "")
        chars += sum(len(c.name) + len(c.arguments_json()) for c in m.tool_calls)
    return int(chars / CHARS_PER_TOKEN)


class SummaryCache:
    """LRU of summaries keyed by a hash of the message prefix they replace."""

    def __init__(self, size: int = 64) -> None:
        self.size = size
        self._data: OrderedDict[str, str] = OrderedDict()

    def get(self, key: str) -> str | None:
        if key in self._data:
            self._data.move_to_end(key)
            return self._data[key]
        return None

    def put(self, key: str, summary: str) -> None:
        self._data[key] = summary
        self._data.move_to_end(key)
        while len(self._data) > self.size:
            self._data.popitem(last=False)


@dataclass
class Compaction:
    dropped: int
    summary: str | None
    cached: bool


class ContextManager:
    def __init__(
        self,
        context_window: int,
        *,
        reserve_tokens: int = 2048,
        old_tool_chars: int = 1500,
        summarize: Summarizer | None = None,
        cache: SummaryCache | None = None,
        headroom: float = 0.6,
    ):
        self.budget = max(context_window - reserve_tokens, 1024)
        self.old_tool_chars = old_tool_chars
        self.summarize = summarize
        self.cache = cache if cache is not None else SummaryCache()
        self.headroom = headroom

    # -- async entry point used by the agent ---------------------------------

    async def compact(
        self, messages: list[Message], system: str | None = None, tools_overhead: int = 0
    ) -> tuple[list[Message], Compaction | None]:
        budget = self.budget - tools_overhead
        if estimate_tokens(messages, system) <= budget:
            return messages, None
        msgs = self._shrink_old_tools(messages)
        if estimate_tokens(msgs, system) <= budget:
            return msgs, None
        if self.summarize is not None:
            result = await self._summarize(msgs, system, budget, tools_overhead)
            if result is not None:
                return result
        fitted = self.fit(msgs, system, tools_overhead)
        return fitted, Compaction(len(msgs) - len(fitted), None, False)

    async def _summarize(
        self, msgs: list[Message], system: str | None, budget: int, tools_overhead: int = 0
    ) -> tuple[list[Message], Compaction] | None:
        assert self.summarize is not None
        # Leading system messages stay; cut only at user-turn boundaries before the
        # latest user message so the current turn is always intact.
        start = 0
        while start < len(msgs) and msgs[start].role == "system":
            start += 1
        head, body = msgs[:start], msgs[start:]
        cuts = [i for i, m in enumerate(body) if _is_turn_start(m) and i > 0]
        if not cuts:
            return None
        last_user = max(i for i, m in enumerate(body) if _is_turn_start(m))
        cuts = [c for c in cuts if c <= last_user]
        keys = _prefix_keys(body)

        def assemble(summary: str, cut: int) -> list[Message]:
            return [*head, *with_summary(summary, body[cut:])]

        # 1) Reuse a cached cut if what follows it fits.
        for cut in cuts:
            cached = self.cache.get(keys[cut])
            if cached and estimate_tokens(assemble(cached, cut), system) <= budget:
                return assemble(cached, cut), Compaction(cut, cached, True)

        # 2) New cut: the earliest one leaving headroom for the next turns.
        target = int(budget * self.headroom)
        chosen = next(
            (c for c in cuts if estimate_tokens(body[c:], system) + 400 <= target), cuts[-1]
        )
        base_cut = max((c for c in cuts if c < chosen and self.cache.get(keys[c])), default=0)
        base = self.cache.get(keys[base_cut]) if base_cut else None
        try:
            summary = (await self.summarize(base, body[base_cut:chosen])).strip()
        except Exception:
            return None
        if not summary:
            return None
        self.cache.put(keys[chosen], summary)
        out = assemble(summary, chosen)
        if estimate_tokens(out, system) > budget:
            reserve = tools_overhead + estimate_tokens(head) + estimate_tokens([], summary) + 32
            rest = self.fit(body[chosen:], system, reserve)
            out = [*head, *with_summary(summary, rest)]
        return out, Compaction(chosen, summary, False)

    # -- deterministic fallback ---------------------------------------------

    def fit(
        self, messages: list[Message], system: str | None = None, tools_overhead: int = 0
    ) -> list[Message]:
        budget = self.budget - tools_overhead
        if estimate_tokens(messages, system) <= budget:
            return messages
        msgs = self._shrink_old_tools(messages)
        # Drop oldest groups (a user msg / assistant msg plus following tool results).
        while estimate_tokens(msgs, system) > budget:
            cut = _first_group_end(msgs)
            if cut is None or cut >= _index_of_last_user(msgs):
                break
            msgs = msgs[cut:]
        # A single long turn (e.g. many research calls): shrink its tool outputs too,
        # oldest first, keeping the latest one intact.
        current = _index_of_last_user(msgs)
        tool_idx = [i for i, m in enumerate(msgs) if m.role == "tool" and i > current][:-1]
        for i in tool_idx:
            if estimate_tokens(msgs, system) <= budget:
                break
            msgs = [*msgs[:i], self._shrink(msgs[i]), *msgs[i + 1 :]]
        return msgs

    def _shrink_old_tools(self, messages: list[Message]) -> list[Message]:
        last_user = _index_of_last_user(messages)
        return [
            self._shrink(m) if (m.role == "tool" and i < last_user) else m
            for i, m in enumerate(messages)
        ]

    def _shrink(self, m: Message) -> Message:
        if len(m.content) <= self.old_tool_chars:
            return m
        half = self.old_tool_chars // 2
        content = m.content[:half] + "\n[... older tool output elided ...]\n" + m.content[-half:]
        return m.model_copy(update={"content": content})


def with_summary(summary: str, msgs: list[Message]) -> list[Message]:
    """Put the summary at the start of the first kept (user) message. Not a system
    message: that would change the system prompt and invalidate the server's prompt
    cache for the system prompt and tool definitions."""
    text = f"[harness] {SUMMARY_HEADER}\n{summary}"
    if msgs and msgs[0].role == "user":
        first = msgs[0]
        return [
            first.model_copy(update={"content": f"{text}\n\n---\n\n{first.content}"}),
            *msgs[1:],
        ]
    return [Message.user(text), *msgs]


def _prefix_keys(msgs: list[Message]) -> list[str]:
    """keys[i] identifies msgs[:i] (rolling hash, so computing all is linear)."""
    keys = [""]
    h = hashlib.sha256()
    for m in msgs:
        h.update(m.role.encode())
        h.update(m.content.encode())
        for c in m.tool_calls:
            h.update(c.name.encode())
            h.update(c.arguments_json().encode())
        h.update(b"\x00")
        keys.append(h.copy().hexdigest())
    return keys


def render_transcript(messages: list[Message], tool_chars: int = 1200) -> str:
    """Plain-text transcript used as summariser input."""
    lines = []
    for m in messages:
        if m.role == "tool":
            out = m.content if len(m.content) <= tool_chars else m.content[:tool_chars] + " …"
            lines.append(f"TOOL RESULT ({m.name or 'tool'}): {out}")
        elif m.role == "assistant":
            calls = "; ".join(f"{c.name}({c.arguments_json()})" for c in m.tool_calls)
            if m.content:
                lines.append(f"ASSISTANT: {m.content}")
            if calls:
                lines.append(f"ASSISTANT CALLED: {calls}")
        else:
            lines.append(f"{m.role.upper()}: {m.content}")
    return "\n".join(lines)


def _is_turn_start(m: Message) -> bool:
    """A real user message (harness notes like revision requests belong to the turn)."""
    return m.role == "user" and m.name != HARNESS


def _index_of_last_user(msgs: list[Message]) -> int:
    return max((i for i, m in enumerate(msgs) if _is_turn_start(m)), default=0)


def _first_group_end(msgs: list[Message]) -> int | None:
    """Index after the first message and any tool results that belong to it."""
    if not msgs:
        return None
    i = 1
    while i < len(msgs) and msgs[i].role == "tool":
        i += 1
    return i
