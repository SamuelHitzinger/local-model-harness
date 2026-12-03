"""Keep conversations inside the model's context window.

Strategy (cheap, deterministic, no extra model calls):
1. Shrink old tool outputs (keep head + tail) outside the current turn.
2. Drop the oldest whole exchanges, never splitting an assistant tool-call
   message from its tool results, and always keeping the latest user message.

Token counts are estimated (chars / 3.5); this errs on the safe side for most
tokenizers. Summarisation-based compaction can be added as another strategy.
"""

from __future__ import annotations

from lmh.protocol.messages import Message

CHARS_PER_TOKEN = 3.5


def estimate_tokens(messages: list[Message], system: str | None = None) -> int:
    chars = len(system or "")
    for m in messages:
        chars += len(m.content) + len(m.reasoning or "") + 16
        chars += sum(len(c.name) + len(c.arguments_json()) for c in m.tool_calls)
    return int(chars / CHARS_PER_TOKEN)


class ContextManager:
    def __init__(
        self, context_window: int, *, reserve_tokens: int = 2048, old_tool_chars: int = 1500
    ):
        self.budget = max(context_window - reserve_tokens, 1024)
        self.old_tool_chars = old_tool_chars

    def fit(
        self, messages: list[Message], system: str | None = None, tools_overhead: int = 0
    ) -> list[Message]:
        budget = self.budget - tools_overhead
        if estimate_tokens(messages, system) <= budget:
            return messages

        last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=0)
        msgs = [
            self._shrink(m) if (m.role == "tool" and i < last_user) else m
            for i, m in enumerate(messages)
        ]
        # Drop oldest groups (a user msg / assistant msg plus following tool results).
        while estimate_tokens(msgs, system) > budget:
            cut = _first_group_end(msgs)
            if cut is None or cut >= _index_of_last_user(msgs):
                break
            msgs = msgs[cut:]
        return msgs

    def _shrink(self, m: Message) -> Message:
        if len(m.content) <= self.old_tool_chars:
            return m
        half = self.old_tool_chars // 2
        content = m.content[:half] + "\n[... older tool output elided ...]\n" + m.content[-half:]
        return m.model_copy(update={"content": content})


def _index_of_last_user(msgs: list[Message]) -> int:
    return max((i for i, m in enumerate(msgs) if m.role == "user"), default=0)


def _first_group_end(msgs: list[Message]) -> int | None:
    """Index after the first message and any tool results that belong to it."""
    if not msgs:
        return None
    i = 1
    while i < len(msgs) and msgs[i].role == "tool":
        i += 1
    return i
