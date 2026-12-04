"""Incremental splitter that routes streamed text into channels by tags.

Example: with rules ``<think>…</think> -> reasoning`` and
``<tool_call>…</tool_call> -> tool``, the stream

    "<think>hmm</think>Sure.<tool_call>{...}</tool_call>"

becomes ``[(reasoning, "hmm"), (text, "Sure."), (tool, "{...}")]`` even when tags
are split across arbitrary chunk boundaries. Text that *might* be the start of a
tag is held back until it can be decided, so tags never leak to the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Channel(StrEnum):
    TEXT = "text"
    REASONING = "reasoning"
    TOOL = "tool"
    # Discarded text (e.g. end-of-turn tokens leaked by servers run with --special).
    DROP = "drop"
    # Zero-width marker: a reasoning close tag appeared without an open tag.
    REASONING_END = "reasoning_end"


@dataclass(frozen=True)
class TagRule:
    open: str
    close: str
    channel: Channel
    # If True the open/close tags themselves are kept inside the channel text
    # (useful for tool formats whose parser needs to see the delimiters).
    keep_tags: bool = False


class TagStreamSplitter:
    def __init__(self, rules: list[TagRule], *, start_rule: TagRule | None = None) -> None:
        self.rules = rules
        self._buf = ""
        self._active: TagRule | None = start_rule
        self._seen_any_open = start_rule is not None
        # Close tags of reasoning rules that appeared without a matching open tag
        # (a chat template pre-opened the block). Recorded for the assembler.
        self.stray_reasoning_close = False

    @property
    def channel(self) -> Channel:
        return self._active.channel if self._active else Channel.TEXT

    def feed(self, chunk: str) -> list[tuple[Channel, str]]:
        self._buf += chunk
        out: list[tuple[Channel, str]] = []
        while self._buf:
            if self._active is None:
                if not self._step_outside(out):
                    break
            elif not self._step_inside(out):
                break
        return _merge(out)

    def flush(self) -> list[tuple[Channel, str]]:
        out: list[tuple[Channel, str]] = []
        if self._buf:
            out.append((self.channel, self._buf))
            self._buf = ""
        return _merge(out)

    # -- internals ---------------------------------------------------------

    def _step_outside(self, out: list[tuple[Channel, str]]) -> bool:
        """Look for the earliest open tag (or stray reasoning close tag)."""
        best: tuple[int, TagRule, bool] | None = None  # (pos, rule, is_stray_close)
        for rule in self.rules:
            pos = self._buf.find(rule.open)
            if pos != -1 and (best is None or pos < best[0]):
                best = (pos, rule, False)
            if rule.channel is Channel.REASONING:
                cpos = self._buf.find(rule.close)
                if cpos != -1 and (best is None or cpos < best[0]):
                    best = (cpos, rule, True)
        if best is None:
            # Emit everything except a suffix that could still become a tag.
            hold = self._holdback(self._buf, [t for r in self.rules for t in (r.open, r.close)])
            emit = self._buf[: len(self._buf) - hold]
            if emit:
                out.append((Channel.TEXT, emit))
            self._buf = self._buf[len(emit) :]
            return False
        pos, rule, stray = best
        if pos:
            out.append((Channel.TEXT, self._buf[:pos]))
        if stray:
            self.stray_reasoning_close = True
            out.append((Channel.REASONING_END, ""))
            self._buf = self._buf[pos + len(rule.close) :]
            return True
        self._seen_any_open = True
        self._active = rule
        self._buf = self._buf[pos + len(rule.open) :]
        if rule.keep_tags:
            out.append((rule.channel, rule.open))
        return True

    def _step_inside(self, out: list[tuple[Channel, str]]) -> bool:
        rule = self._active
        assert rule is not None
        pos = self._buf.find(rule.close)
        if pos == -1:
            hold = self._holdback(self._buf, [rule.close])
            emit = self._buf[: len(self._buf) - hold]
            if emit:
                out.append((rule.channel, emit))
            self._buf = self._buf[len(emit) :]
            return False
        body = self._buf[:pos]
        if rule.keep_tags:
            body += rule.close
        if body:
            out.append((rule.channel, body))
        self._buf = self._buf[pos + len(rule.close) :]
        self._active = None
        return True

    @staticmethod
    def _holdback(buf: str, tags: list[str]) -> int:
        """Length of the longest suffix of ``buf`` that is a proper prefix of a tag."""
        best = 0
        for tag in tags:
            for n in range(min(len(tag) - 1, len(buf)), best, -1):
                if buf.endswith(tag[:n]):
                    best = n
                    break
        return best


def _merge(parts: list[tuple[Channel, str]]) -> list[tuple[Channel, str]]:
    merged: list[tuple[Channel, str]] = []
    for ch, text in parts:
        if not text and ch is not Channel.REASONING_END:
            continue
        if merged and merged[-1][0] is ch and ch is not Channel.REASONING_END:
            merged[-1] = (ch, merged[-1][1] + text)
        else:
            merged.append((ch, text))
    return merged
