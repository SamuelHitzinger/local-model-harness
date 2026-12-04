"""Split documents into passages small enough for a reranker and a small model."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜÀ-Ý0-9\"'(\[])")
_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass
class Chunk:
    text: str
    source: int = 0  # index of the document it came from
    heading: str = ""  # nearest markdown heading above it
    meta: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        return f"{self.heading}: {self.text}" if self.heading else self.text


def chunk_text(text: str, *, source: int = 0, target: int = 700, limit: int = 1100) -> list[Chunk]:
    """Greedy paragraph packing; long paragraphs are split at sentence boundaries."""
    chunks: list[Chunk] = []
    heading = ""
    buf: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal buf, size
        if buf:
            chunks.append(Chunk(" ".join(buf).strip(), source, heading))
        buf, size = [], 0

    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        m = _HEADING.match(para.splitlines()[0])
        if m:
            flush()
            heading = m.group(1).strip()
            para = "\n".join(para.splitlines()[1:]).strip()
            if not para:
                continue
        pieces = [para] if len(para) <= limit else _split_long(para, target)
        for piece in pieces:
            if size and size + len(piece) > target:
                flush()
            buf.append(piece)
            size += len(piece)
    flush()
    return [c for c in chunks if len(c.text) >= 40 or len(chunks) == 1]


def _split_long(para: str, target: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for sent in _SENTENCE.split(para):
        if cur and len(cur) + len(sent) > target:
            out.append(cur)
            cur = ""
        cur = f"{cur} {sent}".strip()
        while len(cur) > target * 1.6:  # no sentence breaks: hard split
            out.append(cur[:target])
            cur = cur[target:]
    if cur:
        out.append(cur)
    return out
