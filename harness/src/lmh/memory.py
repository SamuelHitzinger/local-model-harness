"""Long-term memory: saved facts plus the user's own notes/documents.

* Facts live in ``<data_dir>/memory.jsonl`` (written by the ``remember`` tool).
* Knowledge dirs (``[retrieval] knowledge_dirs``) are folders of .md/.txt files,
  chunked and indexed in memory; the index refreshes when files change.

``MemoryStore.relevant()`` is what the agent uses to attach memories to a user
message automatically, so small models don't have to remember to call ``recall``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lmh.retrieval import Chunk, Ranker, chunk_text, tokenize

NOTE_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".org"}
MAX_NOTE_BYTES = 2_000_000


@dataclass
class Hit:
    text: str
    source: str  # "memory" or a notes path
    score: float
    neural: bool = False  # score is a reranker logit (> 0 = relevant), not BM25

    def render(self) -> str:
        return self.text if self.source == "memory" else f"[{self.source}] {self.text}"


class MemoryStore:
    def __init__(
        self,
        data_dir: Path,
        knowledge_dirs: list[Path] | None = None,
        ranker: Ranker | None = None,
    ) -> None:
        self.path = Path(data_dir).expanduser() / "memory.jsonl"
        self.knowledge_dirs = [Path(d).expanduser() for d in knowledge_dirs or []]
        self.ranker = ranker or Ranker()
        self._index: list[Chunk] = []
        self._index_key: tuple[tuple[str, float], ...] = ()

    # -- facts ---------------------------------------------------------------

    def facts(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def add(self, fact: str, tags: list[str] | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "fact": fact.strip(),
            "tags": tags or [],
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with self.path.open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def fact_text(e: dict[str, Any]) -> str:
        tags = f" [{', '.join(e['tags'])}]" if e.get("tags") else ""
        return f"{e['fact']}{tags} (saved {e.get('at', '?')[:10]})"

    # -- notes ---------------------------------------------------------------

    def notes(self) -> list[Chunk]:
        files = []
        for d in self.knowledge_dirs:
            if d.is_dir():
                files += [
                    f for f in d.rglob("*")
                    if f.suffix.lower() in NOTE_SUFFIXES and f.is_file()
                    and not any(p.startswith(".") for p in f.relative_to(d).parts)
                ]  # fmt: skip
        key = tuple(sorted((str(f), f.stat().st_mtime) for f in files))
        if key != self._index_key:
            chunks: list[Chunk] = []
            for f in files:
                if f.stat().st_size > MAX_NOTE_BYTES:
                    continue
                text = f.read_text(errors="replace")
                for c in chunk_text(text):
                    c.meta["path"] = str(f)
                    chunks.append(c)
            self._index, self._index_key = chunks, key
        return self._index

    # -- search --------------------------------------------------------------

    async def search(
        self, query: str, *, k: int = 5, facts: bool = True, notes: bool = True
    ) -> list[Hit]:
        docs: list[tuple[str, str]] = []
        if facts:
            docs += [(self.fact_text(e), "memory") for e in self.facts()]
        if notes:
            docs += [(c.render(), _short(c.meta["path"])) for c in self.notes()]
        if not docs or not query.strip():
            return []
        ranked, neural = await self.ranker.rank_scored(query, [d[0] for d in docs])
        return [Hit(docs[i][0], docs[i][1], s, neural) for i, s in ranked[:k]]

    async def relevant(
        self, query: str, *, k: int = 4, always_all_facts_below: int = 12
    ) -> list[Hit]:
        """What to attach to a user message: all facts when there are only a few
        (cheap, and personal facts are broadly useful), plus notes that clear a
        relevance floor."""
        hits: list[Hit] = []
        facts = self.facts()
        if 0 < len(facts) <= always_all_facts_below:
            hits += [Hit(self.fact_text(e), "memory", 0.0) for e in facts]
            search_facts = False
        else:
            search_facts = bool(facts)
        found = await self.search(query, k=k, facts=search_facts, notes=bool(self.knowledge_dirs))
        # Reranker logit: > 0 = relevant. BM25 scores aren't calibrated; require real
        # term overlap instead.
        hits += [h for h in found if (h.score > 0.0 if h.neural else _overlap_ok(query, h.text))]
        return hits


def _overlap_ok(query: str, text: str) -> bool:
    q = set(tokenize(query))
    hit = len(q & set(tokenize(text)))
    return hit >= 2 or (hit >= 1 and len(q) <= 2)


def _short(path: str) -> str:
    p = Path(path)
    return f"{p.parent.name}/{p.name}" if p.parent.name else p.name
