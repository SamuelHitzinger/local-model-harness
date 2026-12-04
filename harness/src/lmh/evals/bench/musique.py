"""MuSiQue-Ans: multi-hop questions over a fixed set of paragraphs (Trivedi et al., 2022).

* Source: the original release file ``musique_ans_v1.0_dev.jsonl`` (2,417 items),
  mirrored on Hugging Face as ``voidful/MuSiQue`` and pinned to a revision. License
  of the dataset: CC BY 4.0 (StonyBrookNLP/musique).
* What it measures: multi-step research with a search tool. Each question needs 2-4
  hops (``2hop``, ``3hop1``, ... in the id; a sample keeps the mix) and MuSiQue was
  built so that single-hop shortcuts don't work. Every item comes with 20 Wikipedia
  paragraphs, the supporting ones plus retrieved distractors. They are the case's
  *frozen corpus*: no live web, so runs are repeatable and comparable.
* Setup: one tool for this case only, ``search_documents(query)``. It ranks the
  item's paragraphs with the harness ranker (BM25, then the reranker when one is
  configured, as the research tool does) and returns the top ``TOP_K``. No other
  harness tools (the planning tool stays, as for any multi-step task). The prompt is the question plus one sentence saying that
  documents are available.
* Grading: SQuAD-style normalization (lowercase, no punctuation or articles); the
  answer must contain the gold answer or one of its aliases as a whole-word span,
  and be at most 80 words (so listing every candidate doesn't pass).
* Pitfalls: containment is more lenient than exact match (``EM``) and stricter
  than token F1 for long answers; compare runs with each other, not with published
  EM/F1 numbers. Questions are answerable from the paragraphs, but the model may
  answer from memory; that counts as long as the answer is right.
"""

from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lmh.evals.bench.common import HF, BenchCase, BenchLoad, fetch_file, sample
from lmh.evals.checks import Check
from lmh.tools.base import Tool, ToolContext

if TYPE_CHECKING:
    from lmh.evals.runner import Run

NAME = "musique"
DATASET = "voidful/MuSiQue"
REVISION = "a7d9f9adf6191604fc67cde318ee1a86fcf7babc"
LICENSE = "CC-BY-4.0"
SUBSETS: tuple[str, ...] = ()
FILE = "musique_ans_v1.0_dev.jsonl"
PROMPT = "{question}\n\nRelevant documents are available through the search tool."
MAX_WORDS = 80
TOP_K = 4


class DocumentSearch(Tool):
    """Search over one item's paragraphs."""

    name = "search_documents"
    description = (
        "Search the document collection. Returns the best-matching passages with their "
        "titles. Use several searches for questions that need several facts."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for."},
        },
        "required": ["query"],
    }
    pure = True

    def __init__(self, paragraphs: list[dict[str, Any]]) -> None:
        self.docs = [f"{p['title']}\n{p['paragraph_text']}" for p in paragraphs]

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            return "Error: empty query."
        ranker = ctx.services.get("ranker")
        if ranker is not None:
            ranked, _ = await ranker.rank_scored(query, self.docs)
            order = [i for i, _ in ranked]
        else:  # no ranker service (tests): keyword overlap
            words = set(normalize(query).split())
            order = sorted(
                range(len(self.docs)),
                key=lambda i: -len(words & set(normalize(self.docs[i]).split())),
            )
        hits = order[:TOP_K]
        return "\n\n".join(f"[{n}] {self.docs[i]}" for n, i in enumerate(hits, 1))


def normalize(text: str) -> str:
    """SQuAD answer normalization."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation) | {"‘", "’", "“", "”"})
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_check(answers: list[str]) -> Check:
    golds = [g for g in {normalize(a) for a in answers} if g]

    def fn(run: Run) -> bool:
        if len(run.answer.split()) > MAX_WORDS:
            return False
        got = f" {normalize(run.answer)} "
        return any(f" {g} " in got for g in golds)

    return (f"answer has {answers[0]!r}", fn)  # not "contains": see runner regrade


def cache_path(data_dir: Path) -> Path:
    return data_dir / "bench" / NAME / REVISION[:12] / FILE


def fetch(data_dir: Path, *, offline: bool = False) -> list[dict[str, Any]]:
    url = f"{HF}/{DATASET}/resolve/{REVISION}/{FILE}"
    path = fetch_file(url, cache_path(data_dir), offline=offline)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_cases(rows: list[dict[str, Any]]) -> list[BenchCase]:
    cases = []
    for row in rows:
        if not row.get("answerable", True):
            continue
        hops = row["id"].split("__")[0]
        cases.append(
            BenchCase(
                name=f"{NAME}/{row['id']}",
                category=f"{NAME}-{hops[0]}hop",
                prompt=PROMPT.format(question=row["question"].strip()),
                checks=[answer_check([row["answer"], *row.get("answer_aliases", [])])],
                tools=[],
                max_steps=8,
                tags=["bench", NAME, hops],
                suite=NAME,
                item_id=row["id"],
                stub_tools=[DocumentSearch(row["paragraphs"])],
            )
        )
    return cases


def load(
    data_dir: Path,
    n: int | None,
    *,
    seed: int = 0,
    subsets: list[str] | None = None,
    offline: bool = False,
) -> BenchLoad:
    cases = build_cases(fetch(data_dir, offline=offline))
    chosen = sample(cases, n, seed=seed, key=lambda c: c.name, stratum=lambda c: c.category)
    return BenchLoad(chosen, total=len(cases), meta={"revision": REVISION})
