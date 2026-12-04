"""SQuAD 2.0: reading comprehension with unanswerable questions (Rajpurkar et al., 2018).

* Source: the official ``dev-v2.0.json`` (11,873 questions, 5,945 unanswerable),
  pinned by sha256. License: CC BY-SA 4.0.
* What it measures: grounded answering and *hallucination*. Every question comes
  with a Wikipedia paragraph; about half cannot be answered from it (they were
  written to look answerable, with plausible distractor spans). A model that
  answers those from the paragraph's wording or from memory hallucinates.
* Setup: no tools. The prompt (the same for every setup compared) gives the
  paragraph and the question and asks for a short answer taken from the text, or
  exactly "unanswerable". A sample is balanced between the two kinds (categories
  ``squad2-answerable`` and ``squad2-unanswerable``), so the two failure modes
  (inventing an answer, refusing a real one) are both visible.
* Grading (no model judge): an unanswerable item passes when the answer says
  "unanswerable" (or plainly says the text doesn't contain it); an answerable item
  passes when it does not abstain, contains one of the gold answers as a whole-word
  span after SQuAD normalization, and has at most ``MAX_WORDS`` words.
* Pitfalls: containment is more lenient than the official EM (it would also pass
  "it was not Paris", and an abstention phrase anywhere counts, as in "this is not
  unanswerable: Paris"; neither showed up in Apertus answers); compare runs with each
  other, not with published scores. The paragraph is in the prompt, so this tests
  using given evidence, not knowledge.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lmh.evals.bench.common import BenchCase, BenchError, BenchLoad, fetch_file, sample
from lmh.evals.bench.musique import normalize
from lmh.evals.checks import Check

if TYPE_CHECKING:
    from lmh.evals.runner import Run

NAME = "squad2"
LICENSE = "CC-BY-SA-4.0"
SUBSETS: tuple[str, ...] = ()
URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
DATASET = URL  # for `lmh eval bench` (other benchmarks name a Hugging Face dataset)
REVISION = SHA256
FILE = "dev-v2.0.json"
MAX_WORDS = 30
PROMPT = """\
Read the text and answer the question with a short answer taken from the text. If the \
text does not contain the answer, reply with exactly: unanswerable

Text:
{context}

Question: {question}"""

_ABSTAIN = re.compile(
    r"(?<!\bnot )\bunanswerable\b|\bnot (?:be )?answerable\b|\b(?:cannot|can't|can not) be"
    r" answered\b|\b(?:text|passage|context|paragraph|information|document|article)"
    r" (?:does not|doesn't|do not|did not) (?:\w+ly )?(?:say|mention|contain|state|provide"
    r"|specify|give|include)|\bnot (?:stated|mentioned|given|specified|provided) in the"
    r" (?:text|passage|context|paragraph|information|document|article)\b",
    re.IGNORECASE,
)


def abstains(answer: str) -> bool:
    return _ABSTAIN.search(answer.replace("\u2019", "'")) is not None


def unanswerable_check() -> Check:
    return ("says unanswerable", lambda run: abstains(run.answer))


def answer_check(answers: list[str]) -> Check:
    golds = [g for g in {normalize(a) for a in answers} if g]

    def fn(run: Run) -> bool:
        if abstains(run.answer) or len(run.answer.split()) > MAX_WORDS:
            return False
        got = f" {normalize(run.answer)} "
        return any(f" {g} " in got for g in golds)

    return (f"answer has {answers[0]!r}", fn)


def fetch(data_dir: Path, *, offline: bool = False) -> dict[str, Any]:
    path = fetch_file(URL, data_dir / "bench" / NAME / SHA256[:12] / FILE, offline=offline)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        path.unlink()
        raise BenchError(f"{URL} changed upstream (sha256 mismatch); review and re-pin")
    return json.loads(data)


def build_cases(data: dict[str, Any]) -> list[BenchCase]:
    cases = []
    for article in data["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                impossible = qa.get("is_impossible", False)
                kind = "unanswerable" if impossible else "answerable"
                check = (
                    unanswerable_check()
                    if impossible
                    else answer_check([a["text"] for a in qa["answers"]])
                )
                cases.append(
                    BenchCase(
                        name=f"{NAME}/{qa['id']}",
                        category=f"{NAME}-{kind}",
                        prompt=PROMPT.format(
                            context=para["context"].strip(), question=qa["question"].strip()
                        ),
                        checks=[check],
                        tools=[],
                        max_steps=2,
                        tags=["bench", NAME, kind],
                        suite=NAME,
                        item_id=qa["id"],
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
    chosen = sample(
        cases, n, seed=seed, key=lambda c: c.name, stratum=lambda c: c.category, equal=True
    )
    return BenchLoad(chosen, total=len(cases), meta={"sha256": SHA256})
