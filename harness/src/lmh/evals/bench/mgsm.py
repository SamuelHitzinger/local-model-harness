"""MGSM: GSM8K problems translated by humans (Shi et al., 2022), German and French.

* Source: ``juletxara/mgsm`` on Hugging Face, the original TSV files
  (``mgsm_de.tsv``, ``mgsm_fr.tsv``; question TAB answer, 250 items each), pinned
  to revision ``f52417ca`` (later revisions replaced them with parquet).
  License: CC BY-SA 4.0.
* Prompt: the question verbatim (no English instruction, so the language check is
  meaningful). Tools stay available.
* Grading: (1) the final number equals the gold answer (same extraction as GSM8K),
  and (2) the answer is written in the question's language
  (:func:`lmh.evals.checks.language`, a stop-word heuristic). An item passes only
  if both hold; the failed check is recorded, so the two can be told apart.
* Sampling: ``mgsm:50`` draws 25 per language; ``mgsm.de:20`` only German.
* Pitfalls: the 250 items are translations of GSM8K test items 0-249, so running
  ``gsm8k`` and ``mgsm`` together measures overlapping problems (they are kept as
  separate suites). The language check (stop words) fails an answer only on
  evidence of another language; a bare "18" or a short sentence without stop words
  passes. The official MGSM metric is the number alone.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from lmh.evals.bench.common import (
    HF,
    BenchCase,
    BenchError,
    BenchLoad,
    fetch_file,
    final_number_is,
    parse_gold_number,
    sample,
)
from lmh.evals.checks import language

NAME = "mgsm"
DATASET = "juletxara/mgsm"
REVISION = "f52417ca77bd71e9888ddc29f92587660725d2b4"
LICENSE = "CC-BY-SA-4.0"
SUBSETS: tuple[str, ...] = ("de", "fr")


def cache_path(data_dir: Path, lang: str) -> Path:
    return data_dir / "bench" / NAME / REVISION[:12] / f"mgsm_{lang}.tsv"


def fetch(data_dir: Path, lang: str, *, offline: bool = False) -> Path:
    url = f"{HF}/{DATASET}/resolve/{REVISION}/mgsm_{lang}.tsv"
    return fetch_file(url, cache_path(data_dir, lang), offline=offline)


def parse_tsv(text: str) -> list[tuple[str, float]]:
    rows = csv.reader(io.StringIO(text), delimiter="\t", quotechar='"')
    return [(q, parse_gold_number(a)) for q, a in rows]


def build_cases(lang: str, rows: list[tuple[str, float]]) -> list[BenchCase]:
    return [
        BenchCase(
            name=f"{NAME}-{lang}/{i}",
            category=f"{NAME}-{lang}",
            prompt=question.strip(),
            checks=[final_number_is(gold), language(lang)],
            tags=["bench", NAME, lang],
            suite=NAME,
            item_id=f"{lang}-{i}",
        )
        for i, (question, gold) in enumerate(rows)
    ]


def load(
    data_dir: Path,
    n: int | None,
    *,
    seed: int = 0,
    subsets: list[str] | None = None,
    offline: bool = False,
) -> BenchLoad:
    langs = subsets or list(SUBSETS)
    if unknown := set(langs) - set(SUBSETS):
        raise BenchError(f"mgsm: unsupported language(s) {sorted(unknown)}; have {SUBSETS}")
    cases: list[BenchCase] = []
    for lang in langs:
        text = fetch(data_dir, lang, offline=offline).read_text(encoding="utf-8")
        cases += build_cases(lang, parse_tsv(text))
    chosen = sample(cases, n, seed=seed, key=lambda c: c.name, stratum=lambda c: c.category,
                    equal=True)  # fmt: skip
    return BenchLoad(chosen, total=len(cases), meta={"revision": REVISION, "languages": langs})
