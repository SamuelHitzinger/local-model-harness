"""GSM8K: grade-school math word problems (Cobbe et al., 2021).

* Source: ``openai/gsm8k`` (config ``main``, split ``test``, 1,319 items) on Hugging
  Face. License: MIT.
* Download: the repo only has parquet files, so rows come from the HF
  datasets-server JSON API (no pyarrow needed). That API always serves the latest
  revision, so the content is pinned by a sha256 of the rows; if upstream changes,
  loading fails instead of silently evaluating on different items. The revision
  seen at download time is stored next to the cached rows.
* Prompt: the question verbatim, no few-shot examples and no format instruction
  (the harness's own prompting is what's measured). Tools stay available.
* Grading: the *final* number of the answer (last ``\\boxed{}`` if present, else
  the last number in the text) must equal the gold answer after ``####``.
* Pitfalls: answers that restate other numbers after the result ("18 dollars, i.e.
  9 eggs * 2") are graded wrong, as in most GSM8K harnesses; a model that ends with
  a sentence containing a number (a date, "step 3") loses the item. GSM8K is
  likely in the pre-training data of recent models: use it for *relative*
  comparisons of harness settings, not as an absolute capability claim.
"""

from __future__ import annotations

from pathlib import Path

from lmh.evals.bench.common import (
    BenchCase,
    BenchLoad,
    fetch_rows,
    final_number_is,
    parse_gold_number,
    sample,
)

NAME = "gsm8k"
DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"  # HF revision when the hash was pinned
SHA256 = "b6c9d9547ec974d3c064a2f101ebf67e74257536d8c5e22a9758f2893a9e03a4"
LICENSE = "MIT"
SUBSETS: tuple[str, ...] = ()


def cache_path(data_dir: Path) -> Path:
    return data_dir / "bench" / NAME / SHA256[:12] / "test.json"


def fetch(data_dir: Path, *, offline: bool = False) -> list[dict]:
    return fetch_rows(DATASET, "main", "test", cache_path(data_dir), sha256=SHA256, offline=offline)


def build_cases(rows: list[dict]) -> list[BenchCase]:
    cases = []
    for i, row in enumerate(rows):
        gold = parse_gold_number(row["answer"].split("####")[-1])
        cases.append(
            BenchCase(
                name=f"{NAME}/test-{i}",
                category=NAME,
                prompt=row["question"].strip(),
                checks=[final_number_is(gold)],
                tags=["bench", NAME],
                suite=NAME,
                item_id=f"test-{i}",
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
    chosen = sample(cases, n, seed=seed, key=lambda c: c.name)
    return BenchLoad(chosen, total=len(cases), meta={"revision": REVISION, "sha256": SHA256})
