"""Held-out samples from public benchmarks, as eval :class:`~lmh.evals.cases.Case`s.

Our own cases (:mod:`lmh.evals.cases`) are a *dev set*: we tune on them. These
loaders give held-out items to check whether a change generalises. Never tune on
their results item by item; see ``docs/evals.md``.

Spec syntax (``lmh eval run --bench``): ``name[.subset[,subset]][:n]``, e.g.
``gsm8k:50``, ``mgsm.de:20``, ``bfcl.simple,irrelevance:40``, ``ifeval`` (all).
Files are downloaded once, pinned to a revision (or content hash), and cached
under ``<data_dir>/bench/``. Sampling is deterministic in ``sample_seed`` and
independent of the run seed, so two runs being compared see the same items.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from lmh.evals.bench import bfcl, gsm8k, ifeval, mgsm, musique, squad2
from lmh.evals.bench.common import BenchCase, BenchError, BenchLoad, final_number, sample

BENCHMARKS: dict[str, ModuleType] = {
    m.NAME: m for m in (gsm8k, mgsm, ifeval, bfcl, musique, squad2)
}

SUMMARY = {
    "gsm8k": "grade-school math (EN), final number must match",
    "mgsm": "GSM8K translated (de, fr), final number + answer language",
    "ifeval": "verifiable format/length/keyword instructions, prompt-level strict",
    "bfcl": "function calling: simple, multiple, irrelevance (AST match); opt-in parallel",
    "musique": "multi-hop QA with a search tool over 20 fixed paragraphs per question",
    "squad2": "reading comprehension, half unanswerable: grounded answers vs hallucination",
}

_SPEC = re.compile(r"^(?P<name>[a-z0-9_-]+)(?:\.(?P<subsets>[a-z0-9_,-]+))?(?::(?P<n>\d+))?$")


@dataclass
class BenchSpec:
    name: str
    subsets: list[str] | None = None
    n: int | None = None

    @classmethod
    def parse(cls, text: str) -> BenchSpec:
        m = _SPEC.match(text.strip().lower())
        if not m:
            raise BenchError(f"bad benchmark spec {text!r} (expected name[.subset,...][:n])")
        name = m["name"]
        if name not in BENCHMARKS:
            raise BenchError(f"unknown benchmark {name!r}; have {', '.join(BENCHMARKS)}")
        subsets = m["subsets"].split(",") if m["subsets"] else None
        return cls(name, subsets, int(m["n"]) if m["n"] else None)

    def __str__(self) -> str:
        sub = f".{','.join(self.subsets)}" if self.subsets else ""
        return f"{self.name}{sub}" + (f":{self.n}" if self.n is not None else "")


def load_bench(
    spec: str | BenchSpec, data_dir: Path, *, sample_seed: int = 0, offline: bool = False
) -> BenchLoad:
    s = spec if isinstance(spec, BenchSpec) else BenchSpec.parse(spec)
    module = BENCHMARKS[s.name]
    result: BenchLoad = module.load(
        data_dir, s.n, seed=sample_seed, subsets=s.subsets, offline=offline
    )
    result.meta = {
        "spec": str(s),
        "items": len(result.cases),
        "available": result.total,
        "skipped": result.skipped,
        "license": module.LICENSE,
        "sample_seed": sample_seed,
        **result.meta,
    }
    return result


def bench_status(data_dir: Path) -> list[dict[str, Any]]:
    """Per benchmark: whether its files are cached and how many items they hold."""
    out = []
    for name, module in BENCHMARKS.items():
        try:
            loaded = module.load(data_dir, None, offline=True)
            cached, items, skipped = True, loaded.total, loaded.skipped
        except BenchError:
            cached, items, skipped = False, None, None
        out.append(
            {
                "name": name,
                "subsets": [*module.SUBSETS, *getattr(module, "OPTIONAL_SUBSETS", ())],
                "dataset": module.DATASET,
                "revision": module.REVISION,
                "license": module.LICENSE,
                "summary": SUMMARY.get(name, ""),
                "cached": cached,
                "items": items,
                "skipped": skipped,
            }
        )
    return out


__all__ = [
    "BENCHMARKS",
    "BenchCase",
    "BenchError",
    "BenchLoad",
    "BenchSpec",
    "bench_status",
    "final_number",
    "load_bench",
    "sample",
]
