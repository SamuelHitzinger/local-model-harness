"""Shared pieces of the benchmark loaders: download + cache, seeded sampling, the
``BenchCase`` type and answer extraction."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import httpx

from lmh.evals.cases import Case
from lmh.evals.checks import Check, number_readings

if TYPE_CHECKING:
    from lmh.evals.runner import Run
    from lmh.tools.base import Tool

T = TypeVar("T")

HF = "https://huggingface.co/datasets"
DATASETS_SERVER = "https://datasets-server.huggingface.co"


class BenchError(RuntimeError):
    pass


@dataclass
class BenchCase(Case):
    """A :class:`Case` built from a public benchmark item.

    ``stub_tools`` are registered for this case only (BFCL functions);
    ``suite`` groups results in ``lmh eval compare`` (own cases are "dev")."""

    suite: str = ""
    item_id: str = ""
    stub_tools: list[Tool] = field(default_factory=list)


@dataclass
class BenchLoad:
    """What a loader returns: the sampled cases plus bookkeeping for the result file."""

    cases: list[BenchCase]
    total: int  # items available after filtering
    skipped: int = 0  # items left out (e.g. unsupported IFEval instructions)
    meta: dict[str, Any] = field(default_factory=dict)


# -- download + cache -------------------------------------------------------------


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_file(url: str, path: Path, *, offline: bool = False) -> Path:
    """Download ``url`` to ``path`` once; later calls use the cached file."""
    if path.is_file():
        return path
    if offline:
        raise BenchError(f"{path} is not cached (run `lmh eval bench --fetch`)")
    try:
        r = httpx.get(url, follow_redirects=True, timeout=120)
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise BenchError(f"download failed: {url}: {e}") from e
    _atomic_write(path, r.content)
    return path


def canonical_hash(rows: Any) -> str:
    text = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def fetch_rows(
    dataset: str, config: str, split: str, path: Path, *, sha256: str, offline: bool = False
) -> list[dict[str, Any]]:
    """All rows of a split via the HF datasets-server (for parquet-only datasets: no
    pyarrow needed). The server only serves the latest revision, so the content is
    pinned by hash instead: a changed dataset is refused rather than silently used."""
    if path.is_file():
        return json.loads(path.read_text())["rows"]
    if offline:
        raise BenchError(f"{path} is not cached (run `lmh eval bench --fetch`)")
    rows: list[dict[str, Any]] = []
    revision = None
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        offset, total = 0, None
        while total is None or offset < total:
            params = {
                "dataset": dataset, "config": config, "split": split,
                "offset": offset, "length": 100,
            }  # fmt: skip
            try:
                r = client.get(f"{DATASETS_SERVER}/rows", params=params)
                r.raise_for_status()
            except httpx.HTTPError as e:
                raise BenchError(f"download failed: {dataset} {config}/{split}: {e}") from e
            data = r.json()
            if data.get("partial"):
                raise BenchError(f"{dataset}: datasets-server returned a partial split")
            revision = revision or r.headers.get("x-revision")
            rows += [row["row"] for row in data["rows"]]
            total = data["num_rows_total"]
            offset += 100
    got = canonical_hash(rows)
    if got != sha256:
        raise BenchError(
            f"{dataset} {config}/{split} changed upstream (content sha256 {got[:12]}…, "
            f"pinned {sha256[:12]}…). Review the change and update the pin in lmh.evals.bench."
        )
    _atomic_write(path, json.dumps({"revision": revision, "sha256": got, "rows": rows}).encode())
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# -- sampling -----------------------------------------------------------------------


def stable_rank(seed: int, key: str) -> str:
    """Order items by a hash of (seed, id): independent of file order and Python's
    hash randomisation, and adding items upstream doesn't reshuffle the rest."""
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def allocate(sizes: dict[Hashable, int], n: int, *, equal: bool = False) -> dict[Hashable, int]:
    """Split ``n`` draws over strata: proportional to size (largest remainder) or
    equal, never more than a stratum has; leftovers go to strata with room."""
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    weights = {k: (1 if equal else v) for k, v in sizes.items() if v}
    wsum = sum(weights.values())
    quota = {k: n * w / wsum for k, w in weights.items()}
    out = {k: min(sizes[k], math.floor(q)) for k, q in quota.items()}
    order = sorted(quota, key=lambda k: (-(quota[k] - math.floor(quota[k])), str(k)))
    while sum(out.values()) < n:
        progressed = False
        for k in order:
            if sum(out.values()) >= n:
                break
            if out[k] < sizes[k]:
                out[k] += 1
                progressed = True
        if not progressed:
            break
    return {k: out.get(k, 0) for k in sizes}


def sample(
    items: Sequence[T],
    n: int | None,
    *,
    seed: int,
    key: Callable[[T], str],
    stratum: Callable[[T], Hashable] | None = None,
    equal: bool = False,
) -> list[T]:
    """Deterministic (optionally stratified) sample of ``n`` items; all when ``n`` is None."""
    ranked = sorted(items, key=lambda it: stable_rank(seed, key(it)))
    if n is None or n >= len(ranked):
        return ranked
    if stratum is None:
        return ranked[:n]
    groups: dict[Hashable, list[T]] = {}
    for it in ranked:
        groups.setdefault(stratum(it), []).append(it)
    quota = allocate({k: len(v) for k, v in groups.items()}, n, equal=equal)
    chosen = {id(it) for k, v in groups.items() for it in v[: quota[k]]}
    return [it for it in ranked if id(it) in chosen]


# -- answer extraction -----------------------------------------------------------

_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def final_number(text: str) -> float | None:
    """The answer's final number: the last ``\\boxed{}`` if any, else the last number
    in the text. Thousands separators (1,000 / 1.000 / 1'000) are understood."""
    found = final_readings(text)
    return found[0] if found else None


def final_readings(text: str) -> tuple[float, ...]:
    """All readings of the final number (``1.234`` may be a decimal or 1234)."""
    boxed = _BOXED.findall(text)
    source = boxed[-1] if boxed else text
    source = source.replace("\\!", "").replace("{,}", ",")
    found = number_readings(source)
    return found[-1] if found else ()


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 + 1e-9 * abs(b)


def final_number_is(gold: float) -> Check:
    def fn(r: Run) -> bool:
        return any(_close(got, gold) for got in final_readings(r.answer))

    label = f"final number is {int(gold) if gold == int(gold) else gold}"
    return (label, fn)


def parse_gold_number(text: str) -> float:
    return float(re.sub(r"[,\s]", "", text.strip()))
