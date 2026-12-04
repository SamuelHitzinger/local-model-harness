"""Majority vote over several sampled runs of the same request (self-consistency).

Wang et al. 2022 ("Self-Consistency Improves Chain of Thought Reasoning") sample
several reasoning paths and keep the most frequent final answer. Here a "run" is
a whole agent turn, so the vote also covers tool use. Runs are compared by a
normalized *answer key*:

* the final number, when the answer ends with one (a ``\\boxed{}`` or a number in
  its last line; thousands separators are removed), because worked solutions
  differ in wording but agree on the result;
* otherwise, with no text but tool calls, the calls themselves (name + arguments);
* otherwise the text, case- and whitespace-normalized.

Free-form answers rarely agree word for word; then no key wins and the first run
is kept, so voting costs time but doesn't change the answer. Tools run once per
sample, so only use voting with tools that have no side effects.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

VOTE_SEED_STEP = 100_003  # seed offset between samples (sample 0 keeps the run's seed)
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_GROUPED = re.compile(r"(?<![\d.,])-?[1-9]\d{0,2}(?:([,' \u00a0\u202f’])\d{3})(?:\1\d{3})*(?![\d])")
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")  # "[1]", "[2, 3]": source markers
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def final_number(text: str) -> float | None:
    boxed = _BOXED.findall(text)
    source = boxed[-1].replace("{,}", ",") if boxed else _CITATION.sub("", text)
    source = _GROUPED.sub(lambda m: re.sub(r"[^\d-]", "", m.group(0)), source)
    source = re.sub(r"(\d),(\d+)", r"\1.\2", source)  # decimal comma (3,5)
    found = _NUMBER.findall(source)
    return float(found[-1]) if found else None


def answer_key(answer: str, calls: Sequence[dict[str, Any]] = ()) -> str | None:
    """What two runs must share to count as the same answer (None: abstains)."""
    text = answer.strip()
    last_line = text.splitlines()[-1] if text else ""
    source = text if _BOXED.search(text) else last_line
    if (n := final_number(source)) is not None:
        return f"num:{int(n) if n.is_integer() else repr(n)}"
    if not text and calls:
        canon = sorted(
            json.dumps([c.get("name"), c.get("arguments"), bool(c.get("parse_error"))],
                       sort_keys=True, default=str)
            for c in calls
        )  # fmt: skip
        return "calls:" + "|".join(canon)
    if not text:
        return None
    return "text:" + re.sub(r"\s+", " ", text.casefold()).strip(" .!")


def majority(keys: Sequence[str | None]) -> int:
    """Index of the run to keep: the first run with the most frequent key. With no
    key shared by two runs, the first run that has a key (a failed run abstains)."""
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return 0
    top = max(counts.values())
    if top < 2:
        return next(i for i, k in enumerate(keys) if k is not None)
    for i, k in enumerate(keys):
        if k is not None and counts[k] == top:
            return i
    return 0  # unreachable
