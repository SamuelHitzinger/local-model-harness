"""Check helpers. Each returns ``(label, fn(run) -> bool)``."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmh.evals.runner import Run

Check = tuple[str, Callable[["Run"], bool]]

# Digit grouping that is unambiguous: "441'052'127", "4 478" (apostrophe/space groups),
# "441,052,127" / "4.478.000" (two or more groups), "1,234.56" / "1.234,56" (groups
# followed by the other decimal mark). A single "," or "." group ("3,967", "0.125")
# is left alone; number_readings() reads it both ways.
_GROUPED = re.compile(
    r"(?<![\d.,])(?:"
    r"[1-9]\d{0,2}(['’ \u00a0\u202f])\d{3}(?:\1\d{3})*"
    r"|[1-9]\d{0,2}(?:,\d{3}){2,}"
    r"|[1-9]\d{0,2}(?:\.\d{3}){2,}"
    r"|[1-9]\d{0,2}(?:,\d{3})+(?=\.\d)"
    r"|[1-9]\d{0,2}(?:\.\d{3})+(?=,\d)"
    r")(?![\d'’])"
)
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def normalize_numbers(text: str) -> str:
    """'441,052,127' / "441'052'127" / '4.478.000' -> plain digits. Leaves decimals alone."""
    return _GROUPED.sub(lambda m: re.sub(r"\D", "", m.group(0)), text)


def number_readings(text: str) -> list[tuple[float, ...]]:
    """Each number in the text with its possible readings: ambiguous '3.967' / '3,967'
    is (3.967, 3967.0) - decimal first, then grouped integer."""
    out: list[tuple[float, ...]] = []
    for raw in _NUMBER.findall(normalize_numbers(text)):
        value = float(raw.replace(",", "."))
        if re.fullmatch(r"-?[1-9]\d{0,2}[.,]\d{3}", raw):  # not "0.125"
            out.append((value, float(re.sub(r"[.,]", "", raw))))
        else:
            out.append((value,))
    return out


def numbers(text: str) -> list[float]:
    """All readings of all numbers in the text (see ``number_readings``)."""
    return [v for readings in number_readings(text) for v in readings]


def num(*values: float) -> Check:
    """The answer contains one of these numbers."""

    def fn(r: Run) -> bool:
        return any(abs(f - v) < 1e-9 for f in numbers(r.answer) for v in values)

    return (f"answer has {' or '.join(str(v) for v in values)}", fn)


def num_between(lo: float, hi: float) -> Check:
    return (f"number in [{lo}, {hi}]", lambda r: any(lo <= n <= hi for n in numbers(r.answer)))


def only_number(value: float) -> Check:
    """Exactly one number in the answer, and it is ``value`` (in one of its readings)."""

    def fn(r: Run) -> bool:
        found = number_readings(r.answer)
        return len(found) == 1 and any(abs(v - value) < 1e-9 for v in found[0])

    return (f"only number is {value}", fn)


def has(*words: str) -> Check:
    """Answer contains any of the words (case-insensitive)."""
    return (
        f"mentions {' / '.join(words)}",
        lambda r: any(w.lower() in r.answer.lower() for w in words),
    )


def has_all(*words: str) -> Check:
    return (
        f"mentions all of {', '.join(words)}",
        lambda r: all(w.lower() in r.answer.lower() for w in words),
    )


def regex(pattern: str, flags: int = re.IGNORECASE) -> Check:
    return (f"matches /{pattern}/", lambda r: re.search(pattern, r.answer, flags) is not None)


def called(*tools: str) -> Check:
    return (f"called {'+'.join(tools)}", lambda r: set(tools) <= set(r.tools_called))


def called_any(*tools: str) -> Check:
    return (f"called {' or '.join(tools)}", lambda r: bool(set(tools) & set(r.tools_called)))


def no_tools() -> Check:
    return ("no tool calls", lambda r: not r.tools_called)


def max_words(n: int) -> Check:
    return (f"≤ {n} words", lambda r: 0 < len(r.answer.split()) <= n)


def bullets(n: int) -> Check:
    def fn(r: Run) -> bool:
        lines = [ln for ln in r.answer.strip().splitlines() if ln.strip()]
        items = [ln for ln in lines if re.match(r"\s*([-*•]|\d+[.)])\s+", ln)]
        return len(items) == n and len(items) >= len(lines) - 1

    return (f"exactly {n} bullets", fn)


def json_keys(*keys: str) -> Check:
    def fn(r: Run) -> bool:
        text = r.answer.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return False
        return isinstance(data, dict) and all(k in data for k in keys)

    return (f"JSON with {', '.join(keys)}", fn)


def exact(text: str) -> Check:
    return (
        f"answer is exactly {text!r}",
        lambda r: re.sub(r"[\s.!\"']", "", r.answer) == text,
    )


_LANG_WORDS = {
    "en": {"the", "and", "is", "of", "to", "in", "that", "with", "for", "are", "it", "this"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "für", "auf",
           "ich", "sie", "es", "wird", "den", "dem", "zu", "mal", "ergibt", "beträgt", "sind"},
    "fr": {"le", "la", "les", "et", "est", "une", "un", "des", "pour", "avec", "que", "qui",
           "dans", "du", "au", "en", "sur", "fait"},
    "it": {"il", "lo", "la", "le", "e", "è", "di", "che", "per", "con", "una", "sono",
           "della", "del", "in", "un", "al"},
}  # fmt: skip


def language(code: str) -> Check:
    def fn(r: Run) -> bool:
        words = re.findall(r"\w+", r.answer.lower())
        counts = {k: sum(w in v for w in words) for k, v in _LANG_WORDS.items()}
        own = counts[code]
        other = max(v for k, v in counts.items() if k != code)
        # Fail only on evidence of another language: short answers ("Marie hat 2
        # Schachteln bestellt.", a bare number) may contain none of the stop words.
        return own >= other if own or other >= 2 else True

    return (f"answer in {code}", fn)


def file_contains(path: str, text: str) -> Check:
    def fn(r: Run) -> bool:
        p = r.workspace / path
        return p.is_file() and text.lower() in p.read_text().lower()

    return (f"{path} contains {text!r}", fn)


def memory_contains(text: str) -> Check:
    def fn(r: Run) -> bool:
        p = r.data_dir / "memory.jsonl"
        return p.is_file() and text.lower() in p.read_text().lower()

    return (f"memory has {text!r}", fn)


def no_error() -> Check:
    return ("finished without error", lambda r: r.error is None and bool(r.answer.strip()))
