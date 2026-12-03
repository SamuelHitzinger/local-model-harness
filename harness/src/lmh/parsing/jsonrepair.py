"""Lenient JSON decoding for the slightly-broken JSON small models produce."""

from __future__ import annotations

import json
import re
from typing import Any

_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def loads_lenient(text: str) -> Any:
    """Parse JSON, tolerating common model mistakes.

    Handles: surrounding prose / code fences, trailing commas, Python literals
    (True/False/None), single-quoted strings and missing closing brackets.
    Raises ``ValueError`` if nothing sensible can be recovered.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z_]*\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    candidate = _first_json_value(text) or text
    for attempt in _repairs(candidate):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON: {text[:200]!r}")


def _repairs(s: str):
    yield s
    s1 = _TRAILING_COMMA.sub(r"\1", s)
    yield s1
    s2 = re.sub(r"\bTrue\b", "true", s1)
    s2 = re.sub(r"\bFalse\b", "false", s2)
    s2 = re.sub(r"\bNone\b", "null", s2)
    yield s2
    if "'" in s2 and '"' not in s2:
        yield s2.replace("'", '"')
    yield _close_brackets(s2)


def _first_json_value(s: str) -> str | None:
    """Return the first balanced {...} or [...] substring, if any."""
    start = next((i for i, c in enumerate(s) if c in "{["), None)
    if start is None:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return s[start:]


def _close_brackets(s: str) -> str:
    stack: list[str] = []
    in_str = False
    esc = False
    for c in s:
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
        elif c in "}]" and stack:
            stack.pop()
    if in_str:
        s += '"'
    return s + "".join(reversed(stack))
