"""Put schema details into parameter descriptions for lossy tool renderings.

Some chat templates turn a tool's JSON schema into a compact signature and drop
part of it. Apertus' template, for example, renders TypeScript-like types:
``integer`` becomes ``number``, and minimum/maximum, ``format``, the allowed values
of array items, ``anyOf`` alternatives and the descriptions of nested fields
disappear. The grammar still enforces them, so the model is forced into values
it was never shown (and guesses which ones). This module copies the lost parts
into the description text, which every template keeps.

Only the rendered copy is changed; grammars and validation use the original
schema. Enabled per model with ``ModelProfile.schema_hints``.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

MAX_VALUES = 12  # list at most this many allowed values


def hinted_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    """A copy of a tool's ``parameters`` schema with hints added to descriptions."""
    out = copy.deepcopy(schema)
    for prop in (out.get("properties") or {}).values():
        if isinstance(prop, dict):
            _hint(prop)
    return out


def _hint(prop: dict[str, Any]) -> None:
    notes = _notes(prop)
    desc = (prop.get("description") or "").strip()
    low = desc.lower()
    notes = [n for n in notes if not _already_said(n, low)]
    if notes:
        sep = "" if not desc or desc.endswith((".", "!", "?")) else "."
        prop["description"] = (desc + sep + " " if desc else "") + " ".join(notes)


def _already_said(note: str, desc: str) -> bool:
    """The description already carries this note ("Range: ..." / the word "integer")."""
    key = note.split(":")[0].rstrip(".").lower()
    if ":" in note:
        return f"{key}:" in desc
    return re.search(rf"\b{re.escape(key)}\b", desc) is not None


def _notes(prop: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    t = prop.get("type")
    if t == "integer":
        notes.append("Integer.")
    if (rng := _range(prop)) is not None:
        notes.append(f"Range: {rng}.")
    fmt = prop.get("format")
    if fmt and fmt not in ("float", "double", "int32", "int64"):  # covered by the type
        notes.append(f"Format: {fmt}.")
    if pattern := prop.get("pattern"):
        notes.append(f"Pattern: {pattern}.")
    alts = prop.get("anyOf") or prop.get("oneOf")
    if alts:
        kinds = [
            (a.get("type") or ("enum" if "enum" in a else "object"))
            if isinstance(a, dict)
            else ("anything" if a else "nothing")
            for a in alts
        ]
        notes.append(f"One of: {', '.join(str(k) for k in kinds)}.")
    items = prop.get("items")
    if t == "array" and isinstance(items, dict):
        if items.get("enum"):
            notes.append(f"Allowed values: {_values(items['enum'])}.")
        elif items.get("type") == "integer":
            notes.append("Items: integers.")
        if items.get("type") == "object" and items.get("properties"):
            notes.append(f"Each item: {_fields(items)}.")
    if t == "array" and ("minItems" in prop or "maxItems" in prop):
        lo, hi = prop.get("minItems"), prop.get("maxItems")
        notes.append(f"Count: {lo if lo is not None else 0}-{hi if hi is not None else 'any'}.")
    if t == "object" and prop.get("properties"):
        notes.append(f"Fields: {_fields(prop)}.")
    if prop.get("examples"):
        notes.append(f"Example: {json.dumps(prop['examples'][0], ensure_ascii=False)}.")
    return notes


def _range(prop: dict[str, Any]) -> str | None:
    lo, lo_op = prop.get("minimum"), ">="
    if lo is None and _is_num(prop.get("exclusiveMinimum")):
        lo, lo_op = prop["exclusiveMinimum"], ">"
    hi, hi_op = prop.get("maximum"), "<="
    if hi is None and _is_num(prop.get("exclusiveMaximum")):
        hi, hi_op = prop["exclusiveMaximum"], "<"
    parts = [f"{lo_op} {lo}" if lo is not None else "", f"{hi_op} {hi}" if hi is not None else ""]
    parts = [x for x in parts if x]
    if not parts:
        return None
    if lo_op == ">=" and hi_op == "<=" and len(parts) == 2:
        return f"{lo} to {hi}"
    return " and ".join(parts)


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)  # draft-04 used booleans


def _type(sub: dict[str, Any]) -> str:
    t = sub.get("type")
    if isinstance(t, list):
        return " or ".join(str(x) for x in t)
    if not t and (alts := sub.get("anyOf") or sub.get("oneOf")):
        return " or ".join(_type(a) for a in alts if isinstance(a, dict)) or "any"
    return str(t) if t else "any"


def _values(values: list[Any]) -> str:
    shown = ", ".join(json.dumps(v, ensure_ascii=False) for v in values[:MAX_VALUES])
    return shown + (", ..." if len(values) > MAX_VALUES else "")


def describe_fields(obj: dict[str, Any], names: list[str] | None = None) -> str:
    """Compact one-line summary of an object schema's fields (or only ``names``)."""
    return _fields(obj, names)


def _fields(obj: dict[str, Any], names: list[str] | None = None) -> str:
    required = set(obj.get("required") or [])
    parts = []
    for name, sub in (obj.get("properties") or {}).items():
        if names is not None and name not in names:
            continue
        sub = sub if isinstance(sub, dict) else {}
        bits = [_type(sub)]
        if sub.get("enum"):
            bits.append("one of " + _values(sub["enum"]))
        if (rng := _range(sub)) is not None:
            bits.append(rng)
        if name not in required:
            bits.append("optional")
        d = (sub.get("description") or "").strip().rstrip(".")
        parts.append(f"{name} ({', '.join(bits)}{'; ' + d if d else ''})")
    return "; ".join(parts)
