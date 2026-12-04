"""Recover tool calls from free text, across the formats open models use.

Supported formats (detected automatically):

* Hermes / Qwen / many fine-tunes:  ``<tool_call>{"name": .., "arguments": ..}</tool_call>``
* Qwen3-Coder XML:                  ``<function=name><parameter=x>v</parameter></function>``
* Apertus:                          ``<|tools_prefix|>[{"name": {..args..}}]<|tools_suffix|>``
* Mistral:                          ``[TOOL_CALLS][{..}]`` and ``[TOOL_CALLS]name[ARGS]{..}``
* Llama 3.x:                        ``<|python_tag|>{..}`` and ``<function=name>{..}</function>``
* Fenced JSON / bare JSON objects naming a known tool.

Formats without explicit delimiters (fenced / bare JSON) are only accepted when
the named tool actually exists, which keeps false positives low.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from lmh.parsing.jsonrepair import loads_lenient
from lmh.protocol.messages import ToolCall

_ARG_KEYS = ("arguments", "parameters", "args", "input", "params")

_TAGGED = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_APERTUS = re.compile(r"<\|tools_prefix\|>(.*?)(?:<\|tools_suffix\|>|$)", re.S)
_MISTRAL = re.compile(r"\[TOOL_CALLS\](.*)$", re.S)
_PYTHON_TAG = re.compile(r"<\|python_tag\|>(.*?)(?:<\|eom_id\|>|<\|eot_id\|>|$)", re.S)
_FUNCTION_JSON = re.compile(r"<function=([\w.\-]+)>\s*(\{.*?\})\s*</function>", re.S)
_FUNCTION_XML = re.compile(r"<function=([\w.\-]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAM = re.compile(
    r"<parameter=([\w.\-]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=)|$)", re.S
)
_FENCE = re.compile(r"```(?:json|tool_call|tool_code|tool|function)?\s*\n(.*?)```", re.S)


def normalize_call(obj: Any, known: Iterable[str] | None = None) -> ToolCall | None:
    """Turn one decoded JSON value into a ToolCall, if it looks like one."""
    if not isinstance(obj, dict):
        return None
    known_set = set(known) if known is not None else None

    if isinstance(obj.get("function"), dict):  # OpenAI-style wrapper
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name") or obj.get("function")
    if isinstance(name, str) and name:
        raw = next((obj[k] for k in _ARG_KEYS if k in obj), {})
        return _make_call(name, raw, call_id=obj.get("id"))

    # Apertus style: {"tool_name": {..args..}}
    if len(obj) == 1:
        ((key, val),) = obj.items()
        if isinstance(val, dict) and (known_set is None or key in known_set):
            return _make_call(key, val)
        if isinstance(val, str) and known_set is not None and key in known_set:
            return _make_call(key, val)  # double-encoded: {"tool": "{\"arg\": 1}"}
    return None


def _make_call(name: str, raw: Any, call_id: Any = None) -> ToolCall:
    error = None
    args: Any = raw
    if isinstance(raw, str):
        if raw.strip():
            try:
                args = loads_lenient(raw)
                if isinstance(args, str) and args.strip().startswith("{"):
                    args = loads_lenient(args)  # double-encoded: "{\"code\": ...}"
            except ValueError as e:
                args, error = {}, str(e)
        else:
            args = {}
    if not isinstance(args, dict):
        args, error = {}, f"arguments must be a JSON object, got {type(raw).__name__}"
    kw: dict[str, Any] = {"name": name.strip(), "arguments": args, "parse_error": error}
    if isinstance(call_id, str) and call_id:
        kw["id"] = call_id
    return ToolCall(**kw)


def _calls_from_json_text(text: str, known: Iterable[str] | None) -> list[ToolCall]:
    try:
        value = loads_lenient(text)
    except ValueError as e:
        # Delimited but unparseable: surface it so the model can correct itself.
        m = re.search(r'"name"\s*:\s*"([^"]+)"', text)
        return [ToolCall(name=m.group(1), parse_error=str(e))] if m else []
    items = value if isinstance(value, list) else [value]
    calls = [normalize_call(item, known) for item in items]
    return [c for c in calls if c is not None]


def parse_tool_block(block: str, known: Iterable[str] | None = None) -> list[ToolCall]:
    """Parse the inside of a ``<tool_call>`` block (JSON or Qwen3-Coder XML)."""
    block = block.strip()
    if block.startswith("<function="):
        return _parse_function_xml(block)
    return _calls_from_json_text(block, known)


def _parse_function_xml(text: str) -> list[ToolCall]:
    calls = []
    for name, body in _FUNCTION_XML.findall(text):
        args: dict[str, Any] = {}
        for key, val in _XML_PARAM.findall(body):
            try:
                args[key] = json.loads(val)
            except json.JSONDecodeError:
                args[key] = val
        calls.append(ToolCall(name=name, arguments=args))
    return calls


def extract_tool_calls(text: str, known: Iterable[str] | None = None) -> tuple[str, list[ToolCall]]:
    """Find tool calls in ``text``. Returns (text_without_calls, calls)."""
    known_list = list(known) if known is not None else None

    for pattern, parse in (
        (_TAGGED, lambda m: parse_tool_block(m.group(1), known_list)),
        (_APERTUS, lambda m: _calls_from_json_text(m.group(1), known_list)),
        (_PYTHON_TAG, lambda m: _calls_from_json_text(m.group(1), known_list)),
    ):
        calls: list[ToolCall] = []
        for m in pattern.finditer(text):
            calls.extend(parse(m))
        if calls:
            return pattern.sub("", text).strip(), calls

    m = _MISTRAL.search(text)
    if m:
        calls = _parse_mistral(m.group(1), known_list)
        if calls:
            return text[: m.start()].strip(), calls

    calls = [_make_call(n, a) for n, a in _FUNCTION_JSON.findall(text)]
    if calls:
        return _FUNCTION_JSON.sub("", text).strip(), calls
    if "<function=" in text:
        calls = _parse_function_xml(text)
        if calls:
            return _FUNCTION_XML.sub("", text).strip(), calls

    # Undelimited formats: only trust them for tools we actually offer.
    if not known_list:
        return text, []
    for m in _FENCE.finditer(text):
        calls = _known_only(_calls_from_json_text(m.group(1), known_list), known_list)
        if calls:
            return (text[: m.start()] + text[m.end() :]).strip(), calls
    stripped = text.strip()
    if stripped[:1] in "{[" and stripped[-1:] in "}]":
        calls = _known_only(_calls_from_json_text(stripped, known_list), known_list)
        if calls:
            return "", calls
    return text, []


def _parse_mistral(rest: str, known: list[str] | None) -> list[ToolCall]:
    rest = rest.strip()
    if "[ARGS]" in rest:  # newer format: name[ARGS]{json}[TOOL_CALLS]name2[ARGS]{...}
        calls = []
        for part in rest.split("[TOOL_CALLS]"):
            if "[ARGS]" in part:
                name, _, args = part.partition("[ARGS]")
                calls.append(_make_call(name.strip(), args))
        return calls
    return _calls_from_json_text(rest, known)


def _known_only(calls: list[ToolCall], known: list[str]) -> list[ToolCall]:
    return [c for c in calls if c.name in known]
