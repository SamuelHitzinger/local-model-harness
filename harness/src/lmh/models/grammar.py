"""GBNF grammars that make tool calls well-formed by construction.

For the ``template`` and ``prompted`` tool strategies the harness parses tool
calls out of plain text, so a small model can produce broken JSON, unknown tool
names or wrongly typed arguments. llama.cpp can constrain sampling with a GBNF
grammar (``"grammar"`` in the request). The grammar built here describes the
*whole* response::

    root ::= reasoning? content tools?

* ``reasoning`` - optional thinking block (any of the profile's reasoning tags)
* ``content``   - free text that cannot contain the tool-call opener
* ``tools``     - one or more calls in the model's native syntax, where tool names
  are restricted to the offered tools and arguments follow each tool's JSON schema

Free text stays unconstrained apart from not spelling the tool opener, so normal
answers are unaffected; once the model starts a tool call, only valid calls can
be sampled. Native strategy is left alone: llama-server already applies its own
(lazy) tool grammar there.
"""

from __future__ import annotations

import json
import re
from typing import Any

from lmh.protocol.messages import ToolSpec

# Tool-call syntaxes we can generate grammars for.
TOOL_FORMATS = ("apertus", "hermes")

_WS = r"ws ::= [ \t\n]{0,20}"
_PRIMITIVES = {
    "string": r'"\"" char* "\""',
    "char": r'[^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})',
    "integer": r'"-"? ("0" | [1-9] [0-9]{0,17})',
    "number": r'integer ("." [0-9]+)? ([eE] [-+]? [0-9]+)?',
    "boolean": r'"true" | "false"',
    "null": r'"null"',
    "value": r"object | array | string | number | boolean | null",
    "object": r'"{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}"',
    "array": r'"[" ws (value (ws "," ws value)*)? ws "]"',
}


def literal(s: str) -> str:
    """A GBNF string literal matching ``s`` exactly."""
    out = []
    for ch in s:
        if ch in '"\\':
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _class_char(ch: str) -> str:
    if ch in "]\\^-[":
        return "\\" + ch
    if ch == "\n":
        return "\\n"
    if ch == "\t":
        return "\\t"
    if ch == "\r":
        return "\\r"
    return ch


class GrammarBuilder:
    """Accumulates named rules; ``build()`` renders the grammar text."""

    def __init__(self) -> None:
        self.rules: dict[str, str] = {}
        self._used_primitives: set[str] = set()
        self._refs: dict[tuple[int, str], str] = {}

    def add(self, name: str, body: str) -> str:
        name = re.sub(r"[^a-zA-Z0-9-]+", "-", name).strip("-") or "r"
        base, i = name, 2
        while name in self.rules and self.rules[name] != body:
            name, i = f"{base}-{i}", i + 1
        self.rules[name] = body
        return name

    def primitive(self, name: str) -> str:
        deps = {
            "string": ["char"],
            "number": ["integer"],
            "value": ["object", "array", "string", "number", "boolean", "null"],
            "object": ["string", "value"],
            "array": ["value"],
        }
        if name not in self._used_primitives:
            self._used_primitives.add(name)
            self.rules[name] = _PRIMITIVES[name]
            for d in deps.get(name, []):
                self.primitive(d)
        return name

    def build(self) -> str:
        lines = [f"{k} ::= {v}" for k, v in self.rules.items()]
        lines.append(_WS)
        return "\n".join(lines) + "\n"

    # -- text that must not contain a marker ------------------------------------

    def text_without(self, name: str, markers: list[str]) -> str:
        """Rule matching any text (possibly empty) that contains none of ``markers``.

        Exact for markers whose first character does not reappear inside them
        (true for tags such as ``<tool_call>`` or ``<|tools_prefix|>``); built as
        a small automaton over shared prefixes.
        """
        markers = [m for m in markers if m]
        if not markers:
            return self.add(name, r"[^\x00]*")
        firsts = sorted({m[0] for m in markers})
        # Trie of marker prefixes; a state is a proper prefix that has been matched.
        prefixes: set[str] = {""}
        for m in markers:
            for i in range(1, len(m)):
                prefixes.add(m[:i])
        state_names = {p: (name if p == "" else f"{name}-{len(p)}-{_slug(p)}") for p in prefixes}
        for p in sorted(prefixes, key=len):
            alts: list[str] = ['""']
            nexts: dict[str, str] = {}
            for m in markers:
                if m.startswith(p) and len(m) > len(p):
                    nexts[m[len(p)]] = m[: len(p) + 1]
            excluded = set(nexts) | set(firsts)
            for ch, nxt in sorted(nexts.items()):
                if nxt in prefixes:  # still a proper prefix -> keep matching
                    alts.append(f"{literal(ch)} {state_names[nxt]}")
                # else: completing a marker is not allowed -> no transition
            # Any first character restarts matching from state 1.
            for ch in firsts:
                if ch not in nexts and ch in prefixes:
                    alts.append(f"{literal(ch)} {state_names[ch]}")
            cls = "".join(_class_char(c) for c in sorted(excluded))
            alts.append(f"[^{cls}] {state_names['']}")
            self.rules[state_names[p]] = " | ".join(alts)
        return name

    # -- JSON schema ---------------------------------------------------------

    def schema(self, schema: Any, name: str, root: dict[str, Any] | None = None) -> str:
        """Return a rule name (or inline expression) matching JSON valid for ``schema``."""
        root = root if root is not None else (schema if isinstance(schema, dict) else {})
        if not isinstance(schema, dict) or not schema:
            return self.primitive("value")

        if "$ref" in schema:
            ref = schema["$ref"]
            target = _resolve_ref(root, ref)
            if target is None:
                return self.primitive("value")
            # Refs are per root schema: two tools may both define "#/$defs/Item".
            key = (id(root), ref)
            if key in self._refs:
                return self._refs[key]
            base = "ref-" + re.sub(r"[^a-zA-Z0-9]+", "-", ref.split("/")[-1])
            rule, i = base, 2
            while rule in self.rules:
                rule, i = f"{base}-{i}", i + 1
            self._refs[key] = rule
            self.rules[rule] = "value"  # placeholder allows recursive refs
            self.primitive("value")
            self.rules[rule] = self.schema(target, rule, root)
            return rule

        if "const" in schema:
            return self.add(name, literal(json.dumps(schema["const"], ensure_ascii=False)))
        if "enum" in schema:
            options = [literal(json.dumps(v, ensure_ascii=False)) for v in schema["enum"]]
            return self.add(name, " | ".join(options) or '"null"')

        for key in ("anyOf", "oneOf"):
            if key in schema:
                alts = [self.schema(s, f"{name}-{i}", root) for i, s in enumerate(schema[key])]
                return self.add(name, " | ".join(alts))
        if "allOf" in schema:
            parts = schema["allOf"]
            if len(parts) == 1:
                return self.schema(parts[0], name, root)
            return self.primitive("value")

        typ = schema.get("type")
        if isinstance(typ, list):
            alts = [self.schema({**schema, "type": t}, f"{name}-{t}", root) for t in typ]
            return self.add(name, " | ".join(alts))
        if typ == "string":
            return self.primitive("string")
        if typ in ("integer", "number", "boolean", "null"):
            return self.primitive(typ)
        if typ == "array":
            items = schema.get("items")
            if not isinstance(items, dict) or not items:
                return self.primitive("array")
            item = self.schema(items, f"{name}-item", root)
            return self.add(name, f'"[" ws ({item} (ws "," ws {item})*)? ws "]"')
        if typ == "object" or "properties" in schema:
            return self._object(schema, name, root)
        return self.primitive("value")

    def _object(self, schema: dict[str, Any], name: str, root: dict[str, Any]) -> str:
        props: dict[str, Any] = schema.get("properties") or {}
        if not props:
            return self.primitive("object")
        required = set(schema.get("required", []))
        keys = list(props)

        def kv(key: str) -> str:
            value = self.schema(props[key], f"{name}-{key}", root)
            return f'{literal(json.dumps(key, ensure_ascii=False))} ws ":" ws {value}'

        # Keys in declared order (the order templates render them in); optional ones
        # may be skipped. Each key appears at most once and unknown keys are not
        # allowed. ``rest[i]``: keys i.. after at least one key was written;
        # ``first[i]``: keys i.. with nothing written yet.
        pairs = [kv(k) for k in keys]
        n = len(keys)
        rest: list[str] = [""] * (n + 1)
        for i in range(n - 1, 0, -1):  # rest[0] is never needed
            item = f'ws "," ws {pairs[i]}'
            tail = rest[i + 1]
            if keys[i] not in required:
                item = f"({item})?"
            body = f"{item} {tail}".strip()
            rest[i] = self.add(f"{name}-rest{i}", body)
        first: list[str] = [""] * (n + 1)
        for i in range(n - 1, -1, -1):
            this = f"{pairs[i]} {rest[i + 1] if i + 1 < n else ''}".strip()
            if keys[i] in required:
                first[i] = this
                continue
            later = first[i + 1]
            if not later:
                first[i] = f"({this})?"
            elif later.endswith("?"):  # nothing required later: all of it is optional
                first[i] = f"(({this}) | {later[:-1]})?"
            else:
                first[i] = f"(({this}) | {self.add(f'{name}-from{i + 1}', later)})"
        return self.add(name, f'"{{" ws {first[0]} ws "}}"')


def _resolve_ref(root: dict[str, Any], ref: str) -> Any:
    if not ref.startswith("#/"):
        return None
    node: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else f"x{ord(c):x}" for c in s)


# -- whole-response grammars ---------------------------------------------------


def tool_call_grammar(
    tools: list[ToolSpec],
    fmt: str,
    reasoning_tags: list[tuple[str, str]] | None = None,
    *,
    reasoning_starts_open: bool = False,
    calls: bool = True,
) -> str:
    """Grammar for a full response that may end in tool calls of format ``fmt``.

    ``calls=False``: the tools stay in the prompt (so the prompt cache stays valid) but
    the response must be plain text - used to force a final answer.
    """
    if fmt not in TOOL_FORMATS:
        raise ValueError(f"no grammar for tool format {fmt!r}")
    g = GrammarBuilder()

    if not calls:
        opener = "<|tools_prefix|>" if fmt == "apertus" else "<tool_call>"
        tools_rule = None
    elif fmt == "apertus":
        opener, closer = "<|tools_prefix|>", "<|tools_suffix|>"
        calls = []
        for t in tools:
            args = g.schema(t.parameters, f"args-{t.name}")
            key = literal(json.dumps(t.name, ensure_ascii=False))
            calls.append(g.add(f"call-{t.name}", f'"{{" ws {key} ws ":" ws {args} ws "}}"'))
        call = g.add("call", " | ".join(calls))
        tools_rule = g.add(
            "tools",
            f'{literal(opener + "[")} ws {call} (ws "," ws {call})* ws "]" {literal(closer)}',
        )
    else:  # hermes
        opener = "<tool_call>"
        calls = []
        for t in tools:
            args = g.schema(t.parameters, f"args-{t.name}")
            name = literal(json.dumps(t.name, ensure_ascii=False))
            calls.append(
                g.add(
                    f"call-{t.name}",
                    f'"{{" ws "\\"name\\"" ws ":" ws {name} ws "," ws '
                    f'"\\"arguments\\"" ws ":" ws {args} ws "}}"',
                )
            )
        call = g.add("call", " | ".join(calls))
        block = g.add("block", f'"<tool_call>" ws {call} ws "</tool_call>"')
        tools_rule = g.add("tools", f"{block} (ws {block})* ws")

    tags = [(o, c) for o, c in (reasoning_tags or []) if o and c]
    reasoning = None
    if tags:
        alts = []
        for i, (open_tag, close_tag) in enumerate(tags):
            body = g.text_without(f"think{i}", [close_tag])
            alts.append(f"{literal(open_tag)} {body} {literal(close_tag)}")
            if reasoning_starts_open:
                alts.append(f"{body} {literal(close_tag)}")
        reasoning = g.add("reasoning", " | ".join(alts))

    # Free text may not spell the tool opener (nor start a reasoning block twice).
    content = g.text_without("content", [opener])
    root = f"{reasoning}? {content}" if reasoning else content
    if tools_rule:
        root += f" {tools_rule}?"
    rules = {"root": root, **g.rules}
    g.rules = rules
    return g.build()


def json_grammar(schema: dict[str, Any]) -> str:
    """Grammar for a response that is one JSON value matching ``schema``.

    An alternative to ``response_format`` for llama-server models run with
    ``--special`` (e.g. Apertus): there the end-of-turn token shows up in the text
    and the server's json_schema parser rejects the reply with a 500.
    """
    g = GrammarBuilder()
    g.add("root", "")  # keep root first
    g.rules["root"] = f"ws {g.schema(schema, 'value-root')} ws"
    return g.build()
