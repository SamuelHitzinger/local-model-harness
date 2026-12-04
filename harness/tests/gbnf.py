"""A tiny backtracking GBNF matcher for tests: does a grammar accept a string?

Covers the subset our grammar builder emits (literals, character classes,
references, groups, alternatives, ``? * +`` and ``{m,n}``). Slow and only meant
for short inputs.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

Node = tuple[Any, ...]

_ESC = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "]": "]", "[": "[", "-": "-",
        "^": "^", "/": "/"}  # fmt: skip


def _escape(text: str, i: int) -> tuple[str, int]:
    c = text[i]
    if c == "x":
        return chr(int(text[i + 1 : i + 3], 16)), i + 3
    if c == "u":
        return chr(int(text[i + 1 : i + 5], 16)), i + 5
    return _ESC[c], i + 1


class _Parser:
    def __init__(self, text: str) -> None:
        self.t, self.i = text, 0

    def ws(self) -> None:
        while self.i < len(self.t) and self.t[self.i] in " \t":
            self.i += 1

    def alt(self) -> Node:
        seqs = [self.seq()]
        while self.peek() == "|":
            self.i += 1
            seqs.append(self.seq())
        return ("alt", seqs)

    def peek(self) -> str:
        self.ws()
        return self.t[self.i] if self.i < len(self.t) else ""

    def seq(self) -> Node:
        items = []
        while (c := self.peek()) and c not in "|)":
            items.append(self.postfix(self.atom()))
        return ("seq", items)

    def atom(self) -> Node:
        c = self.t[self.i]
        if c == '"':
            self.i += 1
            out = []
            while self.t[self.i] != '"':
                if self.t[self.i] == "\\":
                    ch, self.i = _escape(self.t, self.i + 1)
                else:
                    ch, self.i = self.t[self.i], self.i + 1
                out.append(ch)
            self.i += 1
            return ("lit", "".join(out))
        if c == "[":
            self.i += 1
            neg = self.t[self.i] == "^"
            self.i += neg
            ranges = []
            while self.t[self.i] != "]":
                lo = self.char()
                if self.t[self.i] == "-" and self.t[self.i + 1] != "]":
                    self.i += 1
                    ranges.append((lo, self.char()))
                else:
                    ranges.append((lo, lo))
            self.i += 1
            return ("cls", neg, ranges)
        if c == "(":
            self.i += 1
            node = self.alt()
            assert self.peek() == ")", self.t[self.i :]
            self.i += 1
            return node
        m = re.compile(r"[a-zA-Z0-9-]+").match(self.t, self.i)
        assert m, f"bad grammar at {self.t[self.i : self.i + 30]!r}"
        self.i = m.end()
        return ("ref", m.group())

    def char(self) -> str:
        if self.t[self.i] == "\\":
            ch, self.i = _escape(self.t, self.i + 1)
            return ch
        self.i += 1
        return self.t[self.i - 1]

    def postfix(self, node: Node) -> Node:
        while self.i < len(self.t):
            c = self.t[self.i]
            if c in "?*+":
                self.i += 1
                node = ("rep", node, 1 if c == "+" else 0, 1 if c == "?" else None)
            elif c == "{":
                m = re.compile(r"\{(\d+)(,(\d*))?\}").match(self.t, self.i)
                assert m
                self.i = m.end()
                lo = int(m.group(1))
                hi = lo if m.group(2) is None else (int(m.group(3)) if m.group(3) else None)
                node = ("rep", node, lo, hi)
            else:
                break
        return node


def parse(grammar: str) -> dict[str, Node]:
    rules = {}
    for line in grammar.splitlines():
        if line.strip():
            name, body = line.split("::=", 1)
            rules[name.strip()] = _Parser(body).alt()
    return rules


def accepts(grammar: str, text: str, start: str = "root") -> bool:
    rules = parse(grammar)

    def m(node: Node, i: int) -> Iterator[int]:
        kind = node[0]
        if kind == "lit":
            if text.startswith(node[1], i):
                yield i + len(node[1])
        elif kind == "cls":
            if i < len(text):
                hit = any(lo <= text[i] <= hi for lo, hi in node[2])
                if hit != node[1]:
                    yield i + 1
        elif kind == "ref":
            yield from m(rules[node[1]], i)
        elif kind == "alt":
            for s in node[1]:
                yield from m(s, i)
        elif kind == "seq":
            yield from seq(node[1], 0, i)
        elif kind == "rep":
            yield from rep(node[1], node[2], node[3], i, 0)

    def seq(items: list[Node], k: int, i: int) -> Iterator[int]:
        if k == len(items):
            yield i
            return
        for j in m(items[k], i):
            yield from seq(items, k + 1, j)

    def rep(node: Node, lo: int, hi: int | None, i: int, count: int) -> Iterator[int]:
        if hi is None or count < hi:
            for j in m(node, i):
                if j > i:  # progress only (no infinite empty loops)
                    yield from rep(node, lo, hi, j, count + 1)
        if count >= lo:
            yield i

    return any(end == len(text) for end in m(rules[start], 0))
