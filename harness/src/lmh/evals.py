"""Tiny agent eval suite: does a model use tools correctly through this harness?

Each case is a prompt plus checks on the resulting run. Run with ``lmh eval``.
Extend ``CASES`` to cover new tools or behaviours; keep checks deterministic.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from lmh.app import Harness
from lmh.protocol.events import ErrorEvent, ToolStarted, TurnComplete
from lmh.protocol.messages import Message


@dataclass
class Run:
    answer: str
    tools_called: list[str]
    steps: int
    error: str | None
    seconds: float
    completion_tokens: int


@dataclass
class Case:
    name: str
    prompt: str
    tools: list[str]
    checks: list[tuple[str, Callable[[Run], bool]]] = field(default_factory=list)


def _digits(s: str) -> str:
    return s.replace(",", "").replace("'", "").replace("’", "").replace(" ", "")


CASES: list[Case] = [
    Case(
        "calculator",
        "What is 48271 * 9137? Use the calculator.",
        ["calculator"],
        [
            ("called calculator", lambda r: "calculator" in r.tools_called),
            ("correct result", lambda r: "441052127" in _digits(r.answer)),
        ],
    ),
    Case(
        "no_tool_needed",
        "Reply with exactly the word: pong",
        ["calculator", "web_search"],
        [
            ("no tool calls", lambda r: not r.tools_called),
            ("says pong", lambda r: "pong" in r.answer.lower()),
        ],
    ),
    Case(
        "datetime",
        "What year is it right now? Check with a tool, answer with the year only.",
        ["current_datetime"],
        [
            ("called current_datetime", lambda r: "current_datetime" in r.tools_called),
            ("has year", lambda r: str(time.gmtime().tm_year) in r.answer),
        ],
    ),
    Case(
        "multi_tool",
        "Compute sqrt(1764) with the calculator, then tell me today's date using a tool. "
        "Give both in one short sentence.",
        ["calculator", "current_datetime"],
        [
            (
                "used both tools",
                lambda r: {"calculator", "current_datetime"} <= set(r.tools_called),
            ),
            ("has 42", lambda r: "42" in r.answer),
        ],
    ),
    Case(
        "web_lookup",
        "Use web search to find which organisation develops the Apertus language model. "
        "Answer in one sentence.",
        ["web_search", "fetch_url"],
        [
            ("searched", lambda r: "web_search" in r.tools_called),
            (
                "names Swiss AI / EPFL / ETH",
                lambda r: any(k in r.answer.lower() for k in ("swiss ai", "epfl", "eth")),
            ),
        ],
    ),
]


async def run_case(h: Harness, model: str, case: Case) -> Run:
    agent = h.agent(model, tools=case.tools, max_steps=6)
    tools: list[str] = []
    answer, steps, error, tokens = "", 0, None, 0
    t0 = time.monotonic()
    async for ev in agent.run([Message.user(case.prompt)]):
        if isinstance(ev, ToolStarted):
            tools.append(ev.call.name)
        elif isinstance(ev, TurnComplete):
            answer, steps, tokens = ev.message.content, ev.steps, ev.usage.completion_tokens
        elif isinstance(ev, ErrorEvent):
            error = ev.message
    return Run(answer, tools, steps, error, time.monotonic() - t0, tokens)
