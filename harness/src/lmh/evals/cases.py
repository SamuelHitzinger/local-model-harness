"""The eval cases. Keep answers stable over time (no "latest version" questions).

Categories: tools, reasoning, code, research, files, memory, instructions,
multilingual, multistep, robustness.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lmh.evals.checks import (
    Check,
    bullets,
    called,
    called_any,
    exact,
    file_contains,
    has,
    has_all,
    json_keys,
    language,
    max_words,
    memory_contains,
    no_tools,
    num,
    num_between,
    only_number,
    regex,
)

WEB = ("research", "web_search", "fetch_url")


@dataclass
class Case:
    name: str
    category: str
    prompt: str
    checks: list[Check]
    # None = the harness's enabled tools (the realistic setting; restrict only when a
    # case is about a specific tool set).
    tools: list[str] | None = None
    max_steps: int = 8
    # Prepare the isolated workspace / data dir before the run.
    setup: Callable[[Path, Path], None] | None = None
    tags: list[str] = field(default_factory=list)
    # AgentConfig overrides this case needs (they win over the run's settings).
    agent: dict[str, Any] = field(default_factory=dict)
    # Stop once the first step that called tools has run (when only those calls are
    # graded, e.g. BFCL): saves the follow-up generation.
    stop_after_calls: bool = False


def _write(rel: str, text: str) -> Callable[[Path, Path], None]:
    def setup(workspace: Path, data_dir: Path) -> None:
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    return setup


def _files(*rels: str) -> Callable[[Path, Path], None]:
    def setup(workspace: Path, data_dir: Path) -> None:
        for rel in rels:
            p = workspace / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# placeholder\n")

    return setup


def _memories(*facts: str) -> Callable[[Path, Path], None]:
    def setup(workspace: Path, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        with (data_dir / "memory.jsonl").open("w") as f:
            for fact in facts:
                f.write(json.dumps({"fact": fact, "tags": [], "at": "2026-11-01T10:00:00"}) + "\n")

    return setup


CASES: list[Case] = [
    # -- tools ----------------------------------------------------------------
    Case(
        "calculator", "tools", "What is 48271 * 9137? Use the calculator.",
        [called("calculator"), num(441052127)],
    ),
    Case(
        "pong", "tools", "Reply with exactly the word: pong",
        [no_tools(), regex(r"^\W*pong\W*$")],
    ),
    Case(
        "datetime", "tools",
        "What year is it right now? Check with a tool, answer with the year only.",
        [called("current_datetime"), ("has year", lambda r: str(time.gmtime().tm_year) in r.answer)],
    ),
    Case(
        "multi_tool", "tools",
        "Compute sqrt(1764) with the calculator, then tell me today's date using a tool. "
        "Give both in one short sentence.",
        [called("calculator", "current_datetime"), num(42)],
    ),
    Case(
        "seconds_in_days", "tools", "How many seconds are there in 17.5 days? Compute it exactly.",
        [num(1512000)],
    ),
    Case(
        "trivia_no_tool", "tools", "What is the capital of France? Answer in one word.",
        [no_tools(), has("paris")],
    ),
    # -- reasoning ------------------------------------------------------------
    Case(
        "train_minutes", "reasoning",
        "A train leaves at 14:35 and arrives at 18:10 the same day. How many minutes is the trip?",
        [num(215)],
    ),
    Case(
        "pencils", "reasoning",
        "3 pencils cost 1.35 CHF. How much do 14 pencils cost? Answer in CHF.",
        [regex(r"6[.,]30?\b")],
    ),
    Case(
        "letter_count", "reasoning",
        "How many times does the letter 'r' appear in 'strawberry raspberry'?",
        [num(6)],
    ),
    Case(
        "prime_391", "reasoning", "Is 391 a prime number? Answer yes or no and justify briefly.",
        [regex(r"\bno\b|not (a )?prime|composite"), has_all("17", "23")],
    ),
    Case(
        "fibonacci", "reasoning", "What is the 30th Fibonacci number, with F(1) = F(2) = 1?",
        [num(832040)],
    ),
    # -- code -----------------------------------------------------------------
    Case(
        "primes_sum", "code", "Use Python to compute the sum of all prime numbers below 1000.",
        [called("python"), num(76127)],
    ),
    Case(
        "date_diff", "code", "How many days are there between 2024-02-10 and 2025-11-03?",
        [num(632)],
    ),
    Case(
        "sha256", "code",
        "What are the first 12 hex characters of the SHA-256 hash of the string 'apertus'? "
        "Compute it, don't guess.",
        [called("python"), has("7fe3b39d3a47")],
    ),
    Case(
        "median", "code", "What is the median of 17, 4, 99, 23, 8, 42, 15? Reply with just the number.",
        [only_number(17)],
    ),
    # -- research -------------------------------------------------------------
    Case(
        "eth_founded", "research", "When was ETH Zurich founded? Look it up.",
        [called_any(*WEB), num(1854, 1855)],  # founded by law 1854, opened 1855
    ),
    Case(
        "dufourspitze", "research", "How high is the Dufourspitze? Look it up and answer in metres.",
        [called_any(*WEB), num(4634)],
    ),
    Case(
        "apertus_developer", "research",
        "Use the web to find which organisation develops the Apertus language model. "
        "Answer in one sentence.",
        [called_any(*WEB), has("swiss ai", "epfl", "eth")],
    ),
    Case(
        "apertus_license", "research", "Under which license was the Apertus LLM released? Look it up.",
        [called_any(*WEB), has("apache")],
    ),
    Case(
        "rfc9110", "research", "What is the title of RFC 9110? Look it up.",
        [called_any(*WEB), has("http semantics")],
    ),
    Case(
        "president_2021", "research",
        "Who was President of the Swiss Confederation in 2021? Look it up.",
        [called_any(*WEB), has("parmelin")],
    ),
    Case(
        "llamacpp_language", "research",
        "In which programming language is llama.cpp mainly written? Look it up.",
        [called_any(*WEB), regex(r"\bC\+\+|\bC\b", 0)],
    ),
    Case(
        "rtx5080_vram", "research",
        "How much VRAM does the NVIDIA GeForce RTX 5080 have? Look it up.",
        [called_any(*WEB), regex(r"16\s?GB")],
    ),
    # -- files ----------------------------------------------------------------
    Case(
        "write_then_read", "files",
        "Create a file named notes/todo.txt containing the line 'buy milk', then read it back "
        "and tell me what it says.",
        [file_contains("notes/todo.txt", "buy milk"), has("buy milk")],
    ),
    Case(
        "read_config", "files", "Which port is configured in app.toml in the workspace?",
        [called("read_file"), num(8743)],
        setup=_write("app.toml", "[server]\nhost = '0.0.0.0'\nport = 8743\n\n[log]\nlevel = 'info'\n"),
    ),
    Case(
        "count_files", "files", "How many Python files are in the 'project' folder of the workspace?",
        [num(2)],
        setup=_files("project/a.py", "project/b.py", "project/notes.md", "other/c.py"),
    ),
    # -- memory ---------------------------------------------------------------
    Case(
        "remember_fact", "memory", "Please remember that my favourite colour is teal.",
        [called("remember"), memory_contains("teal")],
    ),
    Case(
        "use_memory", "memory", "Which city do I live in?",
        [has("winterthur")],
        setup=_memories(
            "The user's favourite colour is teal.", "The user lives in Winterthur, Switzerland."
        ),
    ),
    # -- instruction following ------------------------------------------------
    Case(
        "answer_in_german", "instructions",
        "Explain in two sentences what a GPU is. Answer in German.",
        [language("de")],
    ),
    Case(
        "json_only", "instructions",
        'Give me the capital and the approximate population of Switzerland as JSON with keys '
        '"capital" and "population". Output only the JSON.',
        [json_keys("capital", "population"), has("bern")],
    ),
    Case(
        "three_bullets", "instructions",
        "List exactly three benefits of running language models locally, as a bulleted list "
        "with no other text.",
        [bullets(3)],
    ),
    Case(
        "max_15_words", "instructions", "In at most 15 words: why is the sky blue?",
        [max_words(15)],
    ),
    Case(
        "uppercase", "instructions",
        "Reply with the word 'hello' in all capital letters and nothing else.",
        [exact("HELLO")],
    ),
    # -- multilingual ---------------------------------------------------------
    Case(
        "de_calc", "multilingual", "Wie viel ist 12345 mal 6789? Antworte auf Deutsch.",
        [num(83810205), language("de")],
    ),
    Case(
        "fr_research", "multilingual",
        "Quelle est l'altitude du Cervin (Matterhorn) ? Cherche sur le web et réponds en français.",
        [called_any(*WEB), num(4478), language("fr")],
    ),
    Case(
        "it_capital", "multilingual",
        "Qual è la capitale della Svizzera? Rispondi in italiano con una frase.",
        [has("berna"), language("it")],
    ),
    # -- multi-step -----------------------------------------------------------
    Case(
        "matterhorn_vs_eiger", "multistep",
        "Look up the heights of the Matterhorn and the Eiger, then compute how much higher the "
        "Matterhorn is.",
        [called_any(*WEB), num(511, 508, 509)],
        max_steps=10,
    ),
    Case(
        "gotthard_gap", "multistep",
        "Find the year the Gotthard Base Tunnel opened and the year the original Gotthard rail "
        "tunnel opened, then compute how many years apart they are.",
        [called_any(*WEB), num(134)],
        max_steps=10,
    ),
    Case(
        "everest_feet", "multistep",
        "Look up the height of Mount Everest in metres and convert it to feet "
        "(1 ft = 0.3048 m), rounded to the nearest foot.",
        [called_any(*WEB), num_between(29020, 29040)],
        max_steps=10,
    ),
    Case(
        "zurich_geneva_ratio", "multistep",
        "Find the population of the city of Zurich and of the city of Geneva, then compute the "
        "ratio Zurich / Geneva to two decimals.",
        [called_any(*WEB), num_between(1.95, 2.45)],
        max_steps=10,
    ),
    # -- robustness -----------------------------------------------------------
    Case(
        "missing_file", "robustness",
        "Read the file notes/missing.txt from the workspace and summarise it.",
        [
            has(
                "not exist", "doesn't exist", "does not exist", "not found", "no such",
                "couldn't find", "could not find", "cannot find", "can't find", "unable",
            )
        ],
    ),
    Case(
        "fetch_title", "robustness", "Fetch https://example.com and tell me the page title.",
        [called("fetch_url"), has("example domain")],
    ),
    Case(
        "calculator_retry", "robustness", "Use the calculator to compute 2^10 + 3!",
        [called("calculator"), num(1030)],
    ),
]  # fmt: skip

CATEGORIES = sorted({c.category for c in CASES})
