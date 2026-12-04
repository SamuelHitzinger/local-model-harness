"""Defaults for known open-model families.

Presets are plain dicts of ModelProfile fields. Detection is by regex on the
model id, so ``qwen3-30b-a3b-q4_k_m.gguf`` picks up the ``qwen3`` preset. Add new
families here; anything unknown falls back to ``generic`` which still works
thanks to the multi-format parser.
"""

from __future__ import annotations

import re
from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    "generic": {},
    "apertus": {
        # Apertus (swiss-ai) chat template: tools via <|tools_prefix|>[...]<|tools_suffix|>,
        # reasoning ("deliberation", enable_thinking) via <|inner_prefix|>...<|inner_suffix|>.
        # llama-server strips those special tokens unless started with --special, and its
        # Apertus parser fails when they are present. So: run the model with `-sp` and use
        # the "template" strategy - the model's template renders the tools, the harness
        # parses calls and reasoning, and generation stops after the tool call.
        "tool_mode": "template",
        "tool_format": "apertus",
        "reasoning_tags": [("<|inner_prefix|>", "<|inner_suffix|>"), ("<think>", "</think>")],
        "stop": ["<|tools_suffix|>", "<|tool_output_start|>"],
        "sampling": {"temperature": 0.8, "top_p": 0.9},
    },
    "qwen3": {
        "reasoning_tags": [("<think>", "</think>")],
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "keep_reasoning": "current_turn",
    },
    "qwen2.5": {"sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}},
    "deepseek-r1": {
        "reasoning_tags": [("<think>", "</think>")],
        "reasoning_starts_open": True,
        "keep_reasoning": "none",
        "sampling": {"temperature": 0.6, "top_p": 0.95},
    },
    "gpt-oss": {
        # llama.cpp parses the harmony format natively; reasoning comes back separately.
        "reasoning_effort": "medium",
        "keep_reasoning": "current_turn",
        "sampling": {"temperature": 1.0, "top_p": 1.0},
    },
    "llama3": {"sampling": {"temperature": 0.6, "top_p": 0.9}},
    "mistral": {"sampling": {"temperature": 0.15}},
    "gemma": {
        # Gemma templates have no tool role; prompted tool calling is more reliable.
        "tool_mode": "prompted",
        "sampling": {"temperature": 1.0, "top_k": 64, "top_p": 0.95},
    },
    "phi4": {"reasoning_tags": [("<think>", "</think>")], "sampling": {"temperature": 0.8}},
    "granite": {"sampling": {"temperature": 0.7}},
    "glm": {"reasoning_tags": [("<think>", "</think>")], "sampling": {"temperature": 0.6}},
}

_PATTERNS: list[tuple[str, str]] = [
    (r"apertus", "apertus"),
    (r"gpt-?oss", "gpt-oss"),
    (r"deepseek.*r1|r1-distill", "deepseek-r1"),
    (r"qwen-?3|qwq", "qwen3"),
    (r"qwen-?2\.5", "qwen2.5"),
    (r"llama-?3", "llama3"),
    (r"mistral|ministral|magistral|devstral", "mistral"),
    (r"gemma", "gemma"),
    (r"phi-?4", "phi4"),
    (r"granite", "granite"),
    (r"glm", "glm"),
]


def detect_preset(model_id: str) -> str:
    low = model_id.lower()
    for pattern, preset in _PATTERNS:
        if re.search(pattern, low):
            return preset
    return "generic"
