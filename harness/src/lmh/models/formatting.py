"""Translate harness messages into OpenAI chat payload messages.

Two strategies:

* native   - tool calls/results use OpenAI ``tool_calls`` / ``role: tool`` and the
             server's chat template renders them for the model.
* prompted - tools are described in the system prompt; calls and results are
             written as plain text (Hermes-style tags) so that *any* model,
             including ones without tool support in their template, can use them.
"""

from __future__ import annotations

import json
from typing import Any

from lmh.models.profile import ModelProfile
from lmh.protocol.messages import Message, ToolCall, ToolSpec

PROMPTED_TOOLS_TEMPLATE = """\
# Tools

You have access to the following tools. Use them whenever they help you give a \
correct, up-to-date answer; do not guess facts you can look up.

<tools>
{tools}
</tools>

To call a tool, write a tool call block exactly like this (JSON inside the tags):

<tool_call>
{{"name": "tool_name", "arguments": {{"arg": "value"}}}}
</tool_call>

Rules:
- You may think before calling tools. You may emit several <tool_call> blocks at once.
- After your tool call blocks, STOP and wait. Results will arrive as <tool_response> blocks.
- Never invent tool results. When you have what you need, answer the user normally \
without any tool call block."""


def render_prompted_tools(tools: list[ToolSpec]) -> str:
    lines = [
        json.dumps(
            {"name": t.name, "description": t.description, "parameters": t.parameters},
            ensure_ascii=False,
        )
        for t in tools
    ]
    return PROMPTED_TOOLS_TEMPLATE.format(tools="\n".join(lines))


HARNESS = "harness"  # Message.name of notes the harness adds as user messages


def _reasoning_cutoff(messages: list[Message], keep: str) -> int:
    """Index from which assistant reasoning is sent back to the model."""
    if keep == "all":
        return 0
    if keep == "none":
        return len(messages)
    # Harness notes (name="harness", e.g. a revision request) are part of the turn.
    last_user = max(
        (i for i, m in enumerate(messages) if m.role == "user" and m.name != HARNESS),
        default=-1,
    )
    return last_user + 1


# Apertus servers (vLLM on Keera and CSCS) reject a request whose history holds a tool
# call with empty arguments ("{}": HTTP 400 "Invalid tool call"), which happens for
# argument-less tools and for calls whose arguments could not be parsed.
EMPTY_ARGS_PLACEHOLDER = '{"_": null}'


def _native_arguments(call: ToolCall, profile: ModelProfile) -> str:
    if not call.arguments and profile.tool_format == "apertus":
        return EMPTY_ARGS_PLACEHOLDER
    return call.arguments_json()


def to_native(messages: list[Message], profile: ModelProfile) -> list[dict[str, Any]]:
    cutoff = _reasoning_cutoff(messages, profile.keep_reasoning)
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if m.role == "assistant":
            d: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": _native_arguments(c, profile)},
                    }
                    for c in m.tool_calls
                ]
            if m.reasoning and i >= cutoff:
                d["reasoning_content"] = m.reasoning
            out.append(d)
        elif m.role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m.tool_call_id,
                    "name": m.name,
                    "content": m.content,
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


def to_prompted(messages: list[Message], profile: ModelProfile) -> list[dict[str, Any]]:
    cutoff = _reasoning_cutoff(messages, profile.keep_reasoning)
    open_tag, close_tag = (profile.reasoning_tags or [("<think>", "</think>")])[0]
    out: list[dict[str, Any]] = []
    pending_results: list[str] = []

    def flush_results() -> None:
        if pending_results:
            out.append({"role": "user", "content": "\n".join(pending_results)})
            pending_results.clear()

    for i, m in enumerate(messages):
        if m.role == "tool":
            pending_results.append(
                f'<tool_response name="{m.name}">\n{m.content}\n</tool_response>'
            )
            continue
        flush_results()
        if m.role == "assistant":
            parts = []
            if m.reasoning and i >= cutoff:
                parts.append(f"{open_tag}\n{m.reasoning}\n{close_tag}")
            if m.content:
                parts.append(m.content)
            for c in m.tool_calls:
                call = {"name": c.name, "arguments": c.arguments}
                parts.append(f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>")
            out.append({"role": "assistant", "content": "\n".join(parts)})
        else:
            out.append({"role": m.role, "content": m.content})
    flush_results()
    # Tool results travel as user messages here; merge them with a following user
    # message (e.g. a harness note) - many templates require strict alternation.
    merged: list[dict[str, Any]] = []
    for d in out:
        if merged and d["role"] == "user" and merged[-1]["role"] == "user":
            merged[-1] = {**merged[-1], "content": f"{merged[-1]['content']}\n\n{d['content']}"}
        else:
            merged.append(d)
    return merged
