from pathlib import Path
from typing import Annotated

import httpx

from lmh.agent.loop import Agent, AgentConfig
from lmh.app import build_profile
from lmh.models.client import ModelClient
from lmh.protocol.events import TurnComplete
from lmh.protocol.messages import Message
from lmh.providers.base import ProviderError, RawDelta
from lmh.tools.base import ToolContext, tool
from lmh.tools.builtin import BUILTIN_TOOLS
from lmh.tools.registry import ToolRegistry


@tool
def add(a: Annotated[int, "first"], b: Annotated[int, "second"]) -> str:
    """Add two integers."""
    return str(a + b)


def make_agent(provider, tmp_path: Path, mode="auto", tools=(add,)) -> Agent:
    profile = build_profile("m", {"provider": "fake", "model": "qwen3-8b", "tool_mode": mode})
    ctx = ToolContext(workspace=tmp_path, data_dir=tmp_path, http=httpx.AsyncClient())
    return Agent(ModelClient(profile, provider), ToolRegistry(tools), ctx, AgentConfig(max_steps=4))


async def run(agent, text="what is 2+3?"):
    events = [ev async for ev in agent.run([Message.user(text)])]
    final = next(e for e in events if isinstance(e, TurnComplete))
    return events, final


async def test_text_tool_call_loop(scripted, tmp_path):
    p = scripted(
        [
            '<think>use add</think><tool_call>{"name": "add", "arguments": {"a": 2, "b": "3"}}</tool_call>',
            "<think>got 5</think>The answer is 5.",
        ]
    )
    events, final = await run(make_agent(p, tmp_path))
    assert final.message.content == "The answer is 5."
    tool_end = next(e for e in events if e.type == "tool_end")
    assert tool_end.output == "5" and not tool_end.is_error  # "3" coerced to int
    # Native strategy: tools sent in payload; second request carries the tool result.
    assert "tools" in p.payloads[0]
    second = p.payloads[1]["messages"]
    assert second[-1]["role"] == "tool" and second[-1]["content"] == "5"
    # Interleaved thinking: reasoning of the current turn is sent back.
    assert second[-2]["reasoning_content"] == "use add"


async def test_native_tool_calls(scripted, tmp_path):
    p = scripted(
        [
            [
                RawDelta(reasoning="thinking"),
                RawDelta(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "x",
                            "function": {"name": "add", "arguments": '{"a":1,"b":1}'},
                        }
                    ]
                ),
                RawDelta(finish_reason="tool_calls"),
            ],
            "2",
        ]
    )
    _, final = await run(make_agent(p, tmp_path))
    assert final.message.content == "2" and final.steps == 2


async def test_prompted_mode_formats_history(scripted, tmp_path):
    p = scripted(
        [
            '<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>',
            "3",
        ]
    )
    await run(make_agent(p, tmp_path, mode="prompted"))
    first, second = p.payloads
    assert "tools" not in first
    assert "<tools>" in first["messages"][0]["content"]
    assert second["messages"][-1]["role"] == "user"
    assert "<tool_response" in second["messages"][-1]["content"]


async def test_auto_falls_back_to_prompted(scripted, tmp_path):
    class Rejecting(scripted):
        async def stream_chat(self, payload):
            if "tools" in payload:
                raise ProviderError(
                    "tools not supported", status=400, body="tools param unsupported"
                )
                yield  # pragma: no cover
            async for d in super().stream_chat(payload):
                yield d

    p = Rejecting(["plain answer"])
    agent = make_agent(p, tmp_path)
    _, final = await run(agent)
    assert final.message.content == "plain answer"
    assert agent.client.tool_strategy == "prompted"


async def test_bad_tool_call_is_reported_back(scripted, tmp_path):
    p = scripted(
        [
            '<tool_call>{"name": "nope", "arguments": {}}</tool_call>',
            '<tool_call>{"name": "add", "arguments": {"a": "x"}}</tool_call>',
            "gave up",
        ]
    )
    events, final = await run(make_agent(p, tmp_path))
    errors = [e.output for e in events if e.type == "tool_end"]
    assert "unknown tool" in errors[0]
    assert "Invalid arguments" in errors[1]
    assert final.message.content == "gave up"


async def test_step_limit_forces_answer(scripted, tmp_path):
    call = '<tool_call>{"name": "add", "arguments": {"a": 1, "b": 1}}</tool_call>'
    p = scripted([call, call, call, call + "final anyway"])
    _, final = await run(make_agent(p, tmp_path))
    assert final.steps == 4
    assert final.message.tool_calls == []
    assert "limit reached" in p.payloads[-1]["messages"][-1]["content"]


async def test_builtin_calculator_and_files(tmp_path):
    ctx = ToolContext(workspace=tmp_path, data_dir=tmp_path, http=httpx.AsyncClient())
    reg = ToolRegistry(BUILTIN_TOOLS.values())
    from lmh.protocol.messages import ToolCall

    r = await reg.execute(
        ToolCall(name="calculator", arguments={"expression": "sqrt(16) + 2**3"}), ctx
    )
    assert r.output == "12.0"
    r = await reg.execute(
        ToolCall(name="write_file", arguments={"path": "a/b.txt", "content": "hi"}), ctx
    )
    assert not r.is_error and (tmp_path / "a/b.txt").read_text() == "hi"
    r = await reg.execute(ToolCall(name="read_file", arguments={"path": "../etc/passwd"}), ctx)
    assert r.is_error and "outside the workspace" in r.output
    await reg.execute(ToolCall(name="remember", arguments={"fact": "The user likes Apertus"}), ctx)
    r = await reg.execute(ToolCall(name="recall", arguments={"query": "apertus"}), ctx)
    assert "The user likes Apertus" in r.output


async def test_duplicate_calls_execute_once(scripted, tmp_path):
    runs = []

    @tool
    def ping(x: int) -> str:
        """ping"""
        runs.append(x)
        return f"pong {x}"

    call = '<tool_call>{"name": "ping", "arguments": {"x": 1}}</tool_call>'
    p = scripted([call + call, "done"])
    events, _ = await run(make_agent(p, tmp_path, tools=(ping,)))
    ends = [e for e in events if e.type == "tool_end"]
    assert runs == [1] and len(ends) == 2
    assert ends[0].call.id != ends[1].call.id  # each call still gets its own result


async def test_template_strategy_apertus(scripted, tmp_path):
    p = scripted(
        [
            '<|inner_prefix|>need add<|inner_suffix|><|tools_prefix|>[{"add": {"a": 2, "b": 2}}]',
            "<|inner_prefix|>got it<|inner_suffix|>4<|assistant_end|>",
        ]
    )
    profile = build_profile("apertus-8b", {"provider": "fake"})
    assert profile.tool_mode == "template"
    ctx = ToolContext(workspace=tmp_path, data_dir=tmp_path, http=httpx.AsyncClient())
    agent = Agent(ModelClient(profile, p), ToolRegistry([add]), ctx, AgentConfig(max_steps=4))
    events, final = await run(agent)
    first = p.payloads[0]
    assert "tools" not in first
    assert first["chat_template_kwargs"]["tools"][0]["function"]["name"] == "add"
    assert "<|tools_suffix|>" in first["stop"]
    assert next(e for e in events if e.type == "tool_end").output == "4"
    assert p.payloads[1]["messages"][-1]["role"] == "tool"  # native history format
    assert final.message.content == "4" and final.message.reasoning == "got it"
