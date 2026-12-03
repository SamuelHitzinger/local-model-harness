import json

from fastapi.testclient import TestClient

from lmh.app import Harness
from lmh.config import Config, ProviderConfig
from lmh.server import create_app


def make_client(provider):
    h = Harness(
        Config(
            providers={"fake": ProviderConfig(base_url="http://x/v1")},
            models={"m": {"model": "qwen3-8b"}},
        )
    )
    original_start = h.start

    async def start(**kw):
        await original_start(discover=False, mcp=False)
        h.providers["fake"] = provider
        h._clients.clear()

    h.start = start
    return TestClient(create_app(h))


def test_adapter_mode_returns_openai_tool_calls(scripted):
    p = scripted(
        [
            '<think>hmm</think><tool_call>{"name": "get_weather", "arguments": {"city": "Bern"}}</tool_call>'
        ]
    )
    with make_client(p) as c:
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {"type": "object"}},
                    }
                ],
            },
        )
    body = r.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]["function"]
    assert call["name"] == "get_weather" and json.loads(call["arguments"]) == {"city": "Bern"}
    assert choice["message"]["reasoning_content"] == "hmm"


def test_agent_mode_streams(scripted):
    p = scripted(
        [
            '<tool_call>{"name": "calculator", "arguments": {"expression": "6*7"}}</tool_call>',
            "It is 42.",
        ]
    )
    with make_client(p) as c:
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": "6*7?"}],
            },
        )
        lines = [ln for ln in r.text.splitlines() if ln.startswith("data: {")]
    deltas = [json.loads(ln[6:])["choices"][0]["delta"] for ln in lines]
    content = "".join(d.get("content") or "" for d in deltas)
    reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
    assert content == "It is 42."
    assert "calculator" in reasoning and "42" in reasoning
