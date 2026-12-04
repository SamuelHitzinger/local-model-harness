"""Grammar, retrieval, research, memory, planning, compaction, verification, traces."""

import contextlib
import itertools
import json
from pathlib import Path
from typing import Literal

import httpx

from lmh.agent.context import ContextManager, SummaryCache
from lmh.agent.loop import Agent, AgentConfig
from lmh.agent.verify import VERDICT_SCHEMA
from lmh.app import build_profile
from lmh.evals.checks import language, normalize_numbers, num, only_number
from lmh.evals.runner import Run
from lmh.memory import MemoryStore
from lmh.models.client import ModelClient
from lmh.models.grammar import GrammarBuilder, json_grammar, tool_call_grammar
from lmh.protocol.events import ToolFinished, TurnComplete
from lmh.protocol.messages import Message, ToolSpec
from lmh.providers.base import ProviderError
from lmh.retrieval import BM25, Ranker, chunk_text
from lmh.tools.base import ToolContext
from lmh.tools.builtin import BUILTIN_TOOLS, research
from lmh.tools.registry import ToolRegistry
from lmh.traces import TraceWriter

SPEC = ToolSpec(
    name="lookup",
    description="Look up",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "n": {"type": "integer"},
            "mode": {"enum": ["fast", "deep"]},
        },
        "required": ["query"],
    },
)


def ctx(tmp_path: Path, **services) -> ToolContext:
    return ToolContext(
        workspace=tmp_path, data_dir=tmp_path, http=httpx.AsyncClient(), services=services
    )


# -- grammar -------------------------------------------------------------------


def test_grammar_apertus_and_hermes():
    g = tool_call_grammar([SPEC], "apertus", [("<|inner_prefix|>", "<|inner_suffix|>")])
    assert g.startswith("root ::= reasoning? content tools?")
    assert '"<|tools_prefix|>["' in g and '"<|tools_suffix|>"' in g
    assert '"\\"lookup\\""' in g and '"\\"fast\\"" | "\\"deep\\""' in g
    h = tool_call_grammar([SPEC], "hermes")
    assert '"<tool_call>"' in h and '"\\"arguments\\""' in h and "reasoning" not in h


def test_text_without_marker_automaton():
    g = GrammarBuilder()
    g.text_without("t", ["<ab>"])
    rules = g.rules
    # From the start state any char but '<' loops; '<' enters the prefix state.
    assert rules["t"].endswith("[^<] t")
    # The last prefix state has no transition on '>' (that would complete the marker).
    last = next(k for k in rules if k.startswith("t-3"))
    assert '">"' not in rules[last] and "[^<>]" in rules[last]


def test_client_adds_grammar_for_template_and_prompted(scripted):
    p = build_profile("a", {"provider": "x", "model": "apertus-8b"})
    client = ModelClient(p, scripted([]))
    payload = client.build_payload([Message.user("hi")], tools=[SPEC])
    assert "grammar" in payload and "tools" not in payload
    native = ModelClient(build_profile("q", {"provider": "x", "model": "qwen3-8b"}), scripted([]))
    assert "grammar" not in native.build_payload([Message.user("hi")], tools=[SPEC])
    prompted = ModelClient(
        build_profile("g", {"provider": "x", "model": "gemma-3", "grammar": True}), scripted([])
    )
    assert "<tool_call>" in prompted.build_payload([Message.user("hi")], tools=[SPEC])["grammar"]


async def test_grammar_rejection_disables_it(scripted):
    class Rejecting(type(scripted([]))):
        async def stream_chat(self, payload):
            if "grammar" in payload:
                self.payloads.append(payload)
                raise ProviderError("bad", status=400, body="failed to parse grammar")
            async for d in super().stream_chat(payload):
                yield d

    prov = Rejecting(["hello"])
    client = ModelClient(build_profile("a", {"provider": "x", "model": "apertus-8b"}), prov)
    msg = await client.complete([Message.user("hi")], tools=[SPEC])
    assert msg.content == "hello" and client.grammar_enabled is False


# -- retrieval -----------------------------------------------------------------


def test_bm25_and_chunking():
    docs = ["The Matterhorn is 4478 m high.", "Bananas are yellow.", "Zurich is a city."]
    scores = BM25(docs).scores("How high is the Matterhorn?")
    assert scores.index(max(scores)) == 0
    text = "# Title\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(6))
    chunks = chunk_text(text, target=500)
    assert len(chunks) > 1 and all(c.heading == "Title" for c in chunks)


async def test_ranker_falls_back_to_bm25():
    class Broken:
        async def scores(self, query, docs):
            raise RuntimeError("down")

    r = Ranker(Broken())
    ranked = await r.rank("matterhorn", ["bananas", "matterhorn height"])
    assert ranked[0][0] == 1 and not r.neural and "down" in r.last_error


async def test_research_tool(tmp_path, monkeypatch):
    async def fake_search(ctx, query, n):
        return [
            {"title": "Mountains", "url": "https://a.example/m", "snippet": "about peaks"},
            {"title": "Fruit", "url": "https://b.example/f", "snippet": "bananas"},
        ]

    async def fake_fetch(ctx, url, timeout=30.0):
        if "a.example" in url:
            return url, "# Matterhorn\n\nThe Matterhorn is 4,478 metres high.\n\nIt is in Zermatt."
        return url, "Bananas are yellow and grow in bunches."

    monkeypatch.setattr(research, "search", fake_search)
    monkeypatch.setattr(research, "fetch_text", fake_fetch)
    out = await BUILTIN_TOOLS["research"].run(
        {"question": "How high is the Matterhorn?"}, ctx(tmp_path)
    )
    text = out.content
    assert "[1] Mountains - https://a.example/m" in text
    passages = text.split("Passages")[1]
    assert passages.index("4,478") < passages.index("Bananas") if "Bananas" in passages else True


# -- memory --------------------------------------------------------------------


async def test_memory_relevant_and_notes(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "router.md").write_text("# Router\n\nThe wifi password is hunter2 for the guest net.")
    store = MemoryStore(tmp_path, [notes])
    store.add("The user lives in Winterthur.")
    hits = await store.relevant("what is the guest wifi password")
    texts = [h.render() for h in hits]
    assert any("Winterthur" in t for t in texts)  # few facts -> always attached
    assert any("hunter2" in t and "router.md" in t for t in texts)
    out = await BUILTIN_TOOLS["recall"].run(
        {"query": "where does the user live"}, ctx(tmp_path, memory=store)
    )
    assert "Winterthur" in out.content


async def test_agent_attaches_memories(scripted, tmp_path):
    store = MemoryStore(tmp_path)
    store.add("The user's name is Ada.")
    p = scripted(["Hi Ada!"])
    agent = make_agent(p, tmp_path, memory=store)
    events = [ev async for ev in agent.run([Message.user("hello")])]
    assert any(e.type == "memory" for e in events)
    sent_user = p.payloads[0]["messages"][-1]["content"]
    assert sent_user.startswith("hello") and "Ada" in sent_user
    final = next(e for e in events if isinstance(e, TurnComplete))
    assert final.new_messages[-1].content == "Hi Ada!"


# -- planning ------------------------------------------------------------------


def make_agent(
    provider, tmp_path, *, memory=None, model="qwen3-8b", no_tools=False, **cfg
) -> Agent:
    from lmh.tools.base import tool

    @tool
    def add(a: int, b: int) -> str:
        """Add two integers."""
        return str(a + b)

    profile = build_profile("m", {"provider": "fake", "model": model})
    return Agent(
        ModelClient(profile, provider),
        ToolRegistry([] if no_tools else [add]),
        ctx(tmp_path),
        AgentConfig(max_steps=6, **cfg),
        memory=memory,
    )


async def test_plan_tool_and_reminder(scripted, tmp_path):
    plan_call = json.dumps(
        {
            "name": "update_plan",
            "arguments": {"steps": [{"step": "add", "status": "in_progress"}, {"step": "answer"}]},
        }
    )
    p = scripted(
        [
            f"<tool_call>{plan_call}</tool_call>",
            '<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>',
            "3",
        ]
    )
    events = [ev async for ev in make_agent(p, tmp_path).run([Message.user("1+2?")])]
    plan = next(e for e in events if e.type == "plan")
    assert plan.steps[0]["status"] == "in_progress"
    # After the add result, the plan is reminded in the wire copy of the tool message.
    last_tool = p.payloads[2]["messages"][-1]
    assert last_tool["role"] == "tool" and "Your plan so far" in last_tool["content"]
    assert "update_plan" in [t["function"]["name"] for t in p.payloads[0]["tools"]]


async def test_no_plan_tool_without_other_tools(scripted, tmp_path):
    p = scripted(["ok"])
    agent = make_agent(p, tmp_path)
    agent.tools = ToolRegistry()
    _ = [ev async for ev in agent.run([Message.user("hi")])]
    assert "tools" not in p.payloads[0]


# -- compaction ----------------------------------------------------------------


async def test_compaction_summarises_and_caches():
    calls = []

    async def summarize(prev, msgs):
        calls.append((prev, len(msgs)))
        return "SUMMARY"

    cm = ContextManager(4000, reserve_tokens=1000, summarize=summarize, cache=SummaryCache())
    history = []
    for i in range(12):
        history += [Message.user(f"q{i} " + "x" * 1500), Message.assistant(f"a{i} " + "y" * 1500)]
    history.append(Message.user("latest question"))
    out, info = await cm.compact(history)
    assert info is not None and info.summary == "SUMMARY" and not info.cached
    # The summary leads the first kept user message (the system prompt stays unchanged).
    assert out[0].role == "user" and out[0].content.startswith("[harness] Summary")
    assert "SUMMARY" in out[0].content and out[0].content.endswith("x" * 1500)
    assert out[-1].content == "latest question" and len(calls) == 1
    # Same history again (stateless client): cached, no new summary call.
    out2, info2 = await cm.compact(history)
    assert info2.cached and len(calls) == 1 and out2 == out


# -- verification --------------------------------------------------------------


async def test_verify_revises_draft(scripted, tmp_path):
    p = scripted(
        [
            '<tool_call>{"name": "add", "arguments": {"a": 2, "b": 2}}</tool_call>',
            "2 + 2 = 5.",
            '{"ok": false, "problems": ["the tool said 4, not 5"]}',
            "2 + 2 = 4.",
            '{"ok": true, "problems": []}',
        ]
    )
    agent = make_agent(p, tmp_path, verify="auto", verify_rounds=2, plan=False)
    events = [ev async for ev in agent.run([Message.user("2+2?")])]
    verdicts = [e for e in events if e.type == "verify"]
    assert [v.ok for v in verdicts] == [False, True]
    final = next(e for e in events if isinstance(e, TurnComplete))
    assert final.message.content == "2 + 2 = 4."
    contents = [m.content for m in final.new_messages]
    assert "2 + 2 = 5." not in contents and not any("harness review" in c for c in contents)
    # The revision request reached the model.
    assert "the tool said 4" in p.payloads[3]["messages"][-1]["content"]


def test_json_grammar_for_verdict():
    g = json_grammar(VERDICT_SCHEMA)
    assert g.startswith("root ::= ws value-root ws")
    assert '"\\"ok\\"" ws ":" ws boolean' in g


async def test_verify_json_mode_falls_back(scripted, tmp_path):
    class Picky(type(scripted([]))):
        async def stream_chat(self, payload):
            if "response_format" in payload:  # llama-server + --special: parser error
                self.payloads.append(payload)
                raise ProviderError("peg-native format", status=500)
            async for d in super().stream_chat(payload):
                yield d

    p = Picky(["4.", '{"ok": true, "problems": []}<|assistant_end|>'])
    agent = make_agent(p, tmp_path, verify="always", plan=False)
    assert agent.client.json_mode == "schema"  # native-tool model starts with json_schema
    events = [ev async for ev in agent.run([Message.user("2+2?")])]
    assert [e.ok for e in events if e.type == "verify"] == [True]
    assert agent.client.json_mode == "grammar" and "grammar" in p.payloads[-1]
    # Template-strategy (Apertus) models start with the grammar.
    apertus = ModelClient(build_profile("a", {"provider": "x", "model": "apertus-8b"}), p)
    assert apertus.json_mode == "grammar"


async def test_verify_failure_keeps_the_answer(scripted, tmp_path):
    class Broken(type(scripted([]))):
        async def stream_chat(self, payload):
            if "chat_template_kwargs" in payload and payload["temperature"] == 0.1:
                raise ProviderError("server exploded", status=500)
            async for d in super().stream_chat(payload):
                yield d

    agent = make_agent(Broken(["4."]), tmp_path, verify="always", plan=False)
    events = [ev async for ev in agent.run([Message.user("2+2?")])]
    assert not [e for e in events if e.type == "error"]
    assert next(e for e in events if isinstance(e, TurnComplete)).message.content == "4."


# -- traces & eval checks ------------------------------------------------------


async def test_trace_written(scripted, tmp_path):
    agent = make_agent(scripted(["fine"]), tmp_path)
    agent.tracer = TraceWriter(tmp_path / "traces")
    _ = [ev async for ev in agent.run([Message.user("hi")])]
    files = list((tmp_path / "traces").glob("*.jsonl"))
    record = json.loads(files[0].read_text().splitlines()[0])
    assert record["answer"] == "fine" and record["model"] == "m" and record["input"]


def test_eval_number_checks(tmp_path):
    assert (
        normalize_numbers("441,052,127 and 4'478 and 4.478.000") == "441052127 and 4478 and 4478000"
    )
    assert normalize_numbers("8,848.86 m and 1.234") == "8848.86 m and 1.234"  # decimals kept

    def run(text: str) -> Run:
        return Run(text, [], 0, 1, None, 1.0, 1, tmp_path, tmp_path)

    assert num(83810205)[1](run("Der Wert ist 83'810'205 und das ist gut."))
    assert language("de")[1](run("Der Wert ist 83'810'205 und das ist gut."))
    assert language("de")[1](run("Marie hat 2 Schachteln Pizza bestellt.")) and language("fr")[1](
        run("20")
    )
    assert not language("de")[1](run("John earned a total of $109,000 in that year."))
    assert num(57500)[1](run("Son salaire est de 57\u202f500\u202f$.")) and num(1500)[1](
        run("1\u00a0500 €")
    )
    assert num(3967)[1](run("Eiger: 3.967 m")) and num(1.234)[1](run("x = 1.234"))
    assert not num(441052127)[1](run("44,105,2127"))  # mis-grouped digits are wrong
    assert num(0.125)[1](run("Das sind 0,125 Liter.")) and not num(125)[1](run("0,125"))
    assert num(3967)[1](run("3,967 m")) and num(1234.56)[1](run("1.234,56 €"))
    assert only_number(3967)[1](run("3.967 m"))


def test_regrade_applies_current_checks():
    from lmh.evals import CASES, CaseResult, SuiteResult, regrade

    suite = SuiteResult("m", "x", "2026-01-01T00:00:00", {})
    suite.results = [
        CaseResult("calculator", "tools", False, ["answer has 441052127"], "441’052’127",
                   ["calculator"], 0, 2, 1.0, 10),
        CaseResult("remember_fact", "memory", False, ["memory has 'teal'"], "Saved.",
                   ["remember"], 0, 2, 1.0, 10),
    ]  # fmt: skip
    assert regrade(suite, CASES) == 1
    assert suite.results[0].passed and not suite.results[1].passed


# -- prompt-cache friendly loop ------------------------------------------------


def _call(name: str, **args) -> str:
    return f"<tool_call>{json.dumps({'name': name, 'arguments': args})}</tool_call>"


async def test_history_prefix_is_stable_across_steps(scripted, tmp_path):
    """Each request extends the previous one: nothing already sent is changed."""
    store = MemoryStore(tmp_path)
    store.add("The user's name is Ada.")
    plan = {"steps": [{"step": "add", "status": "in_progress"}, {"step": "answer"}]}
    p = scripted([_call("update_plan", **plan), _call("add", a=1, b=2), "3"])
    agent = make_agent(p, tmp_path, memory=store)
    events = [ev async for ev in agent.run([Message.user("1+2?")])]
    wire = [pl["messages"] for pl in p.payloads]
    for before, after in itertools.pairwise(wire):
        assert after[: len(before)] == before
    # Plan reminder persisted in the add result; memory kept on the returned user message.
    final = next(e for e in events if isinstance(e, TurnComplete))
    assert "Your plan so far" in final.new_messages[3].content
    assert final.user_message is not None and "Ada" in final.user_message.content


async def test_repeated_pure_call_is_not_rerun(scripted, tmp_path):
    from lmh.tools.base import tool

    runs = []

    @tool(pure=True)
    def lookup(q: str) -> str:
        """Look something up."""
        runs.append(q)
        return f"result for {q}"

    p = scripted([_call("lookup", q="x"), _call("lookup", q="x"), _call("lookup", q="y"), "done"])
    agent = make_agent(p, tmp_path, plan=False)
    agent.tools.register(lookup)
    events = [ev async for ev in agent.run([Message.user("look up x")])]
    assert runs == ["x", "y"]
    outputs = [e.output for e in events if e.type == "tool_end"]
    assert "already made this exact call" in outputs[1]
    # Third lookup in a row: the model is told it is going in circles.
    final = next(e for e in events if isinstance(e, TurnComplete))
    assert "called lookup 3 times in a row" in final.new_messages[-2].content


async def test_last_step_forces_a_text_answer(scripted, tmp_path):
    # Native tools: tool_choice none. Template/grammar models: a text-only grammar.
    p = scripted([_call("add", a=1, b=1), "2"])
    agent = make_agent(p, tmp_path, plan=False)
    agent.config.max_steps = 2
    _ = [ev async for ev in agent.run([Message.user("1+1?")])]
    assert "tool_choice" not in p.payloads[0] and p.payloads[1]["tool_choice"] == "none"
    assert p.payloads[1]["messages"][-1]["content"].startswith("[harness] Tool-call limit")
    assert p.payloads[1]["tools"] == p.payloads[0]["tools"]  # same prompt prefix

    client = ModelClient(build_profile("a", {"provider": "x", "model": "apertus-8b"}), p)
    text_only = client.build_payload([Message.user("hi")], tools=[SPEC], allow_calls=False)
    assert "tools_prefix|>[" not in text_only["grammar"]
    assert "tools" in text_only["chat_template_kwargs"]


def test_harness_notes_keep_the_turns_reasoning():
    from lmh.models.formatting import HARNESS, to_native

    profile = build_profile("q", {"provider": "x", "model": "qwen3-8b"})
    msgs = [
        Message.user("q"),
        Message.assistant("", reasoning="thinking...", tool_calls=[]),
        Message(role="user", content="[harness] fix it", name=HARNESS),
    ]
    wire = to_native(msgs, profile)
    assert "thinking..." in json.dumps(wire)


def test_usage_parses_llama_server_timings():
    from lmh.providers.openai_compat import _parse_sse_line

    line = "data: " + json.dumps(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 64,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 60},
            },
            "timings": {"cache_n": 60, "prompt_n": 4, "prompt_ms": 120.5, "predicted_ms": 800.0},
        }
    )
    u = _parse_sse_line(line).usage
    assert (u.prompt_tokens, u.cached_tokens, u.requests) == (64, 60, 1)
    assert u.prompt_ms == 120.5 and u.gen_ms == 800.0 and (u + u).cached_tokens == 120


def test_python_echoes_last_expression():
    import contextlib
    import io

    from lmh.tools.builtin.code import echo_last_expression

    def run(code: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(echo_last_expression(code), {})
        return buf.getvalue()

    assert run("len(str(441052127))") == "9\n"
    assert run('s = "äöü"; s.upper()') == "'ÄÖÜ'\n"  # byte offsets vs characters
    assert run("print(1)") == "1\n" and run("x = 2") == "" and run("None") == ""
    assert echo_last_expression("def broken(:") == "def broken(:"


async def test_failed_revision_returns_the_reviewed_draft(scripted, tmp_path):
    class FailsSecondAnswer(type(scripted([]))):
        async def stream_chat(self, payload):
            if len(self.payloads) == 2:  # the revision request
                self.payloads.append(payload)
                raise ProviderError("server exploded", status=500)
            async for d in super().stream_chat(payload):
                yield d

    p = FailsSecondAnswer(["2 + 2 = 4.", '{"problems": ["too terse"], "ok": false}'])
    agent = make_agent(p, tmp_path, verify="always", verify_rounds=2, plan=False)
    agent.client.max_retries = 0
    events = [ev async for ev in agent.run([Message.user("2+2?")])]
    final = next(e for e in events if isinstance(e, TurnComplete))
    assert final.message.content == "2 + 2 = 4." and not [e for e in events if e.type == "error"]


async def test_last_step_calls_without_text_get_a_plain_answer(scripted, tmp_path):
    # The model ignores tool_choice none on the last step: the calls are dropped and
    # it is asked once more with no tools at all.
    p = scripted([_call("add", a=1, b=1), _call("add", a=2, b=2), "It is 2."])
    agent = make_agent(p, tmp_path, plan=False)
    agent.config.max_steps = 2
    events = [ev async for ev in agent.run([Message.user("1+1?")])]
    final = next(e for e in events if isinstance(e, TurnComplete))
    assert final.message.content == "It is 2." and not final.message.tool_calls
    assert "tools" not in p.payloads[2]
    assert [e.call.name for e in events if e.type == "tool_start"] == ["add"]


async def test_repeat_detection_uses_canonical_arguments(scripted, tmp_path):
    from lmh.tools.base import tool

    runs = []

    @tool(pure=True)
    def area(w: int, h: int) -> str:
        """Area of a rectangle."""
        runs.append((w, h))
        return str(w * h)

    calls = [
        '<tool_call>{"name": "area", "arguments": {"w": 2, "h": 3}}</tool_call>',
        '<tool_call>{"name": "area", "arguments": {"h": 3, "w": "2"}}</tool_call>',
        "6",
    ]
    agent = make_agent(scripted(calls), tmp_path, plan=False)
    agent.tools.register(area)
    _ = [ev async for ev in agent.run([Message.user("area 2x3")])]
    assert runs == [(2, 3)]


async def test_caller_grammar_rejection_is_not_silently_dropped(scripted):
    import pytest

    class Rejecting(type(scripted([]))):
        async def stream_chat(self, payload):
            self.payloads.append(payload)
            raise ProviderError("bad", status=400, body="failed to parse grammar")
            yield  # pragma: no cover

    client = ModelClient(
        build_profile("a", {"provider": "x", "model": "apertus-8b"}), Rejecting([])
    )
    client.max_retries = 0
    with pytest.raises(ProviderError):
        await client.complete([Message.user("hi")], extra={"grammar": 'root ::= "x"'})
    assert client.grammar_enabled  # the tool-call grammar is still on


def test_grammar_refs_are_scoped_per_schema():
    def spec(name: str, kind: str) -> ToolSpec:
        return ToolSpec(
            name=name,
            description="",
            parameters={
                "type": "object",
                "properties": {"x": {"$ref": "#/$defs/Input"}},
                "required": ["x"],
                "$defs": {"Input": {"type": kind}},
            },
        )

    g = tool_call_grammar([spec("a", "integer"), spec("b", "string")], "hermes")
    rules = dict(line.split(" ::= ", 1) for line in g.splitlines() if " ::= " in line)
    targets = {rules[k] for k in rules if k.startswith("ref-Input")}
    assert len(targets) == 2  # each tool's Input keeps its own type


def test_prompted_merges_consecutive_user_messages():
    from lmh.models.formatting import HARNESS, to_prompted

    profile = build_profile("g", {"provider": "x", "model": "gemma-3"})
    msgs = [
        Message.user("q"),
        Message.assistant("a"),
        Message.user("next"),
        Message(role="user", content="[harness] note", name=HARNESS),
    ]
    wire = to_prompted(msgs, profile)
    roles = [m["role"] for m in wire if m["role"] != "system"]
    assert roles == ["user", "assistant", "user"] and "note" in wire[-1]["content"]


async def test_request_dump(tmp_path, monkeypatch):
    from lmh.providers.openai_compat import OpenAICompatProvider

    sse = (
        'data: {"choices":[{"delta":{"content":"Hi<|assistant_end|>"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=sse))
    prov = OpenAICompatProvider("pc", "http://x/v1")
    prov._client = httpx.AsyncClient(base_url="http://x/v1", transport=transport)
    monkeypatch.setenv("LMH_DUMP_REQUESTS", str(tmp_path / "dump.jsonl"))
    _ = [d async for d in prov.stream_chat({"model": "m", "grammar": "root ::= x"})]
    rec = json.loads((tmp_path / "dump.jsonl").read_text())
    assert rec["request"]["grammar"] == "root ::= x" and rec["request"]["stream"] is True
    assert rec["response"]["content"] == "Hi<|assistant_end|>"
    assert rec["response"]["finish_reason"] == "stop"


def test_repetition_guard_flags_loops_not_normal_text():
    from lmh.parsing.repetition import RepetitionGuard

    def run(text: str) -> RepetitionGuard:
        g = RepetitionGuard()
        for i in range(0, len(text), 5):
            if g.feed(text[i : i + 5]):
                break
        return g

    loop = run("Answer: " + "it is a reminder that the answer is here. " * 60)
    assert loop.unit is not None and len(loop.unit) == len(
        "it is a reminder that the answer is here. "
    )
    assert loop.excess_chars > 1000
    assert run("y " * 1000).unit is not None
    # Ordinary structured output: tables, code, numbered lists, separators.
    table = "".join(f"| {i} | item {i} | {i * 3.5} |\n" for i in range(200))
    code = "".join(f"x{i} = compute({i})\nprint(x{i})\n" for i in range(150))
    assert run(table).unit is None and run(code).unit is None
    assert run("=" * 300).unit is None and run("=" * 3000).unit is not None  # long = stuck
    assert run("chorus line one\n" * 3).unit is None  # a few repeats are fine


async def test_client_cuts_a_repetition_loop_and_closes_the_stream(scripted):
    closed = []

    class Looping(type(scripted([]))):
        async def stream_chat(self, payload):
            self.payloads.append(payload)
            try:
                yield RawDelta(content="The answer is 4. ")
                for _ in range(10_000):
                    yield RawDelta(content="and then again, ")
            finally:
                closed.append(True)

    from lmh.providers.base import RawDelta

    client = ModelClient(build_profile("q", {"provider": "x", "model": "qwen3-8b"}), Looping([]))
    events = [ev async for ev in client.stream([Message.user("2+2?")])]
    done = events[-1]
    assert done.finish_reason == "repetition" and closed == [True]
    assert done.message.content.startswith("The answer is 4.")
    assert done.message.content.count("and then again") <= 3
    assert client.provider.payloads[0]["max_tokens"] == 8192


async def test_trace_keeps_partial_output_on_timeout(scripted, tmp_path):
    import asyncio

    from lmh.providers.base import RawDelta

    class Hangs(type(scripted([]))):
        async def stream_chat(self, payload):
            yield RawDelta(content="Working on the first part")
            await asyncio.sleep(10)

    agent = make_agent(Hangs([]), tmp_path, plan=False)
    agent.tracer = TraceWriter(tmp_path / "traces")

    async def consume():
        async for _ in agent.run([Message.user("long task")]):
            pass

    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(consume(), 0.2)
    record = json.loads(next((tmp_path / "traces").glob("*.jsonl")).read_text().splitlines()[0])
    assert record["partial"]["text"] == "Working on the first part"
    assert record["partial"]["step"] == 1 and "incomplete" in record["error"]


def test_schema_hints_add_what_templates_drop():
    from lmh.models.schema_hints import hinted_parameters

    schema = {
        "type": "object",
        "properties": {
            "years": {"type": "integer", "description": "Number of years", "minimum": 1},
            "services": {
                "type": "array",
                "items": {"type": "string", "enum": ["Guitar Lessons", "Violin Lessons"]},
                "description": "Lessons offered.",
            },
            "opts": {
                "type": "object",
                "properties": {"a": {"type": "boolean", "description": "flag a"}},
                "required": ["a"],
            },
            "rate": {"type": "number", "format": "float", "description": "Rate"},
        },
    }
    h = hinted_parameters(schema)["properties"]
    assert h["years"]["description"] == "Number of years. Integer. Range: >= 1."
    assert 'Allowed values: "Guitar Lessons", "Violin Lessons".' in h["services"]["description"]
    assert h["opts"]["description"] == "Fields: a (boolean; flag a)."
    assert h["rate"]["description"] == "Rate"  # float format adds nothing new
    assert schema["properties"]["years"]["description"] == "Number of years"  # copy only

    profile = build_profile("a", {"provider": "x", "model": "apertus-8b", "schema_hints": True})
    payload = ModelClient(profile, None).build_payload([Message.user("hi")], tools=[SPEC])
    rendered = payload["chat_template_kwargs"]["tools"][0]["function"]["parameters"]
    assert rendered["properties"]["n"]["description"].endswith("Integer.")
    assert '"\\"fast\\"" | "\\"deep\\""' in payload["grammar"]  # grammar unchanged


# -- object grammar ----------------------------------------------------------------


def test_object_grammar_keys_once_in_declared_order():
    from gbnf import accepts

    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "integer"},
            "c": {"enum": ["x", "y"]},
            "d": {"type": "boolean"},
        },
        "required": ["b"],
    }
    g = json_grammar(schema)
    for ok in ['{"b": 1}', '{"a": "s", "b": 1}', '{"a":"s","b":1,"c":"x","d":true}',
               '{"b": -2, "d": false}']:  # fmt: skip
        assert accepts(g, ok), ok
    for bad in ['{}', '{"a": "s"}', '{"b": 1, "b": 2}', '{"b": 1, "c": "x", "c": "y"}',
                '{"b": 1, "e": 1}', '{"b": "1"}', '{"b": 1, "c": "z"}']:  # fmt: skip
        assert not accepts(g, bad), bad
    only_optional = json_grammar({"type": "object", "properties": {"a": {"type": "string"},
                                                                   "c": {"type": "integer"}}})  # fmt: skip
    for ok in ["{}", '{"a": "s"}', '{"c": 3}', '{"a": "s", "c": 3}']:
        assert accepts(only_optional, ok), ok
    assert not accepts(only_optional, '{"a": "s", "a": "t"}')
    assert not accepts(only_optional, '{"a": "s",}')


def test_tool_call_grammar_accepts_a_call():
    from gbnf import accepts

    g = tool_call_grammar([SPEC], "hermes")
    args = {k: _example(v) for k, v in SPEC.parameters["properties"].items()
            if k in SPEC.parameters.get("required", [])}  # fmt: skip
    call = "<tool_call>" + json.dumps({"name": SPEC.name, "arguments": args}) + "</tool_call>"
    assert accepts(g, call)


def _example(prop: dict) -> object:
    if "enum" in prop:
        return prop["enum"][0]
    return {"integer": 1, "number": 1.5, "boolean": True, "array": []}.get(prop.get("type"), "x")


async def test_argument_errors_name_only_the_bad_parameter(tmp_path):
    import httpx

    from lmh.protocol.messages import ToolCall
    from lmh.tools.base import ToolContext, tool
    from lmh.tools.registry import ToolRegistry

    @tool
    def book(city: str, nights: int, room: Literal["single", "double"] = "single",
             note: str = "") -> str:  # fmt: skip
        """Book a hotel."""
        return "ok"

    reg = ToolRegistry([book])
    async with httpx.AsyncClient() as http:
        ctx = ToolContext(workspace=tmp_path, data_dir=tmp_path, http=http)
        res = await reg.execute(
            ToolCall(id="1", name="book", arguments={"city": "Bern", "nights": "two"}), ctx
        )
    assert res.is_error
    assert "nights" in res.output and "'two'" in res.output and "integer" in res.output
    # Only the offending parameter is described, not the whole JSON schema.
    assert "city" not in res.output.split("Expected:")[1] and "properties" not in res.output


def test_schema_summaries_exclusive_bounds_and_type_lists():
    from lmh.models.schema_hints import describe_fields, hinted_parameters

    schema = {
        "type": "object",
        "properties": {
            "rate": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "n": {"type": "integer", "minimum": 1, "maximum": 10},
            "tag": {"type": ["string", "null"]},
        },
        "required": ["rate"],
    }
    desc = hinted_parameters(schema)["properties"]["rate"]["description"]
    assert "> 0 and <= 1" in desc and ">= 0" not in desc
    assert "1 to 10" in hinted_parameters(schema)["properties"]["n"]["description"]
    assert "tag (string or null, optional)" in describe_fields(schema)


def test_repetition_guard_long_unit_at_three_repeats():
    from lmh.parsing.repetition import RepetitionGuard

    para = "".join(chr(97 + (i * 7) % 26) for i in range(399)) + " "  # 400 chars
    g = RepetitionGuard()
    fired_at = next(
        (n for n in range(1, 6) if any(g.feed(para[i : i + 50]) for i in range(0, 400, 50))),
        None,
    )
    assert fired_at == 3 and len(g.unit) == 400


async def test_agent_vote_keeps_the_majority_answer(scripted, tmp_path):
    p = scripted(["So it is 41.", "The answer is 42.", "42"])
    agent = make_agent(p, tmp_path, vote=3, plan=False)
    events = [ev async for ev in agent.run([Message.user("6*7?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content in ("The answer is 42.", "42")
    assert len(p.payloads) == 3 and done.usage.requests == 3
    # Samples 2 and 3 can't call tools (text-only) but keep the same prompt.
    assert all(pl["messages"] == p.payloads[0]["messages"] for pl in p.payloads)


async def test_agent_vote_skipped_after_tool_use(scripted, tmp_path):
    call = '<tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>'
    p = scripted([call, "5"])
    agent = make_agent(p, tmp_path, vote=3, plan=False)
    events = [ev async for ev in agent.run([Message.user("2+3?")])]
    assert next(e for e in events if isinstance(e, TurnComplete)).message.content == "5"
    assert len(p.payloads) == 2  # no extra samples: tools have side effects


async def test_route_no_answers_without_tools(scripted, tmp_path):
    p = scripted(["no", "It is 5."])
    agent = make_agent(p, tmp_path, route=True, plan=False)
    events = [ev async for ev in agent.run([Message.user("2+3?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content == "It is 5." and done.usage.requests == 2
    assert "add" in p.payloads[0]["messages"][-1]["content"]  # the tools are listed
    assert "tools" not in p.payloads[1] and "add" not in json.dumps(p.payloads[1]["messages"])


async def test_route_yes_or_unclear_keeps_tools(scripted, tmp_path):
    for verdict in ("Yes.", "maybe"):
        p = scripted([verdict, "It is 5."])
        agent = make_agent(p, tmp_path, route=True, plan=False)
        [ev async for ev in agent.run([Message.user("2+3?")])]
        assert "add" in json.dumps(p.payloads[1])


def test_route_parse_answer():
    from lmh.agent.route import parse_answer

    assert parse_answer("No") is False and parse_answer("yes.") is True
    assert parse_answer("Nein") is False and parse_answer("") is None
    assert parse_answer("nothing") is None  # whole words only


async def test_deliberate_only_without_tools(scripted, tmp_path):
    p = scripted(["no", "It is 5.", "English", "English"])
    agent = make_agent(p, tmp_path, route=True, deliberate=True, plan=False)
    [ev async for ev in agent.run([Message.user("2+3?")])]
    assert p.payloads[0]["chat_template_kwargs"]["enable_thinking"] is False  # the router
    assert p.payloads[1]["chat_template_kwargs"]["enable_thinking"] is True
    p = scripted(["yes", "It is 5."])
    agent = make_agent(p, tmp_path, route=True, deliberate=True, plan=False)
    [ev async for ev in agent.run([Message.user("2+3?")])]
    assert "enable_thinking" not in p.payloads[1].get("chat_template_kwargs", {})


async def test_deliberated_answer_translated_to_the_users_language(scripted, tmp_path):
    # router, answer, expected language, written language, translation
    answer = "Two plus three makes five, so the answer is 5."
    p = scripted(["no", answer, "German", "English", "Zwei plus drei ergibt fünf, also 5."])
    agent = make_agent(p, tmp_path, route=True, deliberate=True, plan=False)
    events = [ev async for ev in agent.run([Message.user("Was ist 2+3?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content.startswith("Zwei") and done.usage.requests == 5
    assert "into German" in p.payloads[4]["messages"][-1]["content"]


def test_language_reply_must_name_a_language():
    from lmh.agent.language import _language

    assert _language("German.") == "german" and _language("<request> Name a") is None


async def test_empty_deliberation_answers_again_without_it(scripted, tmp_path):
    p = scripted(["no", "", "It is 5."])
    agent = make_agent(p, tmp_path, route=True, deliberate=True, plan=False)
    events = [ev async for ev in agent.run([Message.user("2+3?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content == "It is 5."
    assert p.payloads[2]["chat_template_kwargs"]["enable_thinking"] is False


def test_route_needs_a_one_word_verdict():
    from lmh.agent.route import parse_answer

    assert parse_answer("No idea.") is None and parse_answer(" no.") is False


async def test_route_error_keeps_tools(scripted, tmp_path):
    from lmh.agent.route import needs_tools

    class Broken:
        async def stream(self, *a, **k):
            raise AttributeError("bad SSE chunk")
            yield  # pragma: no cover

    use, _ = await needs_tools(Broken(), "hi", [], None)
    assert use is True


def test_apertus_shorthand_with_string_arguments():
    from lmh.parsing.toolcalls import normalize_call

    call = normalize_call({"calculator": '{"expression": "6*7"}'}, known=["calculator"])
    assert call is not None and call.arguments == {"expression": "6*7"}


async def test_reason_with_tools_prefills_the_reasoning_block(scripted, tmp_path):
    p = scripted(
        [
            'I need the sum.</think><tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>',
            "The tool says 5.</think>5",
        ]
    )
    agent = make_agent(p, tmp_path, reason_with_tools=True, plan=False)
    events = [ev async for ev in agent.run([Message.user("2+3?")])]
    first = p.payloads[0]
    assert first["messages"][-1] == {"role": "assistant", "content": "<think>"}
    assert first["continue_final_message"] is True and first["add_generation_prompt"] is False
    assert first["chat_template_kwargs"]["enable_thinking"] is True
    assert any(isinstance(e, ToolFinished) for e in events)
    assert next(e for e in events if isinstance(e, TurnComplete)).message.content == "5"


async def test_reason_over_results_rewrites_the_final_answer(scripted, tmp_path):
    call = '<tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>'
    p = scripted(
        [call, "5", "The sum of 2 and 3 is 5, as the tool returned.", "English", "English"]
    )
    agent = make_agent(p, tmp_path, reason_over_results=True, plan=False)
    events = [ev async for ev in agent.run([Message.user("What is 2+3?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content.startswith("The sum")
    assert "tools" not in p.payloads[2] and p.payloads[2]["chat_template_kwargs"]["enable_thinking"]


async def test_ground_rewrites_an_answer_the_text_does_not_hold(scripted, tmp_path):
    p = scripted(["Paris", "yes", "no", "unanswerable"])
    agent = make_agent(p, tmp_path, ground=True, plan=False, no_tools=True)
    events = [ev async for ev in agent.run([Message.user("Text: Lyon is big.\n\nQ: capital?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content == "unanswerable"
    assert "may not contain the answer" in p.payloads[3]["messages"][-1]["content"]


async def test_ground_keeps_an_answer_the_text_holds(scripted, tmp_path):
    p = scripted(["Lyon", "yes", "yes"])
    agent = make_agent(p, tmp_path, ground=True, plan=False, no_tools=True)
    events = [ev async for ev in agent.run([Message.user("Text: Lyon is big.\n\nQ: big city?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content == "Lyon" and len(p.payloads) == 3


async def test_reason_between_tools_prefills_only_after_a_tool_result(scripted, tmp_path):
    call = '<tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>'
    p = scripted([call, "Got 5.</think>The sum is 5."])
    agent = make_agent(p, tmp_path, reason_between_tools=True, plan=False)
    events = [ev async for ev in agent.run([Message.user("What is 2+3?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content == "The sum is 5."
    assert not p.payloads[0].get("continue_final_message")
    assert p.payloads[1].get("continue_final_message")


async def test_reason_between_tools_retries_a_step_whose_reasoning_never_closed(scripted, tmp_path):
    call = '<tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>'
    p = scripted([call, "still thinking about it", "The sum is 5."])
    agent = make_agent(p, tmp_path, reason_between_tools=True, plan=False)
    events = [ev async for ev in agent.run([Message.user("What is 2+3?")])]
    done = next(e for e in events if isinstance(e, TurnComplete))
    assert done.message.content == "The sum is 5."
    assert p.payloads[1].get("continue_final_message")
    assert not p.payloads[2].get("continue_final_message")
