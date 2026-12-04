import pytest

from lmh.parsing.assembler import ResponseAssembler
from lmh.parsing.jsonrepair import loads_lenient
from lmh.parsing.splitter import Channel, TagRule, TagStreamSplitter
from lmh.parsing.toolcalls import extract_tool_calls

RULES = [
    TagRule("<think>", "</think>", Channel.REASONING),
    TagRule("<tool_call>", "</tool_call>", Channel.TOOL),
]


def split_all(text: str, size: int, **kw) -> list[tuple[Channel, str]]:
    s = TagStreamSplitter(RULES, **kw)
    parts = []
    for i in range(0, len(text), size):
        parts += s.feed(text[i : i + size])
    parts += s.flush()
    merged: list[tuple[Channel, str]] = []
    for ch, t in parts:
        if merged and merged[-1][0] is ch:
            merged[-1] = (ch, merged[-1][1] + t)
        else:
            merged.append((ch, t))
    return merged


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 100])
def test_splitter_any_chunking(size):
    text = '<think>plan it</think>Hello <b>world</b><tool_call>{"a":1}</tool_call>bye'
    assert split_all(text, size) == [
        (Channel.REASONING, "plan it"),
        (Channel.TEXT, "Hello <b>world</b>"),
        (Channel.TOOL, '{"a":1}'),
        (Channel.TEXT, "bye"),
    ]


def test_splitter_partial_tag_lookalike_is_released():
    assert split_all("a <thin> b", 1) == [(Channel.TEXT, "a <thin> b")]


def test_splitter_starts_in_reasoning():
    out = split_all("deep thought</think>answer", 4, start_rule=RULES[0])
    assert out == [(Channel.REASONING, "deep thought"), (Channel.TEXT, "answer")]


def test_assembler_stray_close_moves_text_to_reasoning():
    asm = ResponseAssembler()
    for ch in ["I should ", "think</th", "ink>The answer is 4."]:
        asm.feed_content(ch)
    done = asm.finish()[-1]
    assert done.message.reasoning == "I should think"
    assert done.message.content == "The answer is 4."


def test_assembler_reasoning_and_tool_call_together():
    asm = ResponseAssembler(known_tools=["web_search"])
    text = '<think>need to search</think>Let me look.\n<tool_call>\n{"name": "web_search", "arguments": {"query": "x"}}\n</tool_call>'
    events = []
    for i in range(0, len(text), 4):
        events += asm.feed_content(text[i : i + 4])
    events += asm.finish("stop")
    visible = "".join(e.text for e in events if e.type == "text")
    assert "tool_call" not in visible
    done = events[-1]
    assert done.finish_reason == "tool_calls"
    assert done.message.reasoning == "need to search"
    assert done.message.content == "Let me look."
    assert [(c.name, c.arguments) for c in done.message.tool_calls] == [
        ("web_search", {"query": "x"})
    ]


def test_assembler_native_tool_calls_streamed():
    asm = ResponseAssembler(known_tools=["f"])
    asm.feed_reasoning("hmm")
    asm.feed_native_tool_call(
        {"index": 0, "id": "c1", "function": {"name": "f", "arguments": '{"x":'}}
    )
    asm.feed_native_tool_call({"index": 0, "function": {"arguments": " 2}"}})
    done = asm.finish("tool_calls")[-1]
    assert done.message.tool_calls[0].id == "c1"
    assert done.message.tool_calls[0].arguments == {"x": 2}
    assert done.message.reasoning == "hmm"


@pytest.mark.parametrize(
    "text,expected",
    [
        ('<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>', [("f", {"x": 1})]),
        ('<tool_call>{"name": "f", "parameters": {"x": 1}}</tool_call>', [("f", {"x": 1})]),
        ('<tool_call>{"name": "f", "arguments": "{\\"x\\": 1}"}</tool_call>', [("f", {"x": 1})]),
        (
            "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
            [("f", {"x": 1})],
        ),
        (
            '<|tools_prefix|>[{"f": {"x": 1}}, {"g": {}}]<|tools_suffix|>',
            [("f", {"x": 1}), ("g", {})],
        ),
        ('[TOOL_CALLS][{"name": "f", "arguments": {"x": 1}}]', [("f", {"x": 1})]),
        ('[TOOL_CALLS]f[ARGS]{"x": 1}', [("f", {"x": 1})]),
        ('<|python_tag|>{"name": "f", "parameters": {"x": 1}}', [("f", {"x": 1})]),
        ('<function=f>{"x": 1}</function>', [("f", {"x": 1})]),
        ('Sure:\n```json\n{"name": "f", "arguments": {"x": 1}}\n```', [("f", {"x": 1})]),
        ('{"name": "f", "arguments": {"x": 1,}}', [("f", {"x": 1})]),
    ],
)
def test_extract_formats(text, expected):
    _, calls = extract_tool_calls(text, ["f", "g"])
    assert [(c.name, c.arguments) for c in calls] == expected


def test_bare_json_for_unknown_tool_is_not_a_call():
    text = '{"name": "Alice", "arguments": {"age": 3}}'
    rest, calls = extract_tool_calls(text, ["f"])
    assert calls == [] and rest == text


def test_unparseable_args_reported():
    _, calls = extract_tool_calls('<tool_call>{"name": "f", "arguments": {x: }</tool_call>', ["f"])
    assert calls[0].name == "f" and calls[0].parse_error


def test_loads_lenient():
    assert loads_lenient("{'a': True,}") == {"a": True}
    assert loads_lenient('{"a": [1, 2') == {"a": [1, 2]}
    assert loads_lenient('text before {"a": 1} after') == {"a": 1}


def test_apertus_special_tokens_split_and_end_token_dropped():
    asm = ResponseAssembler(reasoning_tags=[("<|inner_prefix|>", "<|inner_suffix|>")])
    text = "<|inner_prefix|>17*23=391<|inner_suffix|>No<|assistant_end|>"
    events = []
    for i in range(0, len(text), 3):
        events += asm.feed_content(text[i : i + 3])
    events += asm.finish()
    assert "".join(e.text for e in events if e.type == "text") == "No"
    assert events[-1].message.reasoning == "17*23=391"
    assert events[-1].message.content == "No"


def _final(asm):
    return next(e for e in asm.finish() if getattr(e, "message", None) is not None).message


def test_preopened_reasoning_with_server_separated_reasoning():
    # Prefilled reasoning block, but the server returns reasoning in its own field:
    # the content that follows is the answer.
    asm = ResponseAssembler(reasoning_tags=[("<think>", "</think>")], starts_in_reasoning=True)
    asm.feed_reasoning("let me think")
    asm.feed_content("The answer is 5.")
    msg = _final(asm)
    assert msg.content == "The answer is 5." and msg.reasoning == "let me think"


def test_preopened_reasoning_in_content_still_splits():
    asm = ResponseAssembler(reasoning_tags=[("<think>", "</think>")], starts_in_reasoning=True)
    asm.feed_content("let me think</think>The answer is 5.")
    msg = _final(asm)
    assert msg.content == "The answer is 5." and msg.reasoning == "let me think"
