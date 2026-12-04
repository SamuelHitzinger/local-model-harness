"""Eval methodology: benchmark loaders, graders, sampling, runner and paired statistics.
All fixtures are inline; nothing touches the network."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from lmh.evals.bench import BenchError, BenchSpec, bfcl, gsm8k, ifeval, load_bench, mgsm
from lmh.evals.bench.common import (
    BenchCase,
    allocate,
    final_number,
    final_readings,
    sample,
)
from lmh.evals.runner import (
    VOTE_SEED_STEP,
    CaseResult,
    Run,
    SuiteResult,
    bootstrap_diff_ci,
    efficiency,
    mcnemar_exact,
    paired_report,
    percentile,
    run_suite,
    wilson,
)


def run_with(answer: str = "", calls: list[dict] | None = None) -> Run:
    return Run(answer, [], 0, 1, None, 1.0, 1, Path("."), Path("."), calls=calls or [])


def passes(case: BenchCase, run: Run) -> bool:
    return all(check(run) for _, check in case.checks)


# -- sampling -----------------------------------------------------------------------------


def test_sample_is_deterministic_and_order_independent():
    items = [f"item-{i}" for i in range(100)]
    a = sample(items, 10, seed=0, key=str)
    assert a == sample(list(reversed(items)), 10, seed=0, key=str)
    assert a != sample(items, 10, seed=1, key=str)
    assert len(set(a)) == 10
    assert sample(items, None, seed=0, key=str) == sample(items, 1000, seed=0, key=str)


def test_stratified_sampling_allocations():
    assert allocate({"a": 80, "b": 20}, 10) == {"a": 8, "b": 2}
    assert allocate({"a": 80, "b": 20}, 10, equal=True) == {"a": 5, "b": 5}
    # A small stratum gives its unused share to the others.
    assert allocate({"a": 100, "b": 2}, 10, equal=True) == {"a": 8, "b": 2}
    assert sum(allocate({"a": 7, "b": 5, "c": 3}, 8).values()) == 8
    items = [("x", i) for i in range(30)] + [("y", i) for i in range(30)]
    got = sample(items, 10, seed=3, key=lambda t: f"{t[0]}{t[1]}", stratum=lambda t: t[0],
                 equal=True)  # fmt: skip
    assert sum(1 for t in got if t[0] == "x") == 5


def test_bench_spec_parsing():
    s = BenchSpec.parse("bfcl.simple,irrelevance:40")
    assert (s.name, s.subsets, s.n) == ("bfcl", ["simple", "irrelevance"], 40)
    assert str(s) == "bfcl.simple,irrelevance:40"
    assert BenchSpec.parse("ifeval").n is None
    with pytest.raises(BenchError):
        BenchSpec.parse("nope:3")
    with pytest.raises(BenchError):
        BenchSpec.parse("gsm8k:x")


# -- GSM8K / MGSM -----------------------------------------------------------------------------


def test_final_number_extraction():
    assert final_number("9 eggs * $2 = $18. The answer is 18.") == 18
    assert final_number("So she pays $1,250.00 in total.") == 1250
    assert final_number("The result is \\boxed{42}. (Took 3 steps.)") == 42
    # Ambiguous "1.000": decimal or grouped; grading accepts either reading.
    assert final_readings("Die Antwort lautet 1.000 Euro.") == (1.0, 1000.0)
    assert final_readings("the answer is 0.125") == (0.125,)
    assert final_number("no digits here") is None


def test_gsm8k_cases_grade_the_final_number():
    rows = [{"question": "Q?", "answer": "work <<1+1=2>>\n#### 1,600"}]
    (case,) = gsm8k.build_cases(rows)
    assert case.name == "gsm8k/test-0" and case.suite == "gsm8k"
    assert passes(case, run_with("Step 1: 800 * 2 = 1600.\nAnswer: 1,600"))
    assert not passes(case, run_with("It is 1600 dollars, i.e. 2 lots of 800"))


def test_mgsm_tsv_and_language_check():
    text = 'Wie viele Eier hat sie?\t18\n"Ein ""Zitat""\tmit Tab"\t2,125\n'
    rows = mgsm.parse_tsv(text)
    assert rows == [("Wie viele Eier hat sie?", 18.0), ('Ein "Zitat"\tmit Tab', 2125.0)]
    case = mgsm.build_cases("de", rows)[0]
    assert case.category == "mgsm-de" and case.suite == "mgsm"
    assert passes(case, run_with("Sie hat 16 - 3 - 4 = 9 Eier, also ist das Ergebnis 18."))
    assert not passes(case, run_with("She has 9 eggs, so the answer is 18."))  # wrong language


def test_loaders_read_the_cache_offline(tmp_path):
    p = mgsm.cache_path(tmp_path, "de")
    p.parent.mkdir(parents=True)
    p.write_text("".join(f"Frage {i}?\t{i}\n" for i in range(10)))
    loaded = load_bench("mgsm.de:4", tmp_path, offline=True)
    assert len(loaded.cases) == 4 and loaded.meta["available"] == 10
    assert loaded.meta["license"] == "CC-BY-SA-4.0"
    with pytest.raises(BenchError):
        load_bench("gsm8k:3", tmp_path, offline=True)  # not cached, no network allowed

    g = gsm8k.cache_path(tmp_path)
    g.parent.mkdir(parents=True)
    g.write_text(json.dumps({"rows": [{"question": "q", "answer": "#### 5"}] * 3}))
    assert len(load_bench("gsm8k", tmp_path, offline=True).cases) == 3


# -- IFEval ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("instruction", "kwargs", "good", "bad"),
    [
        ("punctuation:no_comma", {}, "No commas here.", "One, two."),
        ("length_constraints:number_words", {"num_words": 3, "relation": "less than"},
         "Two words", "Far too many words"),
        ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"},
         "Dr. Smith came. He left!", "Dr. Smith came home."),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2},
         "*one* and **two**", "*one* only"),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2},
         "* a\n- b", "* a\n* b\n* c"),
        ("detectable_format:title", {}, "<<My Title>>\nText", "<< >> nothing"),
        ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{a: 1}"),
        ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2},
         "Section 1\nfoo\nSection 2\nbar", "Section 1 only"),
        ("detectable_format:constrained_response", {}, "My answer is yes.", "Yes."),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2},
         "First.\n***\nSecond.", "First.\n***\n\n***\nSecond."),
        ("length_constraints:nth_paragraph_first_word",
         {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
         "Hello.\n\n\"Then, bye.", "Hello.\n\nAnd bye."),
        ("detectable_content:number_placeholders", {"num_placeholders": 2},
         "[name] lives at [address]", "[name] only"),
        ("detectable_content:postscript", {"postscript_marker": "P.S."},
         "Body\nP.S. remember", "Body only"),
        ("detectable_content:postscript", {"postscript_marker": "P.P.S"},
         "Body\np. p. s. later", "Body\nP.S. no"),
        ("combination:two_responses", {}, "A\n******\nB", "A\n******\nA"),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."},
         "say hi. Hi!", "Hi! Say hi."),
        ("startend:end_checker", {"end_phrase": "Is there anything else?"},
         'Done. Is there anything else?"', "Is there anything else? Done."),
        ("startend:quotation", {}, '"quoted"', 'Sure: "quoted"'),
        ("keywords:existence", {"keywords": ["alpha", "beta"]}, "Alpha and BETA", "alpha"),
        ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"},
         "cat Cat", "one cat"),
        ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "badge is fine", "Bad."),
        ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "at least"},
         "Zig zag", "zig"),
        ("change_case:capital_word_frequency",
         {"capital_frequency": 2, "capital_relation": "less than"}, "ONE shout", "TWO LOUD"),
    ],
)  # fmt: skip
def test_ifeval_checkers(instruction, kwargs, good, bad):
    label, check = ifeval.instruction_check(instruction, kwargs)
    assert label == f"ifeval {instruction}"
    assert check(run_with(good)), good
    assert not check(run_with(bad)), bad
    assert not check(run_with("   "))  # strict: empty answers never pass


def test_ifeval_rows_and_unsupported_instructions(tmp_path):
    rows = [
        {"key": 1, "prompt": "No commas. Title it.",
         "instruction_id_list": ["punctuation:no_comma", "detectable_format:title"],
         "kwargs": [{}, {"unused": None}]},
        {"key": 2, "prompt": "Answer in German.",
         "instruction_id_list": ["language:response_language"], "kwargs": [{"language": "de"}]},
    ]  # fmt: skip
    case = ifeval.build_case(rows[0])
    assert case is not None and case.category == "ifeval-punctuation"
    assert passes(case, run_with("<<Title>>\nNo commas at all"))
    assert not passes(case, run_with("<<Title>>\nA, B"))
    assert ifeval.build_case(rows[1]) is None

    p = ifeval.cache_path(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text("\n".join(json.dumps(r) for r in rows))
    loaded = load_bench("ifeval", tmp_path, offline=True)
    assert (len(loaded.cases), loaded.meta["skipped"]) == (1, 1)


def test_sentence_splitter_matches_reference_behaviour():
    assert len(ifeval.split_into_sentences("Mr. Smith went to Washington. He liked it.")) == 2
    assert len(ifeval.split_into_sentences("Pi is 3.14! Wow... ok")) == 3


# -- BFCL ----------------------------------------------------------------------------------

FN = {
    "name": "geo.distance",
    "description": "Distance between two cities.",
    "parameters": {
        "type": "dict",
        "properties": {
            "origin": {"type": "string", "description": "From."},
            "destination": {"type": "string", "description": "To."},
            "precision": {"type": "float", "description": "Rounding."},
            "stops": {"type": "array", "items": {"type": "string"}, "description": "Via."},
            "options": {"type": "dict", "properties": {"mode": {"type": "string"}},
                        "description": "Extra."},
            "unit": {"type": "string", "description": "km or mi."},
        },
        "required": ["origin", "destination"],
    },
}  # fmt: skip
ANSWER = {
    "origin": ["New York City", "NYC"],
    "destination": ["Boston"],
    "precision": [0.5, ""],
    "stops": [["Hartford"], ""],
    "options": [{"mode": ["car", "driving"]}, ""],
    "unit": ["km"],
}


def test_bfcl_schema_conversion_and_stub():
    stub = bfcl.StubTool(FN)
    assert stub.name == "geo_distance" and stub.original_name == "geo.distance"
    params = stub.parameters
    assert params["type"] == "object" and params["required"] == ["origin", "destination"]
    assert params["properties"]["precision"]["type"] == "number"
    assert params["properties"]["options"]["type"] == "object"
    assert params["properties"]["stops"]["items"]["type"] == "string"
    assert "Python 3 syntax" in stub.description


@pytest.mark.parametrize(
    ("args", "ok"),
    [
        ({"origin": "nyc", "destination": "Boston", "unit": "km"}, True),
        ({"origin": "New York-City", "destination": "boston", "unit": "KM"}, True),  # standardized
        ({"origin": "NYC", "destination": "Boston", "unit": "km", "precision": 1 / 2}, True),
        ({"origin": "NYC", "destination": "Boston", "unit": "km", "stops": ["hartford"]}, True),
        ({"origin": "NYC", "destination": "Boston", "unit": "km", "options": {"mode": "Car"}},
         True),
        ({"origin": "NYC", "destination": "Boston"}, False),  # unit has no "" -> required
        ({"origin": "NYC", "unit": "km"}, False),  # missing required
        ({"origin": "NYC", "destination": "Boston", "unit": "km", "color": "red"}, False),
        ({"origin": "NYC", "destination": "Boston", "unit": "km", "precision": "0.5"}, False),
        ({"origin": "NYC", "destination": "Boston", "unit": "km", "stops": ["Albany"]}, False),
        ({"origin": "NYC", "destination": "Boston", "unit": "km", "options": {"mode": "bus"}},
         False),
        ({"origin": "LA", "destination": "Boston", "unit": "km"}, False),
    ],
)  # fmt: skip
def test_bfcl_ast_matching(args, ok):
    assert (bfcl.check_call(FN, args, ANSWER) is None) is ok


def test_bfcl_int_accepted_for_float_and_list_of_dicts():
    fn = {"name": "f", "parameters": {"type": "dict", "required": ["x", "rows"], "properties": {
        "x": {"type": "float"},
        "rows": {"type": "array", "items": {"type": "dict"}},
    }}}  # fmt: skip
    answer = {"x": [2.0], "rows": [[{"k": ["a"], "v": [1, ""]}]]}
    assert bfcl.check_call(fn, {"x": 2, "rows": [{"k": "A"}]}, answer) is None
    assert bfcl.check_call(fn, {"x": 2, "rows": [{"k": "a"}, {"k": "a"}]}, answer) is not None
    xs = {"name": "g", "parameters": {"type": "dict", "required": ["xs"], "properties": {
        "xs": {"type": "array", "items": {"type": "float"}}}}}  # fmt: skip
    assert bfcl.check_call(xs, {"xs": [1, 2.5]}, {"xs": [[1.0, 2.5]]}) is None


def test_bfcl_cases_grade_first_step_calls():
    item = {"id": "simple_7", "question": [[{"role": "user", "content": "NYC to Boston in km?"}]],
            "function": [FN]}  # fmt: skip
    gold = [{"id": "simple_7", "ground_truth": [{"geo.distance": ANSWER}]}]
    (case,) = bfcl.build_cases("simple", [item], gold)
    assert case.tools == [] and [t.name for t in case.stub_tools] == ["geo_distance"]
    good = {"name": "geo_distance", "arguments": {"origin": "NYC", "destination": "Boston",
            "unit": "km"}}  # fmt: skip
    plan = {"name": "update_plan", "arguments": {}, "step": 1}
    assert passes(case, run_with(calls=[plan, {**good, "step": 2}]))
    assert not passes(case, run_with(calls=[{**good, "step": 1}, {**good, "step": 1}]))  # two
    wrong = {"name": "geo_distance", "arguments": {"origin": "LA"}, "step": 1}
    assert not passes(case, run_with(calls=[wrong, {**good, "step": 2}]))  # first step counts
    assert not passes(case, run_with("I can't do that."))
    broken = {**good, "step": 1, "parse_error": "bad JSON"}
    assert not passes(case, run_with(calls=[broken]))  # malformed calls never pass

    irr = {"id": "irrelevance_1", "question": [[{"role": "user", "content": "Tell a joke"}]],
           "function": [FN]}  # fmt: skip
    (icase,) = bfcl.build_cases("irrelevance", [irr], None)
    assert passes(icase, run_with("Why did the chicken...", calls=[plan]))
    assert not passes(icase, run_with(calls=[{**good, "step": 1}]))
    assert not passes(icase, run_with(calls=[{"name": "made_up", "arguments": {}, "step": 1}]))


# -- statistics ---------------------------------------------------------------------------


def test_wilson_and_mcnemar():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = wilson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-4)
    assert math.isnan(wilson(0, 0)[0])
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(1, 1) == 1.0 and mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(2, 10) == pytest.approx(0.03857, abs=1e-4)
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    diffs = {f"c{i}": [1.0 if i % 3 == 0 else 0.0] for i in range(30)}
    lo, hi = bootstrap_diff_ci(diffs, n_boot=2000, seed=1)
    assert (lo, hi) == bootstrap_diff_ci(diffs, n_boot=2000, seed=1)
    assert lo < 1 / 3 < hi and lo > 0


def _result(case: str, passed: bool, repeat: int = 0, suite: str = "dev", **kw) -> CaseResult:
    return CaseResult(case, "cat", passed, [] if passed else ["x"], "", [], 0, 1, 2.0, 10,
                      suite=suite, repeat=repeat, seed=repeat, **kw)  # fmt: skip


def test_paired_report():
    a = SuiteResult("m", "a", "2026-01-01T00:00:00", {})
    b = SuiteResult("m", "b", "2026-01-01T00:00:00", {})
    for i in range(40):
        a.results.append(_result(f"g{i}", i < 20, suite="gsm8k"))
        b.results.append(_result(f"g{i}", i < 30, suite="gsm8k"))  # 10 more pass, none lost
    a.results.append(_result("own", True))
    b.results.append(_result("own", False))
    report = paired_report(a, b, n_boot=1000)
    rows = {r["suite"]: r for r in report["suites"]}
    assert list(rows) == ["dev", "gsm8k", "all"]
    g = rows["gsm8k"]
    assert (g["pairs"], g["only_a"], g["only_b"]) == (40, 0, 10)
    assert g["diff"] == pytest.approx(0.25) and g["diff_ci"][0] > 0
    assert g["p_mcnemar"] == pytest.approx(2 / 2**10)
    assert g["a"]["rate"] == 0.5 and g["b"]["rate"] == 0.75
    assert rows["all"]["pairs"] == 41 and rows["dev"]["only_a"] == 1
    assert report["warnings"] == []


def test_paired_report_held_out_row_excludes_dev():
    a = SuiteResult("m", "a", "2026-01-01T00:00:00", {})
    b = SuiteResult("m", "b", "2026-01-01T00:00:00", {})
    for suite in ("gsm8k", "bfcl"):
        for i in range(4):
            a.results.append(_result(f"{suite}{i}", i < 2, suite=suite))
            b.results.append(_result(f"{suite}{i}", i < 3, suite=suite))
    for i in range(10):  # dev gets much worse: visible in "all", not in "held-out"
        a.results.append(_result(f"own{i}", True))
        b.results.append(_result(f"own{i}", False))
    rows = {r["suite"]: r for r in paired_report(a, b, n_boot=200)["suites"]}
    assert list(rows) == ["dev", "bfcl", "gsm8k", "held-out", "all"]
    assert (rows["held-out"]["pairs"], rows["held-out"]["only_b"]) == (8, 2)
    assert rows["held-out"]["diff"] > 0 > rows["all"]["diff"]


def test_efficiency_handles_old_results():
    old = [_result("a", True), _result("b", False)]
    e = efficiency(old)
    assert e["median_s"] == 2.0 and e["tokens"] is None and e["cache_hit"] is None
    new = [_result("a", True, prompt_tokens=1000, cached_tokens=750, requests=2)]
    e = efficiency(new)
    assert e["cache_hit"] == 0.75 and e["tokens"] == 1010 and e["requests"] == 2


def test_old_result_files_still_load(tmp_path):
    old_keys = {"category": "tools", "passed": True, "failed_checks": [], "answer": "42",
                "tools": ["calculator"], "tool_errors": 0, "steps": 2, "seconds": 1.5,
                "completion_tokens": 30, "error": None, "revised": False}  # fmt: skip
    data = {
        "model": "apertus-8b", "label": "baseline", "started": "2026-12-01T10:00:00",
        "settings": {"agent": {}},
        "summary": {"passed": 3, "total": 3},
        "results": [{"case": "calc", **old_keys}, {"case": "other", **old_keys},
                    {"case": "calc", **old_keys, "some_future_field": 1}],
    }  # fmt: skip
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data))
    s = SuiteResult.load(path)
    assert [(r.case, r.repeat, r.suite) for r in s.results] == [
        ("calc", 0, "dev"),
        ("other", 0, "dev"),
        ("calc", 1, "dev"),
    ]
    assert s.results[0].calls == [] and s.results[0].prompt_tokens == 0
    # Round trip keeps the new fields.
    s.results[0].calls = [{"name": "calculator", "arguments": {"x": "1+1"}, "step": 1}]
    again = tmp_path / "again.json"
    again.write_text(json.dumps(s.to_json()))
    assert SuiteResult.load(again).results[0].calls[0]["name"] == "calculator"
    assert paired_report(s, SuiteResult.load(again))["suites"][0]["pairs"] == 3


# -- runner ----------------------------------------------------------------------------------


async def test_run_suite_seeds_stubs_order_and_telemetry(scripted, tmp_path):
    from lmh.app import Harness
    from lmh.config import Config, HarnessSettings, ProviderConfig
    from lmh.protocol.events import Usage
    from lmh.providers.base import RawDelta

    usage = Usage(prompt_tokens=120, completion_tokens=8, cached_tokens=100, requests=1)
    text = '<tool_call>{"name": "geo_distance", "arguments": {"origin": "NYC", ' \
           '"destination": "Boston", "unit": "km"}}</tool_call>'  # fmt: skip
    call = [RawDelta(content=text), RawDelta(finish_reason="stop", usage=usage)]
    # BFCL grades the first step's calls only, so the run stops there (one request).
    p = scripted([call, call])
    h = Harness(
        Config(
            harness=HarnessSettings(
                data_dir=tmp_path, workspace=tmp_path / "ws", traces=False, route=False
            ),
            providers={"fake": ProviderConfig(base_url="http://x/v1")},
            models={"m": {"model": "qwen3-8b"}},
        )
    )
    await h.start(discover=False, mcp=False)
    h.providers["fake"] = p
    h._clients.clear()

    item = {"id": "simple_7", "question": [[{"role": "user", "content": "NYC to Boston?"}]],
            "function": [FN]}  # fmt: skip
    gold = [{"id": "simple_7", "ground_truth": [{"geo.distance": ANSWER}]}]
    cases = bfcl.build_cases("simple", [item], gold)
    suite = await run_suite(h, "m", cases, repeat=2, seed=7)
    await h.aclose()

    assert [r.passed for r in suite.results] == [True, True]
    assert [(r.repeat, r.seed) for r in suite.results] == [(0, 7), (1, 8)]
    assert [pl.get("seed") for pl in p.payloads] == [7, 8]
    # Only the stub was offered, under its API-safe name.
    offered = json.dumps(p.payloads[0])
    assert "geo_distance" in offered and "calculator" not in offered
    r = suite.results[0]
    assert r.suite == "bfcl" and r.calls[0]["name"] == "geo_distance" and r.calls[0]["step"] == 1
    assert (r.requests, r.prompt_tokens, r.cached_tokens, r.completion_tokens) == (1, 120, 100, 8)
    assert r.steps == 1
    assert suite.settings["seed"] == 7 and suite.settings["shuffle"] is True


async def test_run_suite_runs_cases_concurrently_in_order(scripted, tmp_path):
    import asyncio

    from lmh.app import Harness
    from lmh.config import Config, HarnessSettings, ProviderConfig
    from lmh.evals.cases import Case
    from lmh.providers.base import RawDelta

    class Slow(type(scripted([]))):
        active = peak = 0

        async def stream_chat(self, payload):
            Slow.active += 1
            Slow.peak = max(Slow.peak, Slow.active)
            await asyncio.sleep(0.05)
            Slow.active -= 1
            word = payload["messages"][-1]["content"].split()[-1]
            yield RawDelta(content=f"echo {word}")
            yield RawDelta(finish_reason="stop")

    h = Harness(
        Config(
            harness=HarnessSettings(
                data_dir=tmp_path, workspace=tmp_path / "ws", traces=False, route=False
            ),
            providers={"fake": ProviderConfig(base_url="http://x/v1")},
            models={"m": {"model": "qwen3-8b"}},
        )
    )
    await h.start(discover=False, mcp=False)
    h.providers["fake"] = Slow([])
    h._clients.clear()
    cases = [
        Case(f"c{i}", "t", f"say w{i}", [("echoes", lambda r, i=i: r.answer == f"echo w{i}")])
        for i in range(6)
    ]
    suite = await run_suite(h, "m", cases, shuffle=False, concurrency=3, plan=False)
    await h.aclose()
    assert [r.case for r in suite.results] == [c.name for c in cases]
    assert all(r.passed for r in suite.results) and Slow.peak == 3


async def test_run_suite_grades_the_verifier_draft(scripted, tmp_path):
    from lmh.app import Harness
    from lmh.config import Config, HarnessSettings, ProviderConfig
    from lmh.evals import revision_effect
    from lmh.evals.cases import Case

    h = Harness(
        Config(
            harness=HarnessSettings(
                data_dir=tmp_path, workspace=tmp_path / "ws", traces=False, route=False
            ),
            providers={"fake": ProviderConfig(base_url="http://x/v1")},
            models={"m": {"model": "qwen3-8b"}},
        )
    )
    await h.start(discover=False, mcp=False)
    h.providers["fake"] = scripted(["41.", '{"problems": ["off by one"], "ok": false}', "42."])
    h._clients.clear()
    case = Case("c", "t", "6*7?", [("42", lambda r: "42" in r.answer)])
    suite = await run_suite(h, "m", [case], plan=False, verify="always", verify_rounds=1)
    await h.aclose()
    r = suite.results[0]
    assert r.passed and r.revised and r.draft == "41." and r.draft_passed is False
    eff = revision_effect(suite.results)
    assert (eff["fixed"], eff["broke"], eff["passed"], eff["passed_without"]) == (1, 0, 1, 0)
    assert revision_effect([]) is None


def test_vote_keys_and_majority():
    from lmh.agent.vote import answer_key, final_number, majority

    assert final_number("So 1,234,567 in total.") == 1234567
    assert final_number("3,5 kg") == 3.5
    assert final_number(r"\boxed{42}, not 7") == 42
    assert final_number("no numbers") is None
    assert answer_key("It costs $18.") == answer_key("The answer is 18") == "num:18"
    assert answer_key("1000001") != answer_key("1000002")
    assert answer_key("Total:\n2.5 kg") == "num:2.5"
    # Prose that only mentions a number earlier is compared as text.
    assert answer_key("Founded in 1998.\nIt grew fast.").startswith("text:")
    assert answer_key("Hello  World!") == answer_key("hello world") == "text:hello world"
    calls = [{"name": "f", "arguments": {"a": 1}}]
    assert answer_key("", calls) == answer_key(" ", list(calls))
    assert answer_key("") is None
    assert majority(["a", "b", "b", None]) == 1
    assert majority(["a", "b", "c"]) == 0  # no agreement: first run
    assert majority([None, None]) == 0
    assert majority(["a", "b", "b", "a"]) == 0  # tie: the earlier key
    assert majority([None, "a", "b"]) == 1  # a failed sample 0 abstains
    assert answer_key("Alice [1].") != answer_key("Bob [1].")  # citations aren't answers
    assert final_number("0,125") == 0.125 and final_number(r"\boxed{1{,}000}") == 1000


async def test_run_suite_votes(scripted, tmp_path):
    from lmh.app import Harness
    from lmh.config import Config, HarnessSettings, ProviderConfig
    from lmh.evals import vote_effect
    from lmh.evals.cases import Case
    from lmh.providers.base import RawDelta

    answers = {1: "It is 41.", 1 + VOTE_SEED_STEP: "So 42.", 1 + 2 * VOTE_SEED_STEP: "42"}

    class BySeed(type(scripted([]))):
        async def stream_chat(self, payload):
            self.payloads.append(payload)
            yield RawDelta(content=answers[payload["seed"]])
            yield RawDelta(finish_reason="stop")

    h = Harness(
        Config(
            harness=HarnessSettings(
                data_dir=tmp_path, workspace=tmp_path / "ws", traces=False, route=False
            ),
            providers={"fake": ProviderConfig(base_url="http://x/v1")},
            models={"m": {"model": "qwen3-8b"}},
        )
    )
    await h.start(discover=False, mcp=False)
    h.providers["fake"] = BySeed([])
    h._clients.clear()
    case = Case("c", "t", "6*7?", [("42", lambda r: "42" in r.answer)])
    suite = await run_suite(h, "m", [case], plan=False, seed=1, case_vote=3, concurrency=2)
    await h.aclose()
    r = suite.results[0]
    assert r.passed and r.answer == "So 42." and r.votes == [False, True, True]
    assert r.vote_share == pytest.approx(2 / 3) and r.requests == 3
    v = vote_effect(suite.results)
    assert (v["voted"], v["first"], v["oracle"]) == (1, 0, 1)
    assert suite.settings["vote"] == 3


def test_bfcl_parallel_check_any_order_each_call_once():
    gold = [{"geo.distance": {**ANSWER, "destination": ["Boston"]}},
            {"geo.distance": {**ANSWER, "destination": ["Albany"]}}]  # fmt: skip
    _, check = bfcl.parallel_check([FN], gold)

    def run(*dests: str) -> Run:
        calls = [{"name": "geo_distance", "step": 1,
                  "arguments": {"origin": "NYC", "destination": d, "unit": "km"}}
                 for d in dests]  # fmt: skip
        return Run("", [], 0, 1, None, 0, 0, Path("."), Path("."), calls=calls)

    assert check(run("Boston", "Albany")) and check(run("Albany", "Boston"))
    assert not check(run("Boston", "Boston"))  # one call can't match two answers
    assert not check(run("Boston")) and not check(run("Boston", "Albany", "Albany"))
    # Order-independent matching: the first answer accepts both, the second one only.
    loose = [{"geo.distance": {**ANSWER, "destination": ["Boston", "Albany"]}},
             {"geo.distance": {**ANSWER, "destination": ["Boston"]}}]  # fmt: skip
    _, check2 = bfcl.parallel_check([FN], loose)
    assert check2(run("Boston", "Albany")) and check2(run("Albany", "Boston"))
    made_up = run("Boston", "Albany")
    made_up.calls.append({"name": "invented", "arguments": {}, "step": 1})
    assert not check(made_up)
    cases = bfcl.build_cases(
        "parallel",
        [{"id": "parallel_1", "question": [[{"role": "user", "content": "x"}]], "function": [FN]}],
        [{"id": "parallel_1", "ground_truth": gold}],
    )
    assert cases[0].suite == "bfcl-parallel" and not cases[0].stop_after_calls
    # Calls spread over steps count too (the harness is an agent loop).
    spread = run("Boston", "Albany")
    spread.calls[1]["step"] = 2
    assert check(spread)


async def test_musique_cases_search_and_grading(tmp_path):
    import httpx

    from lmh.evals.bench import musique
    from lmh.tools.base import ToolContext

    row = {
        "id": "2hop__1_2", "question": "Who married the Green performer?", "answerable": True,
        "answer": "Miquette Giraudy", "answer_aliases": ["M. Giraudy"],
        "paragraphs": [
            {"title": "Green (album)", "paragraph_text": "Green is an album by Steve Hillage."},
            {"title": "Steve Hillage", "paragraph_text": "Hillage's partner is Miquette Giraudy."},
            {"title": "Other", "paragraph_text": "Unrelated text about rivers."},
        ],
    }  # fmt: skip
    (case,) = musique.build_cases([row, {**row, "id": "2hop__3", "answerable": False}])
    assert case.category == "musique-2hop" and case.tools == [] and case.suite == "musique"
    async with httpx.AsyncClient() as http:
        ctx = ToolContext(workspace=tmp_path, data_dir=tmp_path, http=http)
        out = await case.stub_tools[0].run({"query": "Steve Hillage partner"}, ctx)
    assert out.startswith("[1] Steve Hillage")
    _, check = case.checks[0]

    def run(answer: str) -> Run:
        return Run(answer, [], 0, 1, None, 0, 0, tmp_path, tmp_path)

    assert check(run("It was Miquette Giraudy.")) and check(run("m giraudy"))
    assert not check(run("Miquette")) and not check(run("Giraudy, " + "word " * 90))


async def test_bfcl_plan_call_does_not_end_the_case(scripted, tmp_path):
    from lmh.app import Harness
    from lmh.config import Config, HarnessSettings, ProviderConfig
    from lmh.providers.base import RawDelta

    plan = '<tool_call>{"name": "update_plan", "arguments": {"steps": ' \
           '[{"step": "call it", "status": "pending"}]}}</tool_call>'  # fmt: skip
    text = '<tool_call>{"name": "geo_distance", "arguments": {"origin": "NYC", ' \
           '"destination": "Boston", "unit": "km"}}</tool_call>'  # fmt: skip
    p = scripted([[RawDelta(content=plan), RawDelta(finish_reason="stop")],
                  [RawDelta(content=text), RawDelta(finish_reason="stop")]])  # fmt: skip
    h = Harness(
        Config(
            harness=HarnessSettings(
                data_dir=tmp_path, workspace=tmp_path / "ws", traces=False, route=False
            ),
            providers={"fake": ProviderConfig(base_url="http://x/v1")},
            models={"m": {"model": "qwen3-8b"}},
        )
    )
    await h.start(discover=False, mcp=False)
    h.providers["fake"] = p
    h._clients.clear()
    item = {"id": "simple_7", "question": [[{"role": "user", "content": "NYC to Boston?"}]],
            "function": [FN]}  # fmt: skip
    gold = [{"id": "simple_7", "ground_truth": [{"geo.distance": ANSWER}]}]
    suite = await run_suite(h, "m", bfcl.build_cases("simple", [item], gold))
    await h.aclose()
    r = suite.results[0]
    assert r.passed and [c["name"] for c in r.calls] == ["update_plan", "geo_distance"]
    assert r.requests == 2  # stopped after the stub call, not after the plan
