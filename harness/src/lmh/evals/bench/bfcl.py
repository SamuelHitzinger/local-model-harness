"""BFCL: Berkeley Function Calling Leaderboard v3, single-turn AST categories.

* Source: ``gorilla-llm/Berkeley-Function-Calling-Leaderboard`` on Hugging Face,
  raw JSON-lines files (the card warns against ``load_dataset``), pinned to
  revision ``61fc0608``. License: Apache-2.0.
* Subsets: ``simple`` (400 items, one function offered), ``multiple`` (200, 2-4
  functions offered, one is right), ``irrelevance`` (240, none of the offered
  functions fits the request). ``bfcl:60`` draws 20 from each. Opt-in (not in the
  default set, so older results stay comparable): ``parallel`` (200, one function,
  several calls in one turn) and ``parallel_multiple`` (200, several functions,
  several calls), e.g. ``--bench bfcl.parallel,parallel_multiple``.
* Setup: the item's functions become *stub tools* for that case only (no harness
  tools). Names are made API-safe the way BFCL does for OpenAI-style models
  (``math.factorial`` -> ``math_factorial``) and parameter types are converted to
  JSON schema as in BFCL's ``convert_to_tool`` (``dict`` -> object, ``float`` ->
  number, ``tuple`` -> array, ``any`` -> string). A stub returns ``ok`` and
  records nothing itself: the harness's tool-call events are graded.
* Grading (port of BFCL's ``ast_checker`` for Python, Apache-2.0): the tool calls
  of the first step that called any stub must be exactly one call, to the right
  function, with every required parameter, no unknown parameter, every value in
  the allowed list (strings compared after BFCL's ``standardize_string``; ints
  accepted for floats; lists and dicts compared element-wise), and optional
  parameters may be omitted only where the answer lists ``""``. Parallel subsets
  (BFCL's ``parallel_function_checker_no_order``): exactly as many calls as the
  answer has, each matching a different expected call, in any order. Unlike BFCL,
  the calls may be spread over several steps of the turn (the harness is an agent
  loop; models such as Apertus make one call per step), so these cases run until
  the final answer and every stub call of the turn counts. Irrelevance:
  passes iff no stub was called at all. The harness's own ``update_plan`` calls
  are ignored.
* Pitfalls: arguments are graded as the model emitted them (before the harness
  coerces types), so ``"5"`` for an integer fails as it does in BFCL. The harness
  system prompt and step loop are part of what's measured; a model that answers in
  prose instead of calling fails ``simple``/``multiple`` and passes
  ``irrelevance``, so read the three subsets together.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lmh.evals.bench.common import HF, BenchCase, BenchError, BenchLoad, fetch_file, sample
from lmh.evals.checks import Check
from lmh.tools.base import Tool, ToolContext

if TYPE_CHECKING:
    from lmh.evals.runner import Run

NAME = "bfcl"
DATASET = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
LICENSE = "Apache-2.0"
SUBSETS: tuple[str, ...] = ("simple", "multiple", "irrelevance")  # the default set
OPTIONAL_SUBSETS: tuple[str, ...] = ("parallel", "parallel_multiple")
HARNESS_TOOLS = {"update_plan"}

# BFCL's GORILLA_TO_OPENAPI (Python-relevant part).
_TO_JSON_SCHEMA = {
    "integer": "integer", "number": "number", "float": "number", "string": "string",
    "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array",
    "dict": "object", "object": "object", "tuple": "array", "any": "string",
}  # fmt: skip
# BFCL's PYTHON_TYPE_MAPPING.
_PY_TYPES: dict[str, type] = {
    "string": str, "integer": int, "float": float, "boolean": bool,
    "array": list, "tuple": list, "dict": dict, "any": str,
}  # fmt: skip
_NESTED = ("array", "tuple")


# -- tools -------------------------------------------------------------------------


def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def _convert_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_convert_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: _convert_schema(v) for k, v in node.items()}
    t = node.get("type")
    if isinstance(t, str):
        if t == "float":
            out["format"] = "float"
            out["description"] = (
                node.get("description", "") + " This is a float type value."
            ).strip()
        out["type"] = _TO_JSON_SCHEMA.get(t, "string")
    return out


def to_parameters(params: dict[str, Any]) -> dict[str, Any]:
    props = {
        k: _convert_schema(v if "type" in v else {**v, "type": "string"})
        for k, v in params.get("properties", {}).items()
    }
    return {"type": "object", "properties": props, "required": list(params.get("required", []))}


class StubTool(Tool):
    """A BFCL function offered to the model; calling it does nothing."""

    def __init__(self, fn: dict[str, Any]) -> None:
        self.original_name = fn["name"]
        self.name = safe_name(fn["name"])
        self.description = (
            fn.get("description", "") + " Note that the provided function is in Python 3 syntax."
        ).strip()
        self.parameters = to_parameters(fn.get("parameters") or {})

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return "ok"


# -- AST checker (port of bfcl ast_checker, Python) -----------------------------------------


def standardize_string(s: str) -> str:
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def _answer_type(possible: list[Any]) -> type | None:
    for answer in possible:
        if answer != "":
            return type(answer)
    return None


def _type_ok(
    value: Any, possible: list[Any], expected: type, nested: type | None
) -> tuple[bool, bool]:
    """(valid, is_variable)."""
    answer_type = _answer_type(possible)
    is_variable = answer_type is not None and answer_type is not expected
    if type(value) is expected:
        if nested is None:
            return True, is_variable
        for item in possible:
            if type(item) is list and all(_type_ok(v, item, nested, None)[0] for v in value):
                return True, is_variable
            if type(item) is not list:
                return True, is_variable
        return False, is_variable
    if answer_type is not None and type(value) is answer_type:
        return True, True
    return False, is_variable


def _std(v: Any) -> Any:
    return standardize_string(v) if type(v) is str else v


def _dict_ok(value: dict[str, Any], possible: list[Any]) -> bool:
    for answer in possible:
        if answer == "" or not isinstance(answer, dict):
            continue
        ok = True
        for k, v in value.items():
            if k not in answer or _std(v) not in [_std(a) for a in answer[k]]:
                ok = False
                break
        if ok and all(k in value or "" in v for k, v in answer.items()):
            return True
    return False


def _list_dict_ok(value: list[Any], possible: list[Any]) -> bool:
    for answer in possible:
        if not isinstance(answer, list) or len(value) != len(answer):
            continue
        if all(
            isinstance(v, dict) and _dict_ok(v, [a]) for v, a in zip(value, answer, strict=True)
        ):
            return True
    return False


def _list_ok(value: list[Any], possible: list[Any]) -> bool:
    got = [_std(v) for v in value]
    for answer in possible:
        # The reference iterates every answer, so the optional marker "" acts as [].
        items = answer if isinstance(answer, list) else [] if answer == "" else None
        if items is not None and got == [_std(a) for a in items]:
            return True
    return False


def check_call(
    fn: dict[str, Any], args: dict[str, Any], answer: dict[str, list[Any]]
) -> str | None:
    """None if ``args`` matches one of BFCL's possible answers for ``fn``, else why not."""
    props = (fn.get("parameters") or {}).get("properties", {})
    required = (fn.get("parameters") or {}).get("required", [])
    for p in required:
        if p not in args:
            return f"missing required parameter {p!r}"
    for p, value in args.items():
        if p not in props or p not in answer:
            return f"unexpected parameter {p!r}"
        type_desc = props[p].get("type", "string")
        expected = _PY_TYPES.get(type_desc, str)
        nested = None
        if type_desc in _NESTED:
            nested = _PY_TYPES.get((props[p].get("items") or {}).get("type", "string"), str)
        if type_desc == "tuple" and type(value) is tuple:
            value = list(value)
        if type_desc == "float" and type(value) is int:
            value = float(value)
        if nested is float and isinstance(value, list):
            # JSON can't tell 1 from 1.0: ints in a float array are fine (BFCL only
            # converts top-level values; this is deliberately more lenient).
            value = [float(v) if type(v) is int else v for v in value]
        valid, is_variable = _type_ok(value, answer[p], expected, nested)
        if not valid:
            return f"wrong type for {p!r}: {type(value).__name__}, expected {type_desc}"
        if not is_variable:
            if expected is dict:
                ok = _dict_ok(value, answer[p])
            elif expected is list and nested is dict:
                ok = _list_dict_ok(value, answer[p])
            elif expected is str:
                ok = _std(value) in [standardize_string(a) for a in answer[p] if type(a) is str]
            elif expected is list:
                ok = _list_ok(value, answer[p])
            else:
                ok = value in answer[p]
            if not ok:
                return f"wrong value for {p!r}: {value!r}"
            continue
        if value not in answer[p]:
            return f"wrong value for {p!r}: {value!r}"
    for p, allowed in answer.items():
        if p not in args and "" not in allowed:
            return f"missing parameter {p!r}"
    return None


def first_step_calls(run: Run) -> list[dict[str, Any]]:
    """Calls (minus harness tools) of the first step that made any."""
    calls = [c for c in run.calls if c.get("name") not in HARNESS_TOOLS]
    if not calls:
        return []
    step = calls[0].get("step")
    return [c for c in calls if c.get("step") == step]


def ast_check(
    functions: list[dict[str, Any]], ground_truth: list[dict[str, Any]], subset: str
) -> Check:
    """As BFCL: for ``simple`` the expected function is the one offered (the answer's
    key is ignored); for ``multiple`` it is looked up by the answer's key."""
    by_safe = {safe_name(f["name"]): f for f in functions}
    (want_name, allowed), *_ = ground_truth[0].items()
    if subset == "simple":
        want = functions[0]
    else:
        want = next((f for f in functions if f["name"] == want_name), None)
        if want is None:
            raise BenchError(f"bfcl: answer names unknown function {want_name!r}")

    def fn(run: Run) -> bool:
        calls = first_step_calls(run)
        if len(calls) != 1:
            return False
        call = calls[0]
        if call.get("parse_error") or by_safe.get(call["name"]) is not want:
            return False  # malformed arguments never count as a correct call
        args = call.get("arguments")
        return isinstance(args, dict) and check_call(want, args, allowed) is None

    return (f"calls {want['name']} correctly", fn)


def parallel_check(functions: list[dict[str, Any]], ground_truth: list[dict[str, Any]]) -> Check:
    """All expected calls in one step, in any order, each matched by a different call."""
    by_name = {f["name"]: f for f in functions}
    by_safe = {safe_name(f["name"]): f for f in functions}
    expected = []
    for entry in ground_truth:
        (name, allowed), *_ = entry.items()
        if name not in by_name:
            raise BenchError(f"bfcl: answer names unknown function {name!r}")
        expected.append((by_name[name], allowed))

    def fn(run: Run) -> bool:
        calls = [c for c in run.calls if c.get("name") not in HARNESS_TOOLS]
        if len(calls) != len(expected):  # made-up or extra calls fail too
            return False
        fits = [
            [
                j
                for j, c in enumerate(calls)
                if not c.get("parse_error")
                and by_safe.get(c["name"]) is want
                and isinstance(c.get("arguments"), dict)
                and check_call(want, c["arguments"], allowed) is None
            ]
            for want, allowed in expected
        ]
        return _perfect_matching(fits, len(calls))

    names = sorted({f["name"] for f, _ in expected})
    return (f"makes {len(expected)} correct calls to {', '.join(names)}", fn)


def _perfect_matching(fits: list[list[int]], n: int) -> bool:
    """Can every expected call get its own emitted call? (Kuhn's augmenting paths;
    a greedy pass depends on the order of the calls.)"""
    owner: list[int | None] = [None] * n

    def assign(i: int, seen: set[int]) -> bool:
        for j in fits[i]:
            if j in seen:
                continue
            seen.add(j)
            if owner[j] is None or assign(owner[j], seen):  # type: ignore[arg-type]
                owner[j] = i
                return True
        return False

    return all(assign(i, set()) for i in range(len(fits)))


def no_call_check() -> Check:
    """Irrelevance: any function call (offered or made up) fails, as in BFCL."""
    return (
        "calls no function",
        lambda r: not any(c.get("name") not in HARNESS_TOOLS for c in r.calls),
    )


# -- loading -------------------------------------------------------------------------


def _file(subset: str) -> str:
    return f"BFCL_v3_{subset}.json"


def cache_path(data_dir: Path, rel: str) -> Path:
    return data_dir / "bench" / NAME / REVISION[:12] / rel


def fetch(data_dir: Path, subset: str, *, offline: bool = False) -> tuple[Path, Path | None]:
    rels = [_file(subset)] + (
        [] if subset == "irrelevance" else [f"possible_answer/{_file(subset)}"]
    )
    paths = [
        fetch_file(
            f"{HF}/{DATASET}/resolve/{REVISION}/{rel}", cache_path(data_dir, rel), offline=offline
        )
        for rel in rels
    ]
    return paths[0], (paths[1] if len(paths) > 1 else None)


def _jsonl(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_cases(
    subset: str, items: list[dict[str, Any]], answers: list[dict[str, Any]] | None
) -> list[BenchCase]:
    gold = {a["id"]: a["ground_truth"] for a in answers or []}
    cases = []
    for item in items:
        turns = item["question"]
        if len(turns) != 1 or len(turns[0]) != 1 or turns[0][0].get("role") != "user":
            continue  # single-turn, single-message items only
        functions = item["function"]
        if subset == "irrelevance":
            check = no_call_check()
        else:
            if item["id"] not in gold:
                raise BenchError(f"bfcl {subset}: no possible answer for {item['id']}")
            if subset in OPTIONAL_SUBSETS:
                check = parallel_check(functions, gold[item["id"]])
            else:
                check = ast_check(functions, gold[item["id"]], subset)
        cases.append(
            BenchCase(
                name=f"{NAME}/{item['id']}",
                category=f"{NAME}-{subset}",
                prompt=turns[0][0]["content"],
                checks=[check],
                tools=[],
                max_steps=4 if subset not in OPTIONAL_SUBSETS else 3 + len(gold[item["id"]]),
                # The harness as deployed: its planning tool stays (plan calls are not
                # graded; on irrelevance items Apertus uses it to step back instead of
                # calling a wrong function: 21.7% vs 2.1% without it). Verify off: the
                # stubs only answer "ok", nothing to check against. The run stops after
                # the first step with calls to the item's functions (parallel subsets:
                # every call of the turn is graded).
                agent={"verify": "off"},
                stop_after_calls=subset not in OPTIONAL_SUBSETS,
                tags=["bench", NAME, subset],
                # Own suite: the default "bfcl" row stays comparable with older runs.
                suite=f"{NAME}-parallel" if subset in OPTIONAL_SUBSETS else NAME,
                item_id=item["id"],
                stub_tools=[StubTool(copy.deepcopy(f)) for f in functions],
            )
        )
    return cases


def load(
    data_dir: Path,
    n: int | None,
    *,
    seed: int = 0,
    subsets: list[str] | None = None,
    offline: bool = False,
) -> BenchLoad:
    chosen_subsets = subsets or list(SUBSETS)
    known = SUBSETS + OPTIONAL_SUBSETS
    if unknown := set(chosen_subsets) - set(known):
        raise BenchError(f"bfcl: unsupported subset(s) {sorted(unknown)}; have {known}")
    cases: list[BenchCase] = []
    for subset in chosen_subsets:
        items_path, answers_path = fetch(data_dir, subset, offline=offline)
        answers = _jsonl(answers_path.read_text()) if answers_path else None
        cases += build_cases(subset, _jsonl(items_path.read_text()), answers)
    chosen = sample(cases, n, seed=seed, key=lambda c: c.name, stratum=lambda c: c.category,
                    equal=True)  # fmt: skip
    return BenchLoad(
        chosen, total=len(cases), meta={"revision": REVISION, "subsets": chosen_subsets}
    )
