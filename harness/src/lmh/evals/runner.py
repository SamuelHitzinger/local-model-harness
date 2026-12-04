"""Run eval cases in isolation, store results, and compare runs with statistics."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import random
import statistics
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lmh.agent.vote import VOTE_SEED_STEP, answer_key, majority
from lmh.app import Harness
from lmh.evals.cases import Case
from lmh.memory import MemoryStore
from lmh.models.profile import Sampling
from lmh.protocol.events import (
    ErrorEvent,
    StepStart,
    TextDelta,
    ToolFinished,
    ToolStarted,
    TurnComplete,
    Usage,
    Verification,
)
from lmh.protocol.messages import Message

DEV_SUITE = "dev"  # our own cases: tuned on, so not evidence of generalisation
HELD_OUT = "held-out"  # report row: every suite except dev
_MAX_ARG_CHARS = 2000


@dataclass
class Run:
    answer: str
    tools_called: list[str]
    tool_errors: int
    steps: int
    error: str | None
    seconds: float
    completion_tokens: int
    workspace: Path
    data_dir: Path
    revised: bool = False
    failed: list[str] = field(default_factory=list)
    # With verification: the first draft the verifier sent back, and whether that draft
    # would have passed (so one run measures verify against no verify).
    draft: str | None = None
    draft_passed: bool | None = None
    # Every tool call: {"name", "arguments", "step"} (long strings clipped).
    calls: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


@dataclass
class CaseResult:
    case: str
    category: str
    passed: bool
    failed_checks: list[str]
    answer: str
    tools: list[str]
    tool_errors: int
    steps: int
    seconds: float
    completion_tokens: int
    error: str | None = None
    revised: bool = False
    # Added later; result files written before have the defaults.
    suite: str = DEV_SUITE
    repeat: int = 0
    seed: int | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    prompt_ms: float = 0.0
    gen_ms: float = 0.0
    requests: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)
    draft_passed: bool | None = None  # revised cases: did the first draft pass?
    draft: str | None = None
    # With voting: did each sample pass on its own, and the winning answer's vote share.
    votes: list[bool] | None = None
    vote_share: float | None = None


_RESULT_FIELDS = {f.name for f in fields(CaseResult)}


@dataclass
class SuiteResult:
    model: str
    label: str
    started: str
    settings: dict[str, Any]
    results: list[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    def by_category(self) -> dict[str, tuple[int, int]]:
        return _tally(self.results, lambda r: r.category)

    def by_suite(self) -> dict[str, tuple[int, int]]:
        return _tally(self.results, lambda r: r.suite)

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "label": self.label,
            "started": self.started,
            "settings": self.settings,
            "summary": {
                "passed": self.passed,
                "total": len(self.results),
                "seconds": round(sum(r.seconds for r in self.results), 1),
                "by_suite": self.by_suite(),
                "by_category": self.by_category(),
                "efficiency": efficiency(self.results),
            },
            "results": [asdict(r) for r in self.results],
        }

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.started.replace(":", "").replace("-", "")[:15]
        slug = "".join(c if c.isalnum() or c in "-_." else "-" for c in self.label or "run")
        path = directory / f"{stamp}-{self.model}-{slug}.json"
        path.write_text(json.dumps(self.to_json(), indent=2, ensure_ascii=False, default=str))
        return path

    @classmethod
    def load(cls, path: Path) -> SuiteResult:
        data = json.loads(path.read_text())
        s = cls(data["model"], data.get("label", ""), data["started"], data.get("settings", {}))
        seen: dict[str, int] = {}
        for raw in data["results"]:
            r = CaseResult(**{k: v for k, v in raw.items() if k in _RESULT_FIELDS})
            if "repeat" not in raw:
                # Older files: repeats ran the case list in order, so the n-th
                # occurrence of a case is repeat n.
                r.repeat = seen.get(r.case, 0)
            seen[r.case] = seen.get(r.case, 0) + 1
            s.results.append(r)
        return s


def _tally(
    results: Iterable[CaseResult], key: Callable[[CaseResult], str]
) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for r in results:
        p, t = out.get(key(r), (0, 0))
        out[key(r)] = (p + r.passed, t + 1)
    return dict(sorted(out.items()))


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_ARG_CHARS:
        return value[:_MAX_ARG_CHARS] + f"…[{len(value) - _MAX_ARG_CHARS} more chars]"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip(v) for v in value]
    return value


async def run_case(
    h: Harness,
    model: str,
    case: Case,
    *,
    timeout: float = 300.0,
    seed: int | None = None,
    **agent_overrides: Any,
) -> Run:
    """Run one case with a throwaway workspace and memory. ``seed`` is sent as the
    sampling seed of the agent's model requests."""
    with tempfile.TemporaryDirectory(prefix="lmh-eval-") as tmp:
        workspace, data_dir = Path(tmp) / "workspace", Path(tmp) / "data"
        workspace.mkdir()
        data_dir.mkdir()
        if case.setup:
            case.setup(workspace, data_dir)
        agent = h.agent(
            model, tools=case.tools, max_steps=case.max_steps, source="eval",
            fresh_client=True, **{**agent_overrides, **case.agent},
        )  # fmt: skip
        stubs = getattr(case, "stub_tools", None) or []
        # stop_after_calls waits for calls to these (the benchmark's own tools, not
        # e.g. the harness's planning tool); without stubs, any call counts.
        graded = {t.name for t in stubs} or _AnyName()
        if stubs:  # benchmark-provided tools for this case only (e.g. BFCL functions)
            registry = agent.tools.subset(agent.tools.names())
            for t in stubs:
                registry.register(t, replace=True)
            agent.tools = registry
        agent.ctx.workspace, agent.ctx.data_dir = workspace, data_dir
        store = MemoryStore(data_dir, ranker=h.ranker)
        agent.memory = store
        agent.ctx.services = {**agent.ctx.services, "memory": store}
        agent.trace_meta = {**agent.trace_meta, "eval_case": case.name}
        sampling = Sampling(seed=seed) if seed is not None else None

        tools: list[str] = []
        calls: list[dict[str, Any]] = []
        partial: list[str] = []  # text of the step in progress (shown on timeout)
        errors = 0
        answer, steps, error, revised = "", 0, None, False
        draft: str | None = None
        draft_passed: bool | None = None
        usage: Usage | None = None
        step = 0
        t0 = time.monotonic()

        async def consume() -> None:
            run = agent.run([Message.user(case.prompt)], sampling=sampling)
            async with contextlib.aclosing(run):
                async for ev in run:
                    if not on_event(ev):
                        return

        def on_event(ev: Any) -> bool:
            """Record one event; False = stop the run here."""
            nonlocal errors, answer, steps, error, revised, usage, step, draft, draft_passed
            if isinstance(ev, StepStart):
                if case.stop_after_calls and any(c["name"] in graded for c in calls):
                    steps = step  # the graded step is done: skip the follow-up
                    return False
                step = ev.step
                partial.clear()
            elif isinstance(ev, TextDelta):
                partial.append(ev.text)
            elif isinstance(ev, ToolStarted):
                tools.append(ev.call.name)
                calls.append(
                    {
                        "name": ev.call.name,
                        "arguments": ev.call.arguments,  # clipped only when saved
                        "step": step,
                        **({"parse_error": ev.call.parse_error} if ev.call.parse_error else {}),
                    }
                )
            elif isinstance(ev, ToolFinished):
                errors += ev.is_error
            elif isinstance(ev, Verification):
                revised = revised or not ev.ok
                if not ev.ok and draft is None:
                    # Grade the draft now, against the workspace and calls as they are
                    # before the revision changes anything.
                    draft = ev.draft
                    as_draft = Run(
                        draft, list(tools), errors, step, None, time.monotonic() - t0, 0,
                        workspace, data_dir, calls=[dict(c) for c in calls],
                    )  # fmt: skip
                    draft_passed = all(_safe_check(check, as_draft) for _, check in case.checks)
            elif isinstance(ev, TurnComplete):
                answer, steps, usage = ev.message.content, ev.steps, ev.usage
            elif isinstance(ev, ErrorEvent):
                error = ev.message
            return True

        try:
            await asyncio.wait_for(consume(), timeout)
        except TimeoutError:
            error = f"timed out after {timeout:.0f}s"
            answer = answer or "".join(partial)[-_MAX_ARG_CHARS:]  # diagnostics only
        if usage is None:  # no TurnComplete (error / timeout): what was spent so far
            usage = getattr(agent, "_usage", None) or Usage()
            steps = steps or step
        run = Run(
            answer, tools, errors, steps, error, time.monotonic() - t0, usage.completion_tokens,
            workspace, data_dir, revised, calls=calls, usage=usage,
        )  # fmt: skip
        # Checks may inspect files, so evaluate before the temp dir disappears.
        run.failed = [label for label, check in case.checks if not _safe_check(check, run)]
        run.draft, run.draft_passed = draft, draft_passed
        if error:
            run.failed.insert(0, "error")
        return run


class _AnyName:
    def __contains__(self, name: object) -> bool:
        return True


def _safe_check(check: Callable[[Run], bool], run: Run) -> bool:
    try:
        return bool(check(run))
    except Exception:
        return False


def repeat_seed(seed: int | None, repeat: int) -> int | None:
    return None if seed is None else seed + repeat


async def run_suite(
    h: Harness,
    model: str,
    cases: list[Case],
    *,
    label: str = "",
    repeat: int = 1,
    timeout: float = 300.0,
    seed: int | None = None,
    shuffle: bool = True,
    extra_settings: dict[str, Any] | None = None,
    on_result: Callable[[CaseResult], Awaitable[None] | None] | None = None,
    concurrency: int = 1,
    case_vote: int = 1,
    **agent_overrides: Any,
) -> SuiteResult:
    """Run every case ``repeat`` times. Repeat ``r`` uses sampling seed ``seed + r``
    (None: the server picks) and, with ``shuffle``, its own seeded case order, so
    slow drift (thermal throttling, cache state, other load) doesn't always hit the
    same cases. ``concurrency`` cases run at once (for servers with parallel slots);
    results keep the case order, ``on_result`` sees them as they finish.

    ``case_vote`` > 1 samples every case that many times (sample ``i`` with seed
    ``seed + i * VOTE_SEED_STEP``, so sample 0 is the unvoted run) and keeps the
    majority answer (:mod:`lmh.agent.vote`). Samples take parallel slots like cases;
    the result has the summed token usage and each sample's own pass/fail."""
    profile = h.profile(model)
    settings = {
        "profile": profile.model_dump(mode="json"),
        "agent": asdict(h.agent_config(model, **agent_overrides)),
        "tool_strategy": h.client(model).tool_strategy,
        "reranker": h.ranker.reranker is not None,
        "seed": seed,
        "repeat": repeat,
        "shuffle": shuffle,
        "vote": case_vote,
        **(extra_settings or {}),
    }
    suite = SuiteResult(model, label, datetime.now(UTC).isoformat(timespec="seconds"), settings)
    slots = asyncio.Semaphore(max(1, concurrency))

    async def sample(case: Case, s: int | None) -> Run:
        async with slots:  # the per-case timeout starts once a slot is free
            return await run_case(h, model, case, timeout=timeout, seed=s, **agent_overrides)

    async def one(case: Case, r: int, s: int | None) -> CaseResult:
        votes, share = None, None
        if case_vote <= 1:
            run = await sample(case, s)
        else:
            seeds = [None if s is None else s + i * VOTE_SEED_STEP for i in range(case_vote)]
            runs = await asyncio.gather(*(sample(case, si) for si in seeds))
            keys = [None if x.error else answer_key(x.answer, x.calls) for x in runs]
            win = majority(keys)
            run = replace(
                runs[win],
                seconds=max(x.seconds for x in runs),
                completion_tokens=sum(x.completion_tokens for x in runs),
                usage=sum((x.usage for x in runs), Usage()),
            )
            votes = [not x.failed for x in runs]
            share = keys.count(keys[win]) / case_vote if keys[win] is not None else 1 / case_vote
        u = run.usage
        result = CaseResult(
            case.name, case.category, not run.failed, run.failed, run.answer, run.tools_called,
            run.tool_errors, run.steps, round(run.seconds, 2), run.completion_tokens,
            run.error, run.revised,
            suite=getattr(case, "suite", "") or DEV_SUITE, repeat=r, seed=s,
            prompt_tokens=u.prompt_tokens, cached_tokens=u.cached_tokens,
            prompt_ms=round(u.prompt_ms, 1), gen_ms=round(u.gen_ms, 1), requests=u.requests,
            calls=[{**c, "arguments": _clip(c["arguments"])} for c in run.calls],
            draft_passed=run.draft_passed, draft=run.draft, votes=votes, vote_share=share,
        )  # fmt: skip
        if on_result:
            maybe = on_result(result)
            if maybe is not None:
                await maybe
        return result

    for r in range(repeat):
        s = repeat_seed(seed, r)
        order = list(cases)
        if shuffle:
            random.Random(f"order:{seed or 0}:{r}").shuffle(order)
        suite.results += await asyncio.gather(*(one(case, r, s) for case in order))
    return suite


def compare(a: SuiteResult, b: SuiteResult) -> list[tuple[str, str, str, str]]:
    """Per-case (case, category, a_status, b_status) where status is e.g. '2/3'."""

    def table(s: SuiteResult) -> dict[str, tuple[int, int, str]]:
        out: dict[str, tuple[int, int, str]] = {}
        for r in s.results:
            p, t, _ = out.get(r.case, (0, 0, r.category))
            out[r.case] = (p + r.passed, t + 1, r.category)
        return out

    ta, tb = table(a), table(b)
    rows = []
    for name in list(dict.fromkeys([*ta, *tb])):
        pa = f"{ta[name][0]}/{ta[name][1]}" if name in ta else "-"
        pb = f"{tb[name][0]}/{tb[name][1]}" if name in tb else "-"
        cat = (ta.get(name) or tb[name])[2]
        rows.append((name, cat, pa, pb))
    return rows


def _needs_workspace(label: str) -> bool:
    """Checks that inspect the (deleted) workspace or memory: can't be re-run later."""
    return label.startswith(("memory has", "notes/", "app.toml")) or " contains " in label


def regrade(suite: SuiteResult, cases: list[Case]) -> int:
    """Re-apply the current checks to saved answers; returns how many results changed.
    Checks that inspect the (deleted) workspace keep their original outcome."""
    by_name = {c.name: c for c in cases}
    changed = 0
    for r in suite.results:
        case = by_name.get(r.case)
        if case is None:
            continue
        run = Run(
            r.answer, r.tools, r.tool_errors, r.steps, r.error, r.seconds,
            r.completion_tokens, Path("/nonexistent"), Path("/nonexistent"), r.revised,
            calls=r.calls,
        )  # fmt: skip
        failed = ["error"] if r.error else []
        for label, check in case.checks:
            if _needs_workspace(label):
                ok = label not in r.failed_checks
            else:
                ok = _safe_check(check, run)
            if not ok:
                failed.append(label)
        if failed != r.failed_checks:
            changed += 1
            r.failed_checks, r.passed = failed, not failed
        if r.draft is not None and not any(_needs_workspace(label) for label, _ in case.checks):
            as_draft = replace(run, answer=r.draft, error=None)  # (calls: the final run's)
            r.draft_passed = all(_safe_check(check, as_draft) for _, check in case.checks)
    return changed


# -- statistics -------------------------------------------------------------------------

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        return math.nan
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def bootstrap_diff_ci(
    diffs_by_case: dict[str, list[float]], *, n_boot: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile CI of the mean paired difference, resampling *cases* (with all
    their repeats), since repeats of one case are not independent."""
    groups = [(sum(v), len(v)) for v in diffs_by_case.values() if v]
    if not groups:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    m = len(groups)
    stats = []
    for _ in range(n_boot):
        picks = rng.choices(groups, k=m)
        stats.append(sum(g[0] for g in picks) / sum(g[1] for g in picks))
    return (percentile(stats, 2.5), percentile(stats, 97.5))


def efficiency(results: list[CaseResult]) -> dict[str, Any]:
    """Per-case cost: wall time, tokens, server prompt-cache hit rate, model requests.
    Token fields are None for result files written before usage was recorded."""
    if not results:
        return {"n": 0}
    secs = [r.seconds for r in results]
    n = len(results)
    has_usage = any(r.prompt_tokens or r.requests for r in results)
    prompt = sum(r.prompt_tokens for r in results)
    cached = sum(r.cached_tokens for r in results)
    completion = sum(r.completion_tokens for r in results)
    return {
        "n": n,
        "median_s": round(statistics.median(secs), 2),
        "p95_s": round(percentile(secs, 95), 2),
        "completion_tokens": round(completion / n, 1),
        "prompt_tokens": round(prompt / n, 1) if has_usage else None,
        "tokens": round((prompt + completion) / n, 1) if has_usage else None,
        "cache_hit": round(cached / prompt, 3) if has_usage and prompt else None,
        "requests": round(sum(r.requests for r in results) / n, 2) if has_usage else None,
        "prompt_ms": round(sum(r.prompt_ms for r in results) / n, 1) if has_usage else None,
        "gen_ms": round(sum(r.gen_ms for r in results) / n, 1) if has_usage else None,
    }


def _rate(results: list[CaseResult]) -> dict[str, Any]:
    k, n = sum(r.passed for r in results), len(results)
    lo, hi = wilson(k, n)
    return {"passed": k, "n": n, "rate": k / n if n else math.nan, "ci": (lo, hi)}


def paired_report(
    a: SuiteResult, b: SuiteResult, *, n_boot: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """Statistics for "is B better than A?", per suite and overall.

    Results are paired by (case, repeat); with ``--seed`` the same repeat of both
    runs used the same sampling seed. Only paired results are compared (when there
    are any), so both runs are measured on the same items. Per suite: each run's
    pass rate with a Wilson 95% CI, the paired difference B-A with a case-level
    bootstrap 95% CI, the discordant counts (A only / B only passed) and an exact
    McNemar p-value. McNemar treats repeats as independent pairs, which overstates
    the evidence when repeats of a case agree; trust the bootstrap CI first."""
    ka = {(r.case, r.repeat): r for r in a.results}
    kb = {(r.case, r.repeat): r for r in b.results}
    keys = [k for k in ka if k in kb]
    pool_a = [ka[k] for k in keys] if keys else a.results
    pool_b = [kb[k] for k in keys] if keys else b.results
    suites = sorted({r.suite for r in pool_a + pool_b}, key=lambda s: (s != DEV_SUITE, s))
    names = [*suites, "all"] if len(suites) > 1 else suites
    if DEV_SUITE in suites and len(suites) > 2:
        # Benchmarks only: the dev cases were written while building the harness.
        names.insert(-1, HELD_OUT)
    warnings = []
    for run, table in (("A", ka), ("B", kb)):
        source = a if run == "A" else b
        if len(table) < len(source.results):
            warnings.append(
                f"run {run} has {len(source.results) - len(table)} duplicate (case, repeat) "
                "results; only the last of each is compared"
            )

    def revisions(run: SuiteResult) -> dict[str, Any]:
        return {
            str(m.get("spec", "")).split(":")[0]: m.get("revision")
            for m in run.settings.get("bench", [])
        }

    revs_a, revs_b = revisions(a), revisions(b)
    if changed := sorted(k for k in revs_a.keys() & revs_b.keys() if revs_a[k] != revs_b[k]):
        warnings.append(f"benchmark revisions differ: {', '.join(map(str, changed))}")
    if not keys:
        warnings.append("no results pair up (different cases or repeats): comparing unpaired")
    elif unpaired := (len(ka) + len(kb) - 2 * len(keys)):
        warnings.append(f"{unpaired} results have no partner and are left out")
    if any(ka[k].seed != kb[k].seed for k in keys):
        warnings.append("paired results used different sampling seeds")
    bench_a = [m.get("spec") for m in a.settings.get("bench", [])]
    bench_b = [m.get("spec") for m in b.settings.get("bench", [])]
    if bench_a != bench_b:
        warnings.append(f"different benchmark samples: {bench_a} vs {bench_b}")

    def in_suite(r: CaseResult, suite: str) -> bool:
        if suite == HELD_OUT:
            return r.suite != DEV_SUITE
        return suite == "all" or r.suite == suite

    rows = []
    for suite in names:
        pairs = [(ka[k], kb[k]) for k in keys if in_suite(ka[k], suite)]
        diffs: dict[str, list[float]] = {}
        for ra, rb in pairs:
            diffs.setdefault(ra.case, []).append(float(rb.passed) - float(ra.passed))
        only_a = sum(ra.passed and not rb.passed for ra, rb in pairs)
        only_b = sum(rb.passed and not ra.passed for ra, rb in pairs)
        n_pairs = len(pairs)
        rows.append(
            {
                "suite": suite,
                "a": _rate([r for r in pool_a if in_suite(r, suite)]),
                "b": _rate([r for r in pool_b if in_suite(r, suite)]),
                "pairs": n_pairs,
                "cases": len(diffs),
                "diff": (only_b - only_a) / n_pairs if n_pairs else math.nan,
                "diff_ci": bootstrap_diff_ci(diffs, n_boot=n_boot, seed=seed),
                "only_a": only_a,
                "only_b": only_b,
                "p_mcnemar": mcnemar_exact(only_a, only_b),
            }
        )
    eff = {
        tag: {suite: efficiency([r for r in pool if in_suite(r, suite)]) for suite in names}
        for tag, pool in (("a", pool_a), ("b", pool_b))
    }
    return {"suites": rows, "efficiency": eff, "warnings": warnings}


def revision_effect(results: list[CaseResult]) -> dict[str, int] | None:
    """What verification changed: of the revised answers, how many drafts failed and
    were fixed, passed and were broken, or stayed the same. None without revisions."""
    revised = [r for r in results if r.draft_passed is not None]
    if not revised:
        return None
    fixed = sum(r.passed and not r.draft_passed for r in revised)
    broke = sum(r.draft_passed and not r.passed for r in revised)
    return {
        "revised": len(revised),
        "fixed": fixed,
        "broke": broke,
        "same": len(revised) - fixed - broke,
        "passed": sum(r.passed for r in results),
        "passed_without": sum(r.passed for r in results) - fixed + broke,
        "n": len(results),
    }


def vote_effect(results: list[CaseResult]) -> dict[str, Any] | None:
    """Voting against its own samples: pass rate of the voted answers, of sample 0 alone
    (the same as an unvoted run with this seed), the mean over samples and the oracle
    (any sample passed). None for unvoted results."""
    voted = [r for r in results if r.votes]
    if not voted:
        return None
    n = len(voted)
    return {
        "n": n,
        "samples": len(voted[0].votes or []),
        "voted": sum(r.passed for r in voted) / n,
        "first": sum(bool(r.votes and r.votes[0]) for r in voted) / n,
        "mean": sum(sum(r.votes or []) / len(r.votes or [1]) for r in voted) / n,
        "oracle": sum(any(r.votes or []) for r in voted) / n,
        "unanimous": sum((r.vote_share or 0) == 1 for r in voted) / n,
    }
