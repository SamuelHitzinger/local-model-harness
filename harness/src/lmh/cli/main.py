"""``lmh`` command line."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from lmh.app import Harness
from lmh.cli.render import EventRenderer
from lmh.config import load_config
from lmh.protocol.events import TurnComplete
from lmh.protocol.messages import Conversation, Message

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Local Model Harness")
runner_app = typer.Typer(no_args_is_help=True, help="Control an lmh-runner (GPU box).")
app.add_typer(runner_app, name="runner")
console = Console()

ConfigOpt = Annotated[Path | None, typer.Option("--config", "-c", help="Path to lmh.toml")]
ModelOpt = Annotated[str | None, typer.Option("--model", "-m", help="Model profile name")]


def _harness(config: Path | None) -> Harness:
    cfg = load_config(config)
    logging.basicConfig(level=cfg.harness.log_level.upper())
    return Harness(cfg)


async def _cli_approve(tool: str, args: dict[str, Any]) -> bool:
    console.print(f"\n[bold yellow]Approve {escape(tool)}?[/]")
    console.print(escape(json.dumps(args, indent=2, ensure_ascii=False)[:2000]))
    answer = await asyncio.to_thread(console.input, "[yellow]run it? [y/N] [/]")
    return answer.strip().lower() in ("y", "yes")


# -- chat ----------------------------------------------------------------------

HELP = """[bold]Commands[/]
  /model NAME     switch model          /models   list models
  /tools          list tools            /notools  toggle tools on/off
  /think on|off   hybrid thinking       /reasoning  toggle showing reasoning
  /system TEXT    set system prompt     /reset    clear conversation
  /save FILE      save conversation     /load FILE  load conversation
  /verbose        toggle verbose        /exit     quit"""


@app.command()
def chat(
    config: ConfigOpt = None,
    model: ModelOpt = None,
    no_tools: Annotated[bool, typer.Option("--no-tools")] = False,
    hide_reasoning: Annotated[bool, typer.Option("--hide-reasoning")] = False,
) -> None:
    """Interactive chat with tools and streamed reasoning."""
    asyncio.run(_chat(config, model, not no_tools, not hide_reasoning))


async def _chat(config: Path | None, model: str | None, use_tools: bool, show_reasoning: bool):
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import FileHistory

    async with _harness(config) as h:
        model = model or h.default_model()
        conv = Conversation()
        renderer = EventRenderer(console, show_reasoning=show_reasoning)
        system: str | None = None
        hist = Path(h.config.harness.data_dir).expanduser() / "chat_history"
        hist.parent.mkdir(parents=True, exist_ok=True)
        session: PromptSession[str] = PromptSession(history=FileHistory(str(hist)))
        console.print(
            f"[bold]lmh[/] · model [cyan]{model}[/] · {len(h.tools)} tools · /help for commands"
        )
        while True:
            try:
                line = (await session.prompt_async("› ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line.startswith("/"):
                cmd, _, arg = line[1:].partition(" ")
                arg = arg.strip()
                if cmd in ("exit", "quit", "q"):
                    break
                elif cmd == "help":
                    console.print(HELP)
                elif cmd == "reset":
                    conv = Conversation()
                    console.print("[dim]conversation cleared[/]")
                elif cmd == "model":
                    try:
                        h.profile(arg)
                        model = arg
                        console.print(f"[dim]model → {model}[/]")
                    except LookupError as e:
                        console.print(f"[red]{e}[/]")
                elif cmd == "models":
                    _print_models(h)
                elif cmd == "tools":
                    _print_tools(h)
                elif cmd == "notools":
                    use_tools = not use_tools
                    console.print(f"[dim]tools {'on' if use_tools else 'off'}[/]")
                elif cmd == "think":
                    h.profile(model).thinking = arg != "off"
                    console.print(f"[dim]thinking {'on' if arg != 'off' else 'off'}[/]")
                elif cmd == "reasoning":
                    renderer.show_reasoning = not renderer.show_reasoning
                elif cmd == "verbose":
                    renderer.verbose = not renderer.verbose
                elif cmd == "system":
                    system = arg or None
                    console.print("[dim]system prompt set[/]")
                elif cmd == "save":
                    Path(arg).write_text(conv.model_dump_json(indent=2))
                    console.print(f"[dim]saved to {arg}[/]")
                elif cmd == "load":
                    conv = Conversation.model_validate_json(Path(arg).read_text())
                    console.print(f"[dim]loaded {len(conv.messages)} messages[/]")
                else:
                    console.print(f"[red]unknown command /{cmd}[/]")
                continue

            conv.add(Message.user(line))
            agent = h.agent(model, approve=_cli_approve, system_prompt=system, source="cli-chat")
            try:
                async for ev in agent.run(conv.messages, use_tools=use_tools):
                    renderer.handle(ev)
                    if isinstance(ev, TurnComplete):
                        if ev.user_message is not None:  # as the model saw it (cache-friendly)
                            conv.messages[-1] = ev.user_message
                        conv.extend(ev.new_messages)
            except KeyboardInterrupt:
                console.print("\n[dim]interrupted[/]")
            console.print()


# -- one-shot -----------------------------------------------------------------


@app.command()
def ask(
    prompt: Annotated[str, typer.Argument(help="The question / task")],
    config: ConfigOpt = None,
    model: ModelOpt = None,
    no_tools: Annotated[bool, typer.Option("--no-tools")] = False,
    json_events: Annotated[bool, typer.Option("--json", help="Print raw events as JSONL")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
    verify: Annotated[
        str | None, typer.Option(help="Check the answer before returning: off/auto/always")
    ] = None,
    plan: Annotated[bool | None, typer.Option("--plan/--no-plan", help="Planning tool")] = None,
) -> None:
    """Ask a single question (agent loop with tools) and print the answer."""
    overrides = {"verify": verify, "plan": plan}

    async def run() -> None:
        async with _harness(config) as h:
            agent = h.agent(model, approve=_cli_approve, source="cli-ask", **overrides)
            renderer = EventRenderer(console, verbose=verbose)
            async for ev in agent.run([Message.user(prompt)], use_tools=not no_tools):
                if json_events:
                    print(ev.model_dump_json(), flush=True)
                else:
                    renderer.handle(ev)
            if not json_events:
                console.print()

    asyncio.run(run())


# -- info ---------------------------------------------------------------------


def _print_models(h: Harness) -> None:
    t = Table("name", "provider", "model id", "preset", "tools", "ctx")
    for p in h.profiles.values():
        t.add_row(p.name, p.provider, p.model, p.preset or "", p.tool_mode, str(p.context_window))
    console.print(t)
    for name, err in h.discovery_errors.items():
        console.print(f"[yellow]provider {name}: {escape(err)}[/]")


def _print_tools(h: Harness) -> None:
    t = Table("tool", "description", "approval")
    for tool in h.tools:
        t.add_row(
            tool.name, tool.description.split("\n")[0][:90], "yes" if tool.requires_approval else ""
        )
    console.print(t)
    for name, err in h.mcp.errors.items():
        console.print(f"[yellow]mcp {name}: {escape(err)}[/]")


@app.command()
def models(config: ConfigOpt = None) -> None:
    """List model profiles (configured + discovered)."""

    async def run() -> None:
        async with _harness(config) as h:
            _print_models(h)

    asyncio.run(run())


@app.command()
def tools(config: ConfigOpt = None) -> None:
    """List enabled tools."""

    async def run() -> None:
        async with _harness(config) as h:
            _print_tools(h)

    asyncio.run(run())


@app.command()
def serve(
    config: ConfigOpt = None,
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Run the harness HTTP API (OpenAI-compatible)."""
    import uvicorn

    from lmh.server import create_app

    h = _harness(config)
    s = h.config.server
    uvicorn.run(create_app(h), host=host or s.host, port=port or s.port)


@app.command()
def doctor(config: ConfigOpt = None, model: ModelOpt = None) -> None:
    """Check providers, models and tool calling end to end."""

    async def run() -> None:
        cfg = load_config(config)
        console.print(f"config: {cfg.source or '(none: using env defaults)'}")
        async with Harness(cfg) as h:
            for name in h.providers:
                err = h.discovery_errors.get(name)
                mark = f"[red]✗ {escape(err)}[/]" if err else "[green]✓[/]"
                console.print(f"provider {name} ({cfg.providers[name].base_url}): {mark}")
            if not h.profiles:
                console.print("[red]no models available[/]")
                return
            name = model or h.default_model()
            console.print(f"testing model [cyan]{name}[/] …")
            agent = h.agent(name, tools=["calculator"], max_steps=6)
            used_tool = False
            answer = ""
            steps = 0
            async for ev in agent.run(
                [
                    Message.user(
                        "Use the calculator tool to compute 1234 * 5678, then state the result."
                    )
                ]
            ):
                if ev.type == "tool_start":
                    used_tool = True
                if isinstance(ev, TurnComplete):
                    answer, steps = ev.message.content, ev.steps
                if ev.type == "error":
                    console.print(f"[red]✗ {escape(ev.message)}[/]")
                    return
            strategy = h.client(name).tool_strategy
            ok = "7006652" in answer.replace(",", "").replace("'", "")
            console.print(
                f"tool call: {'[green]✓' if used_tool else '[red]✗'}[/] (strategy: {strategy})"
            )
            console.print(
                f"answer correct: {'[green]✓' if ok else '[yellow]?'}[/] after {steps} steps: "
                f"{escape(answer[:200]) or '(empty answer)'}"
            )

    asyncio.run(run())


eval_app = typer.Typer(
    no_args_is_help=True, help="Agent eval suite (run, compare, list, benchmarks)."
)
app.add_typer(eval_app, name="eval")


def _parse_sets(items: list[str] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """--set key=value -> (profile updates, agent overrides). Dotted keys nest;
    agent.* keys go to the agent config. Values are JSON when they parse."""
    profile: dict[str, Any] = {}
    agent: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected key=value, got {item!r}")
        try:
            value: Any = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        parts = key.strip().split(".")
        if parts[0] == "agent":
            agent[".".join(parts[1:])] = value
            continue
        node = profile
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return profile, agent


def _evals_dir(h: Harness) -> Path:
    return Path(h.config.harness.data_dir).expanduser() / "evals"


def _data_dir(config: Path | None) -> Path:
    return Path(load_config(config).harness.data_dir).expanduser()


def _load_benches(
    specs: list[str], data_dir: Path, sample_seed: int, *, full: bool = False
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Cases + metadata for ``--bench`` specs (``full``: every item, for regrading)."""
    from lmh.evals.bench import BenchError, BenchSpec, load_bench

    cases: list[Any] = []
    metas: list[dict[str, Any]] = []
    for text in specs:
        try:
            spec = BenchSpec.parse(text)
            if full:
                spec.n = None
            loaded = load_bench(spec, data_dir, sample_seed=sample_seed)
        except BenchError as e:
            console.print(f"[red]{escape(str(e))}[/]")
            raise typer.Exit(1) from e
        cases += loaded.cases
        metas.append(loaded.meta)
    # Overlapping specs (e.g. "bfcl" and "bfcl.simple") must not run a case twice.
    unique = list({c.name: c for c in cases}.values())
    if len(unique) < len(cases):
        console.print(f"[dim]{len(cases) - len(unique)} duplicate benchmark cases dropped[/]")
    return unique, metas


def _pct(x: float) -> str:
    return "-" if x != x else f"{100 * x:.1f}%"  # NaN -> "-"


def _ci(lo: float, hi: float, signed: bool = False) -> str:
    if lo != lo:
        return ""
    f = "{:+.1f}" if signed else "{:.1f}"
    return f"[{f.format(100 * lo)}, {f.format(100 * hi)}]"


def _num(x: Any, fmt: str = "{:.0f}") -> str:
    return "-" if x is None else fmt.format(x)


def _print_suites(suite: Any) -> None:
    from lmh.evals import wilson

    t = Table("suite", "passed", "rate", "95% CI (Wilson)")
    for name, (p, n) in suite.by_suite().items():
        lo, hi = wilson(p, n)
        t.add_row(name, f"{p}/{n}", _pct(p / n), _ci(lo, hi))
    console.print(t)


def _print_efficiency(rows: list[tuple[str, dict[str, Any]]]) -> None:
    t = Table("run", "n", "median s", "p95 s", "tokens/case", "completion/case", "cache hit",
              "requests/case")  # fmt: skip
    for name, e in rows:
        if not e.get("n"):
            continue
        t.add_row(
            name, str(e["n"]), f"{e['median_s']:.1f}", f"{e['p95_s']:.1f}", _num(e["tokens"]),
            _num(e["completion_tokens"]),
            "-" if e["cache_hit"] is None else _pct(e["cache_hit"]), _num(e["requests"], "{:.1f}"),
        )  # fmt: skip
    console.print(t)


def _print_revisions(results: list[Any], name: str = "") -> None:
    from lmh.evals import revision_effect, vote_effect

    if v := vote_effect(results):
        console.print(
            f"{name + ': ' if name else ''}vote of {v['samples']} on {v['n']} cases: voted {_pct(v['voted'])}, first sample "
            f"{_pct(v['first'])}, sample mean {_pct(v['mean'])}, any sample {_pct(v['oracle'])}, "
            f"unanimous {_pct(v['unanimous'])}"
        )

    if eff := revision_effect(results):
        n = eff["n"]
        console.print(
            f"{name + ': ' if name else ''}verify revised {eff['revised']} answers: {eff['fixed']} fixed, "
            f"{eff['broke']} broken, {eff['same']} same -> "
            f"{eff['passed']}/{n} ({_pct(eff['passed'] / n)}) vs "
            f"{eff['passed_without']}/{n} ({_pct(eff['passed_without'] / n)}) without revising"
        )


@eval_app.command("run")
def eval_run(
    config: ConfigOpt = None,
    model: ModelOpt = None,
    only: Annotated[list[str] | None, typer.Option("--case", help="Only these cases")] = None,
    category: Annotated[
        list[str] | None, typer.Option("--category", "-k", help="Only these categories")
    ] = None,
    bench: Annotated[
        list[str] | None,
        typer.Option(
            "--bench",
            "-b",
            help="Held-out benchmark sample: name[.subset,...][:n], e.g. gsm8k:50, "
            "mgsm.de:20, ifeval:50, bfcl:60 (see `lmh eval bench`)",
        ),
    ] = None,
    dev: Annotated[
        bool | None,
        typer.Option(
            "--dev/--no-dev", help="Include our own cases (default: only without --bench)"
        ),
    ] = None,
    sets: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Override for this run: profile fields (tool_mode=prompted, "
            "sampling.temperature=0.3, grammar=false) or agent.* (agent.verify=auto)",
        ),
    ] = None,
    repeat: Annotated[int, typer.Option(help="Run every case N times")] = 1,
    seed: Annotated[
        int,
        typer.Option(help="Sampling seed of repeat 0; repeat r uses seed+r. -1: server picks"),
    ] = 0,
    sample_seed: Annotated[
        int, typer.Option(help="Which benchmark items are drawn; keep it fixed across runs")
    ] = 0,
    shuffle: Annotated[
        bool, typer.Option("--shuffle/--no-shuffle", help="Seeded case order per repeat")
    ] = True,
    label: Annotated[str, typer.Option(help="Name for the saved result")] = "",
    save: Annotated[bool, typer.Option("--save/--no-save")] = True,
    timeout: Annotated[float, typer.Option(help="Seconds per case before giving up")] = 300,
    concurrency: Annotated[
        int,
        typer.Option(
            "--concurrency",
            "-j",
            help="Cases run at once (match the server's parallel slots, e.g. llama-server -np)",
        ),
    ] = 1,
    vote: Annotated[
        int,
        typer.Option(help="Sample each case N times and keep the majority answer"),
    ] = 1,
) -> None:
    """Run the eval suite (own dev cases and/or benchmark samples) and save the result."""
    from lmh.evals import CASES, run_suite

    pool: list[Any] = list(CASES) if (dev if dev is not None else not bench) else []
    bench_meta: list[dict[str, Any]] = []
    if bench:
        bench_cases, bench_meta = _load_benches(bench, _data_dir(config), sample_seed)
        pool += bench_cases
        for m in bench_meta:
            skipped = f", {m['skipped']} unsupported left out" if m["skipped"] else ""
            console.print(
                f"[dim]{m['spec']}: {m['items']} of {m['available']} items{skipped} "
                f"(sample seed {sample_seed}, {m['license']})[/]"
            )
    cases = [
        c for c in pool
        if (not only or c.name in only) and (not category or c.category in category)
    ]  # fmt: skip
    if not cases:
        console.print("[red]no matching cases[/]")
        raise typer.Exit(1)
    profile_updates, agent_overrides = _parse_sets(sets)
    run_seed = None if seed < 0 else seed

    async def run() -> None:
        async with _harness(config) as h:
            name = model or h.default_model()
            if profile_updates:
                h.override_profile(name, profile_updates)
            console.print(
                f"[bold]eval[/] {name} · {len(cases)} cases × {repeat}"
                + (f" · seed {run_seed}" if run_seed is not None else "")
                + (f" · {escape(' '.join(sets or []))}" if sets else "")
            )

            def show(r) -> None:
                mark = "[green]pass[/]" if r.passed else "[red]FAIL[/]"
                why = "" if r.passed else f" [dim]({escape(', '.join(r.failed_checks))})[/]"
                tools = ",".join(r.tools) or "-"
                answer = escape((r.error or r.answer)[:70].replace("\n", " "))
                console.print(
                    f"{mark} {r.category:<12} {r.case:<22} {r.seconds:5.1f}s "
                    f"[dim]{escape(tools[:40])}[/]{why}\n      [dim]{answer}[/]"
                )

            suite = await run_suite(
                h,
                name,
                cases,
                label=label,
                repeat=repeat,
                seed=run_seed,
                shuffle=shuffle,
                extra_settings={"bench": bench_meta, "sample_seed": sample_seed},
                on_result=show,
                timeout=timeout,
                concurrency=concurrency,
                case_vote=vote,
                **agent_overrides,
            )
            t = Table("category", "passed")
            for cat, (p, n) in suite.by_category().items():
                t.add_row(cat, f"{p}/{n}")
            console.print(t)
            _print_suites(suite)
            from lmh.evals import efficiency

            _print_efficiency([(name, efficiency(suite.results))])
            _print_revisions(suite.results)
            total_s = sum(r.seconds for r in suite.results)
            console.print(
                f"[bold]{name}: {suite.passed}/{len(suite.results)} passed[/] in {total_s:.0f}s"
            )
            if save:
                path = suite.save(_evals_dir(h))
                console.print(f"[dim]saved {path}[/]")

    asyncio.run(run())


@eval_app.command("list")
def eval_list(config: ConfigOpt = None, limit: int = 20) -> None:
    """Saved eval results, newest first."""
    from lmh.evals import SuiteResult

    d = _data_dir(config) / "evals"
    files = sorted(d.glob("*.json"), reverse=True)[:limit] if d.is_dir() else []
    t = Table("file", "model", "label", "passed", "suites", "time")
    for f in files:
        s = SuiteResult.load(f)
        secs = sum(r.seconds for r in s.results)
        suites = " · ".join(f"{k} {p}/{n}" for k, (p, n) in s.by_suite().items())
        t.add_row(f.name, s.model, s.label, f"{s.passed}/{len(s.results)}", suites, f"{secs:.0f}s")
    console.print(t)


def _fraction(status: str) -> float:
    p, _, n = status.partition("/")
    return int(p) / int(n) if n else -1.0


@eval_app.command("compare")
def eval_compare(
    a: Annotated[Path, typer.Argument(help="Result file (or name in the evals dir)")],
    b: Annotated[Path, typer.Argument(help="Result file to compare against")],
    config: ConfigOpt = None,
    changed: Annotated[bool, typer.Option(help="Only cases whose result differs")] = False,
    cases: Annotated[
        bool, typer.Option("--cases/--no-cases", help="Show the per-case table")
    ] = True,
) -> None:
    """Compare two saved eval results: per case, and per suite with paired statistics
    (Wilson CIs, bootstrap CI of the difference, McNemar) and efficiency."""
    from lmh.evals import SuiteResult, compare, paired_report

    d = _data_dir(config) / "evals"
    sa, sb = (SuiteResult.load(p if p.exists() else d / p) for p in (a, b))
    name_a, name_b = sa.label or sa.model or "A", sb.label or sb.model or "B"
    if cases:
        t = Table("case", "category", name_a, name_b)
        for name, cat, pa, pb in compare(sa, sb):
            if changed and pa == pb:
                continue
            fa, fb = _fraction(pa), _fraction(pb)
            style = "" if fa == fb else ("green" if fb > fa else "red")
            t.add_row(name, cat, pa, f"[{style}]{pb}[/]" if style else pb)
        console.print(t)

    report = paired_report(sa, sb)
    t = Table("suite", "pairs", f"A {name_a}", f"B {name_b}", "B−A [95% CI]",
              "A only / B only", "McNemar p", title="paired by (case, repeat)")  # fmt: skip
    for row in report["suites"]:
        ra, rb = row["a"], row["b"]
        diff = row["diff"]
        style = ""
        lo, hi = row["diff_ci"]
        if lo == lo and (lo > 0 or hi < 0):
            style = "green" if lo > 0 else "red"
        delta = f"{100 * diff:+.1f} {_ci(lo, hi, signed=True)}" if diff == diff else "-"
        t.add_row(
            f"[bold]{row['suite']}[/]" if row["suite"] == "all" else row["suite"],
            f"{row['pairs']} ({row['cases']} cases)",
            f"{_pct(ra['rate'])} {_ci(*ra['ci'])}",
            f"{_pct(rb['rate'])} {_ci(*rb['ci'])}",
            f"[{style}]{delta}[/]" if style else delta,
            f"{row['only_a']} / {row['only_b']}",
            f"{row['p_mcnemar']:.3g}",
        )
    console.print(t)
    eff = report["efficiency"]
    rows = []
    for suite in eff["a"]:
        rows += [(f"{suite} A", eff["a"][suite]), (f"{suite} B", eff["b"][suite])]
    _print_efficiency(rows)
    for run_name, run in ((name_a, sa), (name_b, sb)):
        _print_revisions(run.results, run_name)
    for w in report["warnings"]:
        console.print(f"[yellow]note: {escape(w)}[/]")
    if any(r["suite"] == "dev" for r in report["suites"]) and len(report["suites"]) > 2:
        console.print("[dim]dev = our own (tuned-on) cases; judge generalisation on the rest.[/]")


@eval_app.command("regrade")
def eval_regrade(
    files: Annotated[list[Path], typer.Argument(help="Result files (or names in the evals dir)")],
    config: ConfigOpt = None,
) -> None:
    """Re-apply the current checks to saved results (after fixing a check)."""
    from lmh.evals import CASES, SuiteResult, regrade

    data_dir = _data_dir(config)
    d = data_dir / "evals"
    for f in files:
        path = f if f.exists() else d / f
        suite = SuiteResult.load(path)
        specs = [m["spec"] for m in suite.settings.get("bench", []) if m.get("spec")]
        bench_cases = (
            _load_benches(specs, data_dir, suite.settings.get("sample_seed", 0), full=True)[0]
            if specs
            else []
        )
        n = regrade(suite, [*CASES, *bench_cases])
        data = json.loads(path.read_text())
        updated = suite.to_json()
        updated["settings"] = data.get("settings", {})
        path.write_text(json.dumps(updated, indent=2, ensure_ascii=False, default=str))
        console.print(f"{path.name}: {n} changed, now {suite.passed}/{len(suite.results)}")


@eval_app.command("cases")
def eval_cases(
    config: ConfigOpt = None,
    bench: Annotated[
        list[str] | None, typer.Option("--bench", "-b", help="List a benchmark sample instead")
    ] = None,
    sample_seed: Annotated[int, typer.Option(help="Benchmark sampling seed")] = 0,
) -> None:
    """List the eval cases (own dev cases, or a benchmark sample)."""
    from lmh.evals import CASES

    cases = _load_benches(bench, _data_dir(config), sample_seed)[0] if bench else CASES
    t = Table("case", "category", "prompt")
    for c in cases:
        t.add_row(c.name, c.category, escape(c.prompt[:90].replace("\n", " ")))
    console.print(t)


@eval_app.command("bench")
def eval_bench(
    config: ConfigOpt = None,
    fetch: Annotated[
        bool, typer.Option("--fetch", help="Download (and verify) every benchmark now")
    ] = False,
) -> None:
    """Available public benchmarks, pinned revisions and cache status."""
    from lmh.evals.bench import BENCHMARKS, BenchError, bench_status, load_bench

    data_dir = _data_dir(config)
    if fetch:
        for name in BENCHMARKS:
            try:
                load_bench(name, data_dir)
                console.print(f"[green]✓[/] {name}")
            except BenchError as e:
                console.print(f"[red]✗ {name}: {escape(str(e))}[/]")
    t = Table("benchmark", "subsets", "items", "source @ revision", "license", "cached", "grading")
    for s in bench_status(data_dir):
        items = "-" if s["items"] is None else str(s["items"])
        if s["skipped"]:
            items += f" (+{s['skipped']} unsupported)"
        t.add_row(
            s["name"], ",".join(s["subsets"]) or "-", items,
            f"{s['dataset']} @ {s['revision'][:8]}", s["license"],
            "[green]yes[/]" if s["cached"] else "no", s["summary"],
        )  # fmt: skip
    console.print(t)
    console.print(f"[dim]cache: {data_dir / 'bench'} · use: lmh eval run --bench gsm8k:50[/]")


# -- runner control ---------------------------------------------------------------


def _runner_client(config: Path | None, provider: str | None) -> httpx.Client:
    cfg = load_config(config)
    name = provider or next(iter(cfg.providers))
    pc = cfg.providers[name]
    base = pc.base_url.rstrip("/").removesuffix("/v1")
    key = pc.resolved_api_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.Client(base_url=base, headers=headers, timeout=900)


ProviderOpt = Annotated[str | None, typer.Option("--provider", "-p", help="Provider name")]


@runner_app.command("status")
def runner_status(config: ConfigOpt = None, provider: ProviderOpt = None) -> None:
    """GPU usage and loaded models."""
    with _runner_client(config, provider) as c:
        data = c.get("/runner/status").raise_for_status().json()
    for g in data["gpus"]:
        console.print(
            f"[bold]{g['name']}[/]  VRAM {g['memory_used_mib']:.0f}/{g['memory_total_mib']:.0f} MiB  "
            f"util {g['utilization_pct']:.0f}%  {g['temperature_c']:.0f}°C"
        )
    for m in data["loaded"] or [{"name": "(none loaded)"}]:
        extra = f"  pid {m['pid']} up {m['uptime_s']}s idle {m['idle_s']}s" if "pid" in m else ""
        console.print(f"  • {m['name']}{extra}")


@runner_app.command("models")
def runner_models(config: ConfigOpt = None, provider: ProviderOpt = None) -> None:
    """Models the runner can serve."""
    with _runner_client(config, provider) as c:
        data = c.get("/runner/models").raise_for_status().json()
    t = Table("name", "loaded", "ctx", "path / repo")
    for m in data:
        if m.get("hidden"):
            continue
        t.add_row(
            m["name"],
            "●" if m["loaded"] else "",
            str(m["ctx"]),
            m.get("path") or m.get("hf_repo") or "",
        )
    console.print(t)


@runner_app.command("load")
def runner_load(name: str, config: ConfigOpt = None, provider: ProviderOpt = None) -> None:
    """Load a model into VRAM (evicts others if needed)."""
    with _runner_client(config, provider) as c:
        console.print(c.post(f"/runner/models/{name}/load").raise_for_status().json())


@runner_app.command("unload")
def runner_unload(name: str, config: ConfigOpt = None, provider: ProviderOpt = None) -> None:
    """Unload a model."""
    with _runner_client(config, provider) as c:
        console.print(c.post(f"/runner/models/{name}/unload").raise_for_status().json())


@runner_app.command("set")
def runner_set(
    name: str,
    fields: Annotated[
        list[str], typer.Argument(help="key=value (JSON values), e.g. ctx=65536 args='[\"-sp\"]'")
    ],
    config: ConfigOpt = None,
    provider: ProviderOpt = None,
) -> None:
    """Change a model's runner settings (persisted on the runner; reloads if loaded)."""
    body: dict[str, Any] = {}
    for item in fields:
        key, _, raw = item.partition("=")
        try:
            body[key] = json.loads(raw)
        except json.JSONDecodeError:
            body[key] = raw
    with _runner_client(config, provider) as c:
        r = c.patch(f"/runner/models/{name}", json=body)
        if r.status_code >= 400:
            console.print(f"[red]{r.status_code}: {escape(r.text)}[/]")
            raise typer.Exit(1)
        console.print(r.json())


@runner_app.command("logs")
def runner_logs(
    name: str, lines: int = 80, config: ConfigOpt = None, provider: ProviderOpt = None
) -> None:
    """Tail a model's llama-server log."""
    with _runner_client(config, provider) as c:
        console.print(escape(c.get(f"/runner/models/{name}/logs", params={"lines": lines}).text))


@runner_app.command("pull")
def runner_pull(
    repo: str, filename: str, config: ConfigOpt = None, provider: ProviderOpt = None
) -> None:
    """Download a GGUF from Hugging Face onto the runner (e.g. Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf)."""
    with _runner_client(config, provider) as c:
        console.print(
            c.post("/runner/pull", json={"repo": repo, "filename": filename})
            .raise_for_status()
            .json()
        )


if __name__ == "__main__":
    app()
