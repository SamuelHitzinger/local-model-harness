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
            agent = h.agent(model, approve=_cli_approve, system_prompt=system)
            try:
                async for ev in agent.run(conv.messages, use_tools=use_tools):
                    renderer.handle(ev)
                    if isinstance(ev, TurnComplete):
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
) -> None:
    """Ask a single question (agent loop with tools) and print the answer."""

    async def run() -> None:
        async with _harness(config) as h:
            agent = h.agent(model, approve=_cli_approve)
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


@app.command("eval")
def eval_(
    config: ConfigOpt = None,
    model: ModelOpt = None,
    only: Annotated[list[str] | None, typer.Option("--case", help="Run only these cases")] = None,
) -> None:
    """Run the agent eval suite against a model (tool use, correctness, speed)."""
    from lmh.evals import CASES, run_case

    async def run() -> None:
        async with _harness(config) as h:
            name = model or h.default_model()
            t = Table("case", "result", "tools called", "steps", "time", "answer")
            passed = total = 0
            for case in CASES:
                if only and case.name not in only:
                    continue
                r = await run_case(h, name, case)
                results = [(label, not r.error and check(r)) for label, check in case.checks]
                ok = all(v for _, v in results)
                passed += ok
                total += 1
                detail = (
                    "[green]pass[/]"
                    if ok
                    else "[red]fail[/]: " + ", ".join(label for label, v in results if not v)
                )
                t.add_row(
                    case.name, detail, ",".join(r.tools_called) or "-", str(r.steps),
                    f"{r.seconds:.1f}s", escape((r.error or r.answer)[:60].replace("\n", " ")),
                )  # fmt: skip
            console.print(t)
            console.print(f"[bold]{name}: {passed}/{total} passed[/]")

    asyncio.run(run())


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
