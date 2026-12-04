"""Terminal rendering of agent events."""

from __future__ import annotations

import json

from rich.console import Console
from rich.markup import escape

from lmh.protocol.events import AgentEvent


class EventRenderer:
    def __init__(self, console: Console, *, show_reasoning: bool = True, verbose: bool = False):
        self.console = console
        self.show_reasoning = show_reasoning
        self.verbose = verbose
        self._mode: str | None = None  # "reasoning" | "text"

    def _switch(self, mode: str | None) -> None:
        if self._mode != mode and self._mode is not None:
            self.console.print()
        if mode == "reasoning" and self._mode != "reasoning":
            self.console.print("[dim italic]thinking…[/]")
        self._mode = mode

    def handle(self, ev: AgentEvent) -> None:
        c = self.console
        if ev.type == "reasoning":
            if self.show_reasoning:
                self._switch("reasoning")
                c.print(escape(ev.text), style="dim italic", end="", soft_wrap=True)
        elif ev.type == "text":
            self._switch("text")
            c.print(escape(ev.text), end="", soft_wrap=True, highlight=False)
        elif ev.type == "tool_start":
            self._switch(None)
            args = json.dumps(ev.call.arguments, ensure_ascii=False)
            if len(args) > 200 and not self.verbose:
                args = args[:200] + "…"
            c.print(f"[bold cyan]⚙ {escape(ev.call.name)}[/] [cyan]{escape(args)}[/]")
        elif ev.type == "tool_end":
            style = "red" if ev.is_error else "green"
            mark = "✗" if ev.is_error else "✓"
            out = ev.output if self.verbose else ev.output[:300].replace("\n", " ⏎ ")
            more = "" if self.verbose or len(ev.output) <= 300 else f" … ({len(ev.output)} chars)"
            c.print(
                f"  [{style}]{mark}[/] [dim]{ev.call.name} {ev.duration_s:.1f}s:[/] "
                f"[dim]{escape(out)}{more}[/]"
            )
        elif ev.type == "plan":
            self._switch(None)
            marks = {"done": "[green]✔[/]", "in_progress": "[yellow]▸[/]", "pending": "[dim]○[/]"}
            c.print("[bold magenta]plan[/]")
            for s in ev.steps:
                c.print(f"  {marks.get(s['status'], '○')} {escape(s['step'])}")
        elif ev.type == "memory":
            self._switch(None)
            c.print(f"[dim magenta]memory: {len(ev.items)} item(s) attached[/]")
            if self.verbose:
                for item in ev.items:
                    c.print(f"[dim]  - {escape(item[:200])}[/]")
        elif ev.type == "compacted":
            self._switch(None)
            how = "summarised" if ev.summary else "dropped"
            cached = " (cached summary)" if ev.cached else ""
            c.print(f"[dim magenta]context: {ev.dropped_messages} older messages {how}{cached}[/]")
        elif ev.type == "verify":
            self._switch(None)
            if ev.ok:
                c.print("[dim green]✔ answer checked[/]")
            else:
                c.print("[yellow]⟳ revising answer:[/]")
                for p in ev.problems:
                    c.print(f"[yellow]  - {escape(p)}[/]")
        elif ev.type == "error":
            self._switch(None)
            c.print(f"[bold red]error:[/] {escape(ev.message)}")
        elif ev.type == "turn_complete":
            self._switch(None)
            if self.verbose:
                u = ev.usage
                c.print(
                    f"[dim]steps={ev.steps} prompt={u.prompt_tokens} "
                    f"completion={u.completion_tokens}[/]"
                )
            self._mode = None
