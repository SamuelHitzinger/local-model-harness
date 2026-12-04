"""Agent loop.

One ``run`` = one user turn. The loop streams every event (reasoning, text,
tool calls, tool results, plan/memory/verification notices) so frontends can
render progress live, and finishes with ``TurnComplete`` carrying the messages
to append to the conversation.

Per step: compact the context if needed -> add ephemeral hints (recalled
memories, the current plan, the step-limit nudge) to the wire copy only ->
stream one model response -> run its tool calls. A final answer can be checked
by the verifier, which may send the model back for one more round.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, fields
from datetime import date
from typing import Any, Literal

from lmh.agent.context import ContextManager, SummaryCache, render_transcript
from lmh.agent.verify import REVISE_PROMPT, Verifier
from lmh.memory import MemoryStore
from lmh.models.client import ModelClient
from lmh.models.formatting import HARNESS
from lmh.models.profile import Sampling
from lmh.protocol.events import (
    AgentEvent,
    ContextCompacted,
    Done,
    ErrorEvent,
    MemoryRecalled,
    PlanUpdated,
    StepStart,
    ToolFinished,
    ToolStarted,
    TurnComplete,
    Usage,
    Verification,
)
from lmh.protocol.messages import Message, ToolCall
from lmh.providers.base import ProviderError
from lmh.tools.base import ToolContext
from lmh.tools.builtin.planning import render_plan, unfinished, update_plan
from lmh.tools.registry import ToolRegistry
from lmh.traces import TraceBuilder, TraceWriter

log = logging.getLogger(__name__)

BASE_PROMPT = """\
You are a capable assistant running on a local open model. Today is {today}.
- Keep answers concise and direct; think step by step when a problem needs it.
- Reply in the language of the user's message unless they ask for another one."""

TOOL_GUIDE = {
    None: (
        "- Use tools for anything that needs current information, exact computation, files "
        "or verification. Prefer looking things up over guessing, and cite the sources you "
        "relied on.\n"
        "- Only call a tool that does what the task needs. If none fits, answer without "
        "one (and say what you can't do).\n"
        "- Call tools directly, with at most one short sentence before a call. Don't state "
        "or guess a result before the tool has returned it.\n"
        "- Base your answer on the tool results and copy numbers, names and quotes from "
        "them exactly.\n"
        "- If a tool returns an error, read it, fix your call and try again (or choose "
        "another approach).\n"
        "- When you have enough information, stop calling tools and give the final answer. "
        "Check it against the question (format, length, language) before you send it."
    ),
    "research": (
        "- For factual questions that need the web, prefer research (it reads the pages for "
        "you and returns the relevant passages) over web_search + fetch_url."
    ),
    "update_plan": (
        "- For tasks with several steps, first call update_plan with a short plan, then work "
        "through it and mark steps done as you go. Don't plan simple one-step questions."
    ),
    "remember": (
        "- Use remember only when the user tells you a lasting fact about themselves or "
        "their preferences (or asks you to remember something); never to store task results."
    ),
}

STEP_LIMIT_NUDGE = (
    "[harness] Tool-call limit reached. Do not call any more tools. "
    "Give your best final answer now using the information gathered so far."
)
PLAN_REMINDER = "[harness] Your plan so far:\n{plan}\nContinue with the next unfinished step."
REPEATED_CALL = (
    "[harness] You already made this exact call in this turn; its result is above. "
    "Use it, or try something different."
)
CHURN_HINT = (
    "[harness] You have called {tool} {n} times in a row. If the task needs many similar "
    "steps, do them in one call{alt}, or answer with what you have."
)
MEMORY_BLOCK = (
    "[harness] Possibly relevant notes from memory (use them only if they help):\n{items}"
)

SUMMARY_SYSTEM = """\
You maintain a running summary of a conversation between a user and an AI assistant so \
the assistant can continue it after older messages are removed. Keep: the user's goals \
and preferences, facts and decisions, important tool results (numbers, names, URLs), and \
open questions. Be concise (at most ~250 words), use plain bullet points, no preamble."""

VerifyMode = Literal["off", "auto", "always"]


@dataclass
class AgentConfig:
    max_steps: int = 12
    parallel_tools: bool = True
    system_prompt: str | None = None
    # Use the built-in prompt when no system prompt is configured.
    default_system_prompt: bool = True
    # Extra instructions appended to the built-in prompt (per-model tuning).
    system_prompt_extra: str | None = None
    # Offer the update_plan tool and remind the model of its plan.
    plan: bool = True
    # Attach relevant memories / notes to the user's message.
    auto_memory: bool = True
    memory_k: int = 4
    # Summarise old turns instead of dropping them when the context is full.
    summarize: bool = True
    # Check final answers: auto = only when tools were used this turn.
    verify: VerifyMode = "off"
    verify_rounds: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any], base: AgentConfig | None = None) -> AgentConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown agent settings: {', '.join(sorted(unknown))}")
        current = {f.name: getattr(base or cls(), f.name) for f in fields(cls)}
        return cls(**{**current, **data})


class Agent:
    def __init__(
        self,
        client: ModelClient,
        tools: ToolRegistry,
        ctx: ToolContext,
        config: AgentConfig | None = None,
        *,
        memory: MemoryStore | None = None,
        summary_cache: SummaryCache | None = None,
        tracer: TraceWriter | None = None,
        trace_meta: dict[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.tools = tools
        self.ctx = ctx
        self.config = config or AgentConfig()
        self.memory = memory
        self.context = ContextManager(
            client.profile.context_window,
            summarize=self._summarize if self.config.summarize else None,
            cache=summary_cache,
        )
        self.verifier = Verifier(client)
        self.tracer = tracer
        self.trace_meta = trace_meta or {}
        self._usage = Usage()

    # -- prompt --------------------------------------------------------------

    def system_prompt(self, tool_names: list[str] | None = None) -> str | None:
        if self.config.system_prompt:
            return self.config.system_prompt
        if not self.config.default_system_prompt or self.client.profile.system_prompt:
            return self.config.system_prompt_extra
        parts = [BASE_PROMPT.format(today=date.today().isoformat())]
        if tool_names:
            parts.append(TOOL_GUIDE[None])
            parts += [
                TOOL_GUIDE[n] for n in ("research", "update_plan", "remember") if n in tool_names
            ]
        if self.config.system_prompt_extra:
            parts.append(self.config.system_prompt_extra)
        return "\n".join(parts)

    def tool_registry(self, use_tools: bool) -> ToolRegistry:
        if not use_tools or not len(self.tools):
            return ToolRegistry()
        if self.config.plan and "update_plan" not in self.tools:
            reg = self.tools.subset(list(self.tools.names()))
            reg.register(update_plan)
            return reg
        return self.tools

    # -- run -----------------------------------------------------------------

    async def run(
        self,
        history: list[Message],
        *,
        sampling: Sampling | None = None,
        use_tools: bool = True,
    ) -> AsyncIterator[AgentEvent]:
        """Run until the model answers without tool calls (or max_steps)."""
        if self.tracer is None:
            async for ev in self._run(history, sampling, use_tools):
                yield ev
            return
        trace = TraceBuilder(history, {**self._trace_meta(sampling), "use_tools": use_tools})
        try:
            async for ev in self._run(history, sampling, use_tools):
                trace.observe(ev)
                yield ev
        finally:
            self.tracer.write(trace.finish())

    def _trace_meta(self, sampling: Sampling | None) -> dict[str, Any]:
        p = self.client.profile
        return {
            **self.trace_meta,
            "model": p.name,
            "provider_model": p.model,
            "preset": p.preset,
            "tool_strategy": self.client.tool_strategy,
            "grammar": self.client.grammar_enabled,
            "sampling": p.sampling.merged(sampling).to_payload(),
            "agent": {f.name: getattr(self.config, f.name) for f in fields(self.config)},
        }

    async def _run(
        self, history: list[Message], sampling: Sampling | None, use_tools: bool
    ) -> AsyncIterator[AgentEvent]:
        cfg = self.config
        registry = self.tool_registry(use_tools)
        specs = registry.specs()
        system = self.system_prompt([s.name for s in specs])
        tools_overhead = int(len(json.dumps([s.model_dump() for s in specs])) / 3.5)
        self.ctx.run_state = {}
        self._usage = Usage()

        new: list[Message] = []
        hidden: set[int] = set()  # indexes in `new` left out of the final history
        current_user = next((m for m in reversed(history) if m.role == "user"), None)

        recalled: list[str] = []
        if cfg.auto_memory and self.memory is not None and current_user is not None:
            try:
                hits = await self.memory.relevant(current_user.content, k=cfg.memory_k)
                recalled = [h.render() for h in hits]
            except Exception:
                recalled = []
            if recalled:
                yield MemoryRecalled(items=recalled)

        # Recalled memories are attached to the user's message once and returned with the
        # turn (TurnComplete.user_message), so the stored history matches what the model
        # saw and the server's prompt cache stays valid on the next turn.
        sent_user = current_user
        if recalled and current_user is not None:
            block = MEMORY_BLOCK.format(items="\n".join(f"- {r}" for r in recalled))
            sent_user = current_user.model_copy(
                update={"content": f"{current_user.content}\n\n{block}"}
            )
            history = [sent_user if m is current_user else m for m in history]

        tools_used = False
        seen_calls: dict[str, int] = {}  # pure tool call key -> step it ran in
        streak: tuple[str, int] = ("", 0)  # (tool name, consecutive steps using only it)
        verify_left = cfg.verify_rounds if cfg.verify != "off" else 0
        draft: tuple[int, Message] | None = None  # last answer the verifier sent back
        max_steps = cfg.max_steps
        step = 0
        while step < max_steps:
            step += 1
            yield StepStart(step=step)
            last_step = step == max_steps
            messages, compaction = await self.context.compact(history + new, system, tools_overhead)
            if compaction is not None:
                yield ContextCompacted(
                    dropped_messages=compaction.dropped,
                    summary=compaction.summary,
                    cached=compaction.cached,
                )
            if last_step and new:
                # A harness note at the end. Kept (hidden) in this turn's messages, so any
                # later request (a revision) extends this one and the cached prefix survives.
                nudge = Message(role="user", content=STEP_LIMIT_NUDGE, name=HARNESS)
                new.append(nudge)
                hidden.add(len(new) - 1)
                messages = [*messages, nudge]

            done: Done | None = None
            try:
                async for ev in self.client.stream(
                    messages,
                    system=system,
                    tools=specs,
                    sampling=sampling,
                    allow_calls=not last_step,
                ):
                    if isinstance(ev, Done):
                        done = ev
                    yield ev
            except ProviderError as e:
                if draft is None:
                    yield ErrorEvent(message=str(e))
                    return
                # The revision failed: the reviewed draft is still a real answer.
                log.warning("revision failed, returning the draft: %s", e)
                index, message = draft
                yield TurnComplete(
                    message=message,
                    new_messages=[
                        m for i, m in enumerate(new[: index + 1]) if i not in hidden or i == index
                    ],
                    steps=step,
                    usage=self._usage,
                    user_message=sent_user if sent_user is not current_user else None,
                )
                return
            assert done is not None
            self._usage = self._usage + done.usage
            reply = done.message
            if last_step and reply.tool_calls:
                reply = reply.model_copy(update={"tool_calls": []})
                if not reply.content.strip():
                    # It insisted on a tool call (e.g. no grammar support): ask once more
                    # without tools in the prompt at all.
                    reply = await self._answer_without_tools(messages, system, sampling)
            new.append(reply)

            if reply.tool_calls:
                tools_used = True
                for call in reply.tool_calls:
                    yield ToolStarted(call=call)
                plan_before = json.dumps(self.ctx.run_state.get("plan"))
                results = await self._execute_calls(registry, reply.tool_calls, seen_calls, step)
                names = {c.name for c in reply.tool_calls} - {"update_plan"}
                if len(names) == 1:
                    (name,) = names
                    streak = (name, streak[1] + 1 if streak[0] == name else 1)
                else:
                    streak = ("", 0)
                notes = self._step_notes(registry, streak)
                for i, res in enumerate(results):
                    content = res.output
                    if notes and i == len(results) - 1:
                        # Persisted (not ephemeral) so the next request shares this prefix.
                        content = f"{content}\n\n{notes}"
                    new.append(Message.tool(res.call, content))
                    yield res
                plan = self.ctx.run_state.get("plan")
                if plan and json.dumps(plan) != plan_before:
                    yield PlanUpdated(steps=plan)
                continue

            # A final answer. Check it?
            wants_check = cfg.verify == "always" or (cfg.verify == "auto" and tools_used)
            if verify_left > 0 and wants_check and current_user and reply.content.strip():
                verify_left -= 1
                try:
                    verdict = await self.verifier.check(current_user.content, new, reply.content)
                except Exception as e:  # a failed review never costs the user the answer
                    log.warning("verification failed, returning the draft: %s", e)
                    verdict = None
                if verdict is not None:
                    self._usage = self._usage + verdict.usage
                    yield Verification(
                        ok=verdict.ok, problems=verdict.problems, draft=reply.content
                    )
                    if not verdict.ok:
                        draft = (len(new) - 1, reply)
                        hidden.add(len(new) - 1)
                        problems = "\n".join(f"- {p}" for p in verdict.problems)
                        new.append(
                            Message(
                                role="user",
                                content=REVISE_PROMPT.format(problems=problems),
                                name=HARNESS,
                            )
                        )
                        hidden.add(len(new) - 1)
                        max_steps = max(max_steps, step + 3)
                        continue

            yield TurnComplete(
                message=reply,
                new_messages=[m for i, m in enumerate(new) if i not in hidden],
                steps=step,
                usage=self._usage,
                user_message=sent_user if sent_user is not current_user else None,
            )
            return

    def _step_notes(self, registry: ToolRegistry, streak: tuple[str, int]) -> str:
        """Hints appended to this step's last tool result (plan reminder, churn hint)."""
        notes = []
        plan = self.ctx.run_state.get("plan")
        if unfinished(plan) and streak[0] != "update_plan":
            notes.append(PLAN_REMINDER.format(plan=render_plan(plan)))
        if streak[1] >= 3:
            alt = (
                " (e.g. a loop in python)" if "python" in registry and streak[0] != "python" else ""
            )
            notes.append(CHURN_HINT.format(tool=streak[0], n=streak[1], alt=alt))
        return "\n\n".join(notes)

    async def _answer_without_tools(
        self, messages: list[Message], system: str | None, sampling: Sampling | None
    ) -> Message:
        done = None
        try:
            async for ev in self.client.stream(messages, system=system, sampling=sampling):
                if isinstance(ev, Done):
                    done = ev
        except ProviderError as e:
            log.warning("final answer without tools failed: %s", e)
        if done is None:
            return Message.assistant("")
        self._usage = self._usage + done.usage
        return done.message.model_copy(update={"tool_calls": []})

    async def _summarize(self, previous: str | None, messages: list[Message]) -> str:
        transcript = render_transcript(messages)
        prompt = (
            f"Current summary:\n{previous}\n\n" if previous else ""
        ) + f"Messages to fold into the summary:\n{transcript}\n\nWrite the updated summary."
        p = self.client.profile
        done = None
        async for ev in self.client.stream(
            [Message.user(prompt)],
            system=SUMMARY_SYSTEM,
            sampling=Sampling(temperature=0.2, max_tokens=700),
            extra={"chat_template_kwargs": {**p.chat_template_kwargs, "enable_thinking": False}},
        ):
            if ev.type == "done":
                done = ev
        assert done is not None
        self._usage = self._usage + done.usage
        return done.message.content

    async def _execute_calls(
        self,
        registry: ToolRegistry,
        calls: list[ToolCall],
        seen: dict[str, int] | None = None,
        step: int = 0,
    ) -> list[ToolFinished]:
        """Run a response's tool calls. Identical calls (same name + args) run once; a pure
        tool's call that already ran earlier in the turn is not repeated (``seen``)."""
        seen = {} if seen is None else seen

        def key_of(c: ToolCall) -> str:
            # Canonical: validated args (defaults filled in), sorted keys.
            args: Any = c.arguments
            tool = registry.get(c.name)
            if tool is not None and isinstance(args, dict):
                with contextlib.suppress(Exception):
                    args = tool.validate(args)
            return f"{c.name}:{json.dumps(args, sort_keys=True, default=str)}"

        keys = [key_of(c) for c in calls]
        unique: dict[str, ToolCall] = {}
        for k, c in zip(keys, calls, strict=True):
            unique.setdefault(k, c)
        repeats = {}
        for key, c in list(unique.items()):
            tool = registry.get(c.name)
            if tool is not None and tool.pure and key in seen:
                repeats[key] = ToolFinished(call=c, output=REPEATED_CALL)
                del unique[key]
        if self.config.parallel_tools:
            done = await asyncio.gather(*(registry.execute(c, self.ctx) for c in unique.values()))
        else:
            done = [await registry.execute(c, self.ctx) for c in unique.values()]
        by_key = {**dict(zip(unique, done, strict=True)), **repeats}
        for key, res in by_key.items():
            if key not in repeats and not res.is_error:
                seen.setdefault(key, step)
        return [by_key[k].model_copy(update={"call": c}) for k, c in zip(keys, calls, strict=True)]
