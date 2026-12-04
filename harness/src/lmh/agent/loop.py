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
from lmh.agent.ground import answer_not_in_text, with_note
from lmh.agent.language import match_language
from lmh.agent.route import needs_tools
from lmh.agent.verify import REVISE_PROMPT, Verifier
from lmh.agent.vote import VOTE_SEED_STEP, answer_key, majority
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
    TextDelta,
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

# Deliberately short. Measured against the plain model (Apertus 8B, Dec 2026): asking
# for concise answers and pushing tools for "exact computation" made it skip its own
# step-by-step reasoning (GSM8K -9, IFEval -15 points vs no harness).
BASE_PROMPT = """\
You are a helpful assistant. Today is {today}.
- Reply in the language of the user's message unless they ask for another one."""

TOOL_GUIDE = {
    None: (
        "- Answer directly when you can: reason step by step in your reply for problems "
        "and calculations, and write the answer yourself. Use a tool only when the task "
        "needs something you can't do on your own: current or outside information, files, "
        "or running code.\n"
        "- If no tool fits the request, answer without one.\n"
        "- Don't state or guess a result before the tool has returned it. Base your answer "
        "on the tool results, copy numbers, names and quotes from them exactly, and cite "
        "the sources you used.\n"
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
    # Ask the model first whether the request needs tools at all; if not, answer without
    # them, like the plain model (lmh.agent.route). Skipped once the conversation has
    # used tools, since follow-ups ("same for Geneva") often need them again.
    route: bool = False  # the [harness] setting (on by default) sets this
    # Another model that makes the routing decision (one short request). None = the
    # agent's own model. A larger model routes more reliably: Apertus 8B sent about a
    # fifth of math word problems to its tools, the 70B none (BFCL relevance the same).
    router_model: str | None = None
    # Turn on the model's own reasoning (chat template enable_thinking) for answers given
    # without tools. Apertus v1.5 deliberates well without tools but skips it with them.
    deliberate: bool = False
    # Reasoning with tools (opt-in, being measured). reason_with_tools: each step that
    # offers tools starts inside the model's reasoning block (prefilled; needs a server
    # that continues a final assistant message, e.g. vLLM). reason_over_results: after
    # tools were used, the final answer is written again with reasoning on, tools off.
    reason_with_tools: bool = False
    # reason_between_tools: the same, but only for steps after a tool result (the first
    # step decides on a call without reasoning; with it the 8B solved BFCL tasks itself
    # instead of calling the function: -13 points).
    reason_between_tools: bool = False
    reason_over_results: bool = False
    # Grounding check (lmh.agent.ground): when a tool-free answer is to a question about a
    # text the user gave, the router model judges whether the text contains the answer;
    # if not, the answer is written again with a note to answer only from the text.
    ground: bool = False
    # Majority vote (self-consistency) for answers given without tools: sample this many
    # answers in parallel and keep the majority (lmh.agent.vote). 1 = off.
    vote: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any], base: AgentConfig | None = None) -> AgentConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown agent settings: {', '.join(sorted(unknown))}")
        current = {f.name: getattr(base or cls(), f.name) for f in fields(cls)}
        return cls(**{**current, **data})


CONTEXT_MESSAGES = 3  # earlier user messages shown to the router and language check
CONTEXT_CHARS = 600  # per earlier message


def _language_context(history: list[Message], current: Message) -> str:
    """The current request, preceded by the system prompt and the last few user messages
    (a follow-up like "how many rows does it have?" or an earlier "always answer in
    French" changes what the request needs)."""
    earlier = [
        m.content[:CONTEXT_CHARS]
        for m in history
        if m is not current and (m.role == "system" or (m.role == "user" and m.name != HARNESS))
    ][-CONTEXT_MESSAGES:]
    if not earlier:
        return current.content
    shown = "\n\n".join(f"[earlier message]\n{t}" for t in earlier)
    return f"{shown}\n\n[current message]\n{current.content}"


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
        router: ModelClient | None = None,
    ) -> None:
        self.client = client
        self.router = router or client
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
        self._think: bool | None = None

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

    def _seed(self, sampling: Sampling | None) -> int | None:
        if sampling is not None and sampling.seed is not None:
            return sampling.seed
        return self.client.profile.sampling.seed

    def tool_registry(self, use_tools: bool) -> ToolRegistry:
        off = self.client.profile.tool_mode == "off"
        if not use_tools or not len(self.tools) or off:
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

        if (
            cfg.route
            and specs
            and current_user is not None
            and not any(m.role == "tool" for m in history)
        ):
            seed = self._seed(sampling)
            use, usage = await needs_tools(
                self.router, _language_context(history, sent_user or current_user), specs, seed
            )
            self._usage = self._usage + usage
            if not use:
                registry = ToolRegistry()
                specs = []
                system = self.system_prompt([])
                tools_overhead = 0

        # Reasoning only where it helps: answers without tools (see AgentConfig.deliberate).
        deliberate = cfg.deliberate and self.client.profile.thinking is not False
        can_think = self.client.profile.thinking is not False
        self._think = True if deliberate and not specs else None
        # The answer may still be replaced (vote winner, translation, retry after an empty
        # deliberation): then answer text is streamed only once it is final.
        polish = cfg.verify != "always" and (
            cfg.vote > 1
            or bool(self._think)
            or cfg.reason_over_results
            or (cfg.ground and not specs)
        )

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
            prefill = (
                bool(specs)
                and can_think
                and (cfg.reason_with_tools or (cfg.reason_between_tools and tools_used))
            )
            try:
                for prefilled in (True, False) if prefill else (False,):
                    async for ev in self.client.stream(
                        messages,
                        system=system,
                        tools=specs,
                        sampling=sampling,
                        allow_calls=not last_step,
                        thinking=self._think,
                        prefill_reasoning=prefilled,
                    ):
                        if isinstance(ev, Done):
                            done = ev
                        if polish and isinstance(ev, TextDelta):
                            continue
                        yield ev
                    assert done is not None
                    if not prefilled or done.message.content.strip() or done.message.tool_calls:
                        break
                    # The reasoning never closed (output budget): no answer, no call. Take
                    # the step again the usual way, without reasoning.
                    log.info("prefilled reasoning gave no answer or call; retrying without")
                    self._usage = self._usage + done.usage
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

            if polish and self._think and not reply.content.strip() and not tools_used:
                # The reasoning used up the output budget (or never closed): answer again
                # without it rather than return nothing.
                log.info("deliberation gave no answer; answering without it")
                self._think = None
                reply = await self._answer_without_tools(messages, system, sampling, thinking=False)
                new[-1] = reply

            if (
                polish
                and cfg.reason_over_results
                and can_think
                and tools_used
                and reply.content.strip()
            ):
                # Think the answer over with the tool results in view (tools off: Apertus
                # only reasons without them).
                again = await self._answer_without_tools(messages, system, sampling, thinking=True)
                if again.content.strip():
                    reply = again
                    new[-1] = reply
                    self._think = True  # a reasoned answer: check its language below

            if polish and cfg.vote > 1 and not tools_used and reply.content.strip():
                reply = await self._vote(reply, messages, system, specs, sampling, cfg.vote)
                new[-1] = reply
            if (
                polish
                and cfg.ground
                and not tools_used
                and current_user is not None
                and reply.content.strip()
            ):
                seed = self._seed(sampling)
                request = current_user.content  # the user's own words, no recalled memories
                doubt, usage = await answer_not_in_text(self.router, request, seed)
                self._usage = self._usage + usage
                if doubt:
                    log.info("grounding check: the text may not hold the answer; answering again")
                    again = await self._answer_without_tools(
                        with_note(messages), system, sampling, thinking=self._think
                    )
                    if again.content.strip():
                        reply = again
                        new[-1] = reply

            if polish and self._think and current_user is not None and reply.content.strip():
                seed = self._seed(sampling)
                request = _language_context(history, sent_user or current_user)
                text, usage = await match_language(self.client, request, reply.content, seed)
                self._usage = self._usage + usage
                if text != reply.content:
                    reply = reply.model_copy(update={"content": text})
                    new[-1] = reply
            if polish and reply.content:
                yield TextDelta(text=reply.content)

            yield TurnComplete(
                message=reply,
                new_messages=[m for i, m in enumerate(new) if i not in hidden],
                steps=step,
                usage=self._usage,
                user_message=sent_user if sent_user is not current_user else None,
            )
            return

    async def _vote(
        self,
        first: Message,
        messages: list[Message],
        system: str | None,
        specs: list[Any],
        sampling: Sampling | None,
        n: int,
    ) -> Message:
        """Sample ``n - 1`` more answers to the same request (same prompt, so the server's
        prompt cache applies; tool calls disallowed) and return the majority answer. The
        first answer was already streamed; the majority replaces it in the turn result."""
        base = sampling or Sampling()
        base_seed = self._seed(base)

        async def one(i: int) -> Message | None:
            seed = None if base_seed is None else base_seed + i * VOTE_SEED_STEP
            done = None
            try:
                async for ev in self.client.stream(
                    messages,
                    system=system,
                    tools=specs,
                    sampling=base.model_copy(update={"seed": seed}),
                    allow_calls=False,
                    thinking=self._think,
                ):
                    if isinstance(ev, Done):
                        done = ev
            except ProviderError as e:
                log.warning("vote sample failed: %s", e)
                return None
            if done is None:
                return None
            self._usage = self._usage + done.usage
            return done.message

        others = await asyncio.gather(*(one(i) for i in range(1, n)))
        # A sample that still produced tool calls (servers may ignore tool_choice) can't
        # be kept: its calls would never run.
        candidates = [first, *(m for m in others if m is not None and not m.tool_calls)]
        keys = [answer_key(m.content) if m.content.strip() else None for m in candidates]
        win = majority(keys)
        if win:
            log.info("vote: kept answer %d of %d (key %s)", win, len(candidates), keys[win])
        return candidates[win]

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
        self,
        messages: list[Message],
        system: str | None,
        sampling: Sampling | None,
        thinking: bool | None = None,
    ) -> Message:
        done = None
        try:
            async for ev in self.client.stream(
                messages, system=system, sampling=sampling, thinking=thinking
            ):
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
