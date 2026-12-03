"""Agent loop.

One ``run`` = one user turn. The loop streams every event (reasoning, text,
tool calls, tool results) so frontends can render progress live, and finishes
with ``TurnComplete`` carrying the messages to append to the conversation.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

from lmh.agent.context import ContextManager
from lmh.models.client import ModelClient
from lmh.models.profile import Sampling
from lmh.protocol.events import (
    AgentEvent,
    Done,
    ErrorEvent,
    StepStart,
    ToolFinished,
    ToolStarted,
    TurnComplete,
    Usage,
)
from lmh.protocol.messages import Message, ToolCall
from lmh.providers.base import ProviderError
from lmh.tools.base import ToolContext
from lmh.tools.registry import ToolRegistry

DEFAULT_SYSTEM_PROMPT = """\
You are a capable assistant running on a local open model with access to tools. \
Today is {today}.

- Think step by step when a problem needs it; keep answers concise and direct.
- Use tools for anything that needs current information, exact computation, files or \
verification. Prefer looking things up over guessing, and cite URLs you relied on.
- If a tool returns an error, read it, fix your call and try again (or choose another approach).
- When you have enough information, give the final answer."""


STEP_LIMIT_NUDGE = (
    "[harness] Tool-call limit reached. Do not call any more tools. "
    "Give your best final answer now using the information gathered so far."
)


@dataclass
class AgentConfig:
    max_steps: int = 12
    parallel_tools: bool = True
    system_prompt: str | None = None
    # Use DEFAULT_SYSTEM_PROMPT when no system prompt is configured.
    default_system_prompt: bool = True


class Agent:
    def __init__(
        self,
        client: ModelClient,
        tools: ToolRegistry,
        ctx: ToolContext,
        config: AgentConfig | None = None,
    ) -> None:
        self.client = client
        self.tools = tools
        self.ctx = ctx
        self.config = config or AgentConfig()
        self.context = ContextManager(client.profile.context_window)

    def system_prompt(self) -> str | None:
        if self.config.system_prompt:
            return self.config.system_prompt
        if self.config.default_system_prompt and not self.client.profile.system_prompt:
            from datetime import date

            return DEFAULT_SYSTEM_PROMPT.format(today=date.today().isoformat())
        return None

    async def run(
        self,
        history: list[Message],
        *,
        sampling: Sampling | None = None,
        use_tools: bool = True,
    ) -> AsyncIterator[AgentEvent]:
        """Run until the model answers without tool calls (or max_steps)."""
        system = self.system_prompt()
        specs = self.tools.specs() if use_tools else []
        tools_overhead = int(len(json.dumps([s.model_dump() for s in specs])) / 3.5)
        new: list[Message] = []
        usage = Usage()

        for step in range(1, self.config.max_steps + 1):
            yield StepStart(step=step)
            last_step = step == self.config.max_steps
            messages = self.context.fit(history + new, system, tools_overhead)
            if last_step and new:
                messages = [*messages, Message.user(STEP_LIMIT_NUDGE)]
            done: Done | None = None
            try:
                async for ev in self.client.stream(
                    messages, system=system, tools=specs, sampling=sampling
                ):
                    if isinstance(ev, Done):
                        done = ev
                    yield ev
            except ProviderError as e:
                yield ErrorEvent(message=str(e))
                return
            assert done is not None
            usage = usage + done.usage
            reply = done.message
            if last_step and reply.tool_calls:
                reply = reply.model_copy(update={"tool_calls": []})
            new.append(reply)

            if not reply.tool_calls:
                yield TurnComplete(message=reply, new_messages=new, steps=step, usage=usage)
                return

            for call in reply.tool_calls:
                yield ToolStarted(call=call)
            for res in await self._execute_calls(reply.tool_calls):
                new.append(Message.tool(res.call, res.output))
                yield res

    async def _execute_calls(self, calls: list[ToolCall]) -> list[ToolFinished]:
        """Run a response's tool calls; identical calls (same name + args) run once."""
        unique: dict[str, ToolCall] = {}
        for c in calls:
            unique.setdefault(f"{c.name}:{c.arguments_json()}", c)
        if self.config.parallel_tools:
            done = await asyncio.gather(*(self.tools.execute(c, self.ctx) for c in unique.values()))
        else:
            done = [await self.tools.execute(c, self.ctx) for c in unique.values()]
        by_key = dict(zip(unique, done, strict=True))
        return [
            by_key[f"{c.name}:{c.arguments_json()}"].model_copy(update={"call": c}) for c in calls
        ]
