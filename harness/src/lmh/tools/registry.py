from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable
from typing import Any

from lmh.models.schema_hints import describe_fields
from lmh.protocol.events import ToolFinished
from lmh.protocol.messages import ToolCall, ToolSpec
from lmh.tools.base import Tool, ToolArgumentError, ToolContext, ToolResult


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = (), *, max_output_chars: int = 16000) -> None:
        self._tools: dict[str, Tool] = {}
        self.max_output_chars = max_output_chars
        for t in tools:
            self.register(t)

    def register(self, tool: Tool, *, replace: bool = False) -> Tool:
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool
        return tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    def specs(self, only: Iterable[str] | None = None) -> list[ToolSpec]:
        wanted = set(only) if only is not None else None
        return [t.spec() for n, t in self._tools.items() if wanted is None or n in wanted]

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        return ToolRegistry(
            (self._tools[n] for n in names if n in self._tools),
            max_output_chars=self.max_output_chars,
        )

    async def execute(self, call: ToolCall, ctx: ToolContext) -> ToolFinished:
        """Run one call. Never raises: failures become error results the model can read."""
        start = time.monotonic()
        result = await self._execute(call, ctx)
        content = result.content
        if len(content) > self.max_output_chars:
            cut = self.max_output_chars
            content = (
                content[:cut]
                + f"\n\n[output truncated: {len(result.content) - cut} more characters]"
            )
        return ToolFinished(
            call=call,
            output=content,
            is_error=result.is_error,
            duration_s=round(time.monotonic() - start, 3),
        )

    async def _execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(self._tools) or "none"
            return ToolResult(
                f"Error: unknown tool {call.name!r}. Available tools: {available}.", True
            )
        if call.parse_error:
            return ToolResult(
                f"Error: could not parse the arguments of your {call.name} call "
                f"({call.parse_error}). Send the arguments as a valid JSON object.",
                True,
            )
        try:
            args = tool.validate(call.arguments)
        except ToolArgumentError as e:
            return ToolResult(f"Error: {e}. {_expected(tool.parameters, e.params)}".strip(), True)

        if tool.requires_approval:
            approved = ctx.approve is not None and await ctx.approve(tool.name, args)
            if not approved:
                return ToolResult(f"Error: the user did not approve running {tool.name}.", True)
        try:
            out = await asyncio.wait_for(tool.run(args, ctx), timeout=tool.timeout)
        except TimeoutError:
            return ToolResult(f"Error: {tool.name} timed out after {tool.timeout:.0f}s.", True)
        except Exception as e:  # tool bugs must not kill the agent loop
            return ToolResult(f"Error: {tool.name} failed: {type(e).__name__}: {e}", True)
        return out if isinstance(out, ToolResult) else ToolResult(str(out))


def _expected(schema: dict[str, Any], params: list[str]) -> str:
    """The expected shape of the offending parameters (all of them if unknown), short
    enough not to flood a small model's context with the whole JSON schema."""
    props = schema.get("properties") or {}
    named = [p for p in params if p in props]
    try:
        fields = describe_fields(schema, named or None)
    except Exception:  # an unusual schema must not turn a tool error into a crash
        return ""
    if not fields:
        return "This tool takes no arguments."
    return f"Expected: {fields}."
