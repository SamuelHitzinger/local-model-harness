"""Tools the model can call.

Write a tool as a typed async function with the ``@tool`` decorator; the JSON
schema is derived from the signature and arguments are validated (and coerced)
before your function runs, which makes small models far more reliable::

    @tool
    async def get_weather(city: Annotated[str, "City name"], ctx: ToolContext) -> str:
        "Current weather for a city."
        ...

Register it on a :class:`ToolRegistry` (or add it to ``lmh.tools.builtin``).
"""

from lmh.tools.base import FunctionTool, Tool, ToolContext, ToolResult, tool
from lmh.tools.registry import ToolRegistry

__all__ = ["FunctionTool", "Tool", "ToolContext", "ToolRegistry", "ToolResult", "tool"]
