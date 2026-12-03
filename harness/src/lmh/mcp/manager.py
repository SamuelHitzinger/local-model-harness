"""Connect to MCP servers (stdio or streamable HTTP) and wrap their tools.

Config::

    [mcp.servers.filesystem]
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-filesystem", "/srv/data"]

    [mcp.servers.remote]
    url = "http://localhost:9000/mcp"

Tools appear in the registry as ``<server>__<tool>``.
"""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack
from typing import Any

from pydantic import BaseModel, Field

from lmh.tools.base import Tool, ToolContext, ToolResult

log = logging.getLogger(__name__)


class MCPServerConfig(BaseModel):
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    # Restrict which of the server's tools are exposed (None = all).
    tools: list[str] | None = None


class MCPTool(Tool):
    def __init__(self, server: str, session: Any, info: Any) -> None:
        self.server = server
        self.remote_name = info.name
        self.name = f"{server}__{info.name}"
        self.description = (info.description or info.name).strip()
        self.parameters = info.inputSchema or {"type": "object", "properties": {}}
        self._session = session

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        result = await self._session.call_tool(self.remote_name, args)
        parts = []
        for block in result.content:
            text = getattr(block, "text", None)
            parts.append(text if text is not None else f"[{block.type} content]")
        return ToolResult("\n".join(parts) or "(no output)", bool(result.isError))


class MCPManager:
    def __init__(self, servers: dict[str, MCPServerConfig]) -> None:
        self.servers = {k: v for k, v in servers.items() if v.enabled}
        self._stack = AsyncExitStack()
        self.tools: list[MCPTool] = []
        self.errors: dict[str, str] = {}

    async def start(self) -> list[MCPTool]:
        from mcp import ClientSession

        for name, cfg in self.servers.items():
            try:
                read, write = await self._open_transport(cfg)
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                listing = await session.list_tools()
                for info in listing.tools:
                    if cfg.tools is None or info.name in cfg.tools:
                        self.tools.append(MCPTool(name, session, info))
                log.info("mcp: %s connected (%d tools)", name, len(listing.tools))
            except Exception as e:
                self.errors[name] = f"{type(e).__name__}: {e}"
                log.warning("mcp: %s failed to start: %s", name, e)
        return self.tools

    async def _open_transport(self, cfg: MCPServerConfig):
        if cfg.url:
            from mcp.client.streamable_http import streamablehttp_client

            read, write, _ = await self._stack.enter_async_context(
                streamablehttp_client(cfg.url, headers=cfg.headers or None)
            )
            return read, write
        if cfg.command:
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(command=cfg.command, args=cfg.args, env=cfg.env)
            return await self._stack.enter_async_context(stdio_client(params))
        raise ValueError("MCP server needs either 'command' or 'url'")

    async def aclose(self) -> None:
        await self._stack.aclose()
