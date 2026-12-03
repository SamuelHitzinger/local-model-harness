"""The Harness: builds providers, model profiles, tools and agents from config.

Frontends (CLI, HTTP server, your own scripts) only ever talk to this object::

    async with Harness.from_config() as h:
        agent = h.agent("qwen3-8b")
        async for event in agent.run([Message.user("What's new in Python 3.14?")]):
            ...
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import httpx

from lmh.agent.loop import Agent, AgentConfig
from lmh.config import Config, load_config
from lmh.mcp.manager import MCPManager
from lmh.models.client import ModelClient
from lmh.models.presets import PRESETS, detect_preset
from lmh.models.profile import ModelProfile
from lmh.providers.base import Provider
from lmh.providers.openai_compat import OpenAICompatProvider
from lmh.tools.base import ApprovalFn, ToolContext
from lmh.tools.builtin import BUILTIN_TOOLS, DEFAULT_TOOLS
from lmh.tools.registry import ToolRegistry

log = logging.getLogger(__name__)


def build_profile(name: str, data: dict[str, Any]) -> ModelProfile:
    """Merge preset defaults (detected or explicit) with config overrides."""
    model_id = data.get("model", name)
    preset = data.get("preset") or detect_preset(f"{name} {model_id}")
    base = dict(PRESETS.get(preset, {}))
    merged: dict[str, Any] = {**base, **data, "name": name, "model": model_id, "preset": preset}
    if "sampling" in base and "sampling" in data:
        merged["sampling"] = {**base["sampling"], **data["sampling"]}
    return ModelProfile.model_validate(merged)


class Harness:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.providers: dict[str, Provider] = {}
        self.profiles: dict[str, ModelProfile] = {}
        self.tools = ToolRegistry(max_output_chars=config.tools.max_output_chars)
        self.mcp = MCPManager(config.mcp.servers)
        self.discovery_errors: dict[str, str] = {}
        self._clients: dict[str, ModelClient] = {}
        self._http = httpx.AsyncClient(timeout=60.0, follow_redirects=True)
        self._started = False

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> Harness:
        return cls(load_config(path))

    async def __aenter__(self) -> Harness:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # -- lifecycle -----------------------------------------------------------

    async def start(self, *, discover: bool = True, mcp: bool = True) -> None:
        if self._started:
            return
        self._started = True
        for name, pc in self.config.providers.items():
            if pc.type != "openai":
                raise ValueError(f"provider {name}: unsupported type {pc.type!r}")
            self.providers[name] = OpenAICompatProvider(
                name, pc.base_url, api_key=pc.resolved_api_key(), timeout=pc.timeout,
                headers=pc.headers,
            )  # fmt: skip

        for name, data in self.config.models.items():
            data = dict(data)
            data.setdefault("provider", next(iter(self.providers), "default"))
            self.profiles[name] = build_profile(name, data)

        if discover:
            await self.discover_models()

        enabled = self.config.tools.enabled
        for tool_name in DEFAULT_TOOLS if enabled is None else enabled:
            if tool_name in BUILTIN_TOOLS:
                self.tools.register(BUILTIN_TOOLS[tool_name])
            elif "__" not in tool_name:
                log.warning("unknown tool in config: %s", tool_name)
        if mcp and self.mcp.servers:
            for t in await self.mcp.start():
                self.tools.register(t, replace=True)

    async def discover_models(self) -> None:
        """Ask every provider (concurrently) which models it serves."""
        configured = {(p.provider, p.model) for p in self.profiles.values()}
        names = [n for n in self.providers if self.config.providers[n].discover]
        results = await asyncio.gather(
            *(self.providers[n].list_models() for n in names), return_exceptions=True
        )
        for name, result in zip(names, results, strict=True):
            if isinstance(result, BaseException):
                self.discovery_errors[name] = str(result)
                continue
            for model_id in result:
                if (name, model_id) in configured or model_id in self.profiles:
                    continue
                self.profiles[model_id] = build_profile(model_id, {"provider": name})

    async def aclose(self) -> None:
        await self.mcp.aclose()
        for p in self.providers.values():
            await p.aclose()
        await self._http.aclose()

    # -- accessors -----------------------------------------------------------

    def default_model(self) -> str:
        name = self.config.harness.default_model
        if name and name in self.profiles:
            return name
        if self.profiles:
            return next(iter(self.profiles))
        raise LookupError("no models configured or discovered; check providers in config")

    def profile(self, name: str | None = None) -> ModelProfile:
        name = name or self.default_model()
        if name not in self.profiles:
            # Allow ad-hoc use of any model id on the first provider.
            if not self.providers:
                raise LookupError(f"unknown model {name!r}")
            self.profiles[name] = build_profile(name, {"provider": next(iter(self.providers))})
        return self.profiles[name]

    def client(self, name: str | None = None) -> ModelClient:
        profile = self.profile(name)
        if profile.name not in self._clients:
            if profile.provider not in self.providers:
                raise LookupError(f"model {profile.name}: unknown provider {profile.provider!r}")
            self._clients[profile.name] = ModelClient(profile, self.providers[profile.provider])
        return self._clients[profile.name]

    def tool_context(self, approve: ApprovalFn | None = None) -> ToolContext:
        hs = self.config.harness
        return ToolContext(
            workspace=Path(hs.workspace).expanduser(),
            data_dir=Path(hs.data_dir).expanduser(),
            http=self._http,
            settings=self.config.tools.settings,
            approve=approve,
        )

    def agent(
        self,
        model: str | None = None,
        *,
        tools: list[str] | None = None,
        approve: ApprovalFn | None = None,
        system_prompt: str | None = None,
        max_steps: int | None = None,
    ) -> Agent:
        hs = self.config.harness
        registry = self.tools if tools is None else self.tools.subset(tools)
        return Agent(
            self.client(model),
            registry,
            self.tool_context(approve),
            AgentConfig(
                max_steps=max_steps or hs.max_steps,
                parallel_tools=hs.parallel_tools,
                system_prompt=system_prompt or hs.system_prompt,
            ),
        )
