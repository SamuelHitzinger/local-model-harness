"""Configuration (TOML).

Lookup order: explicit path, ``$LMH_CONFIG``, ``./lmh.toml``,
``~/.config/lmh/config.toml``. See ``config/lmh.example.toml`` for every option.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lmh.mcp.manager import MCPServerConfig

DEFAULT_DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", "~/.local/share")).expanduser() / "lmh"


class ProviderConfig(BaseModel):
    type: str = "openai"
    base_url: str
    api_key: str | None = None
    api_key_env: str | None = None
    timeout: float = 600.0
    headers: dict[str, str] = Field(default_factory=dict)
    # Create a profile automatically for every model the provider lists.
    discover: bool = True

    def resolved_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None


class HarnessSettings(BaseModel):
    default_model: str | None = None
    workspace: Path = DEFAULT_DATA_DIR / "workspace"
    data_dir: Path = DEFAULT_DATA_DIR
    max_steps: int = 12
    parallel_tools: bool = True
    system_prompt: str | None = None
    log_level: str = "WARNING"
    # Record every agent run to <data_dir>/traces/YYYY-MM-DD.jsonl.
    traces: bool = True
    # Agent features (each can be overridden per model: [models.X] agent = {...}).
    plan: bool = False  # update_plan tool + plan reminders (opt-in: no gain measured)
    auto_memory: bool = True  # attach relevant memories/notes to user messages
    summarize: bool = True  # summarise old turns when the context fills up
    verify: Literal["off", "auto", "always"] = "off"  # check answers before returning
    verify_rounds: int = 1
    route: bool = True  # ask first whether a request needs tools; if not, answer without
    vote: int = 1  # majority vote over N answers for tool-free answers (1 = off)


class RetrievalConfig(BaseModel):
    """Ranking for research, notes search and memory recall."""

    # A reranker served by an OpenAI-style provider with /rerank (llama-server
    # --reranking, lmh-runner). Unset = BM25 only.
    rerank_provider: str | None = None
    rerank_model: str | None = None
    # Seconds to wait for the reranker before falling back to BM25.
    rerank_timeout: float = 30.0
    # Folders of .md/.txt notes searchable by search_notes and auto memory.
    knowledge_dirs: list[Path] = Field(default_factory=list)


class ToolsConfig(BaseModel):
    enabled: list[str] | None = None  # None = built-in defaults
    max_output_chars: int = 16000
    settings: dict[str, dict[str, Any]] = Field(default_factory=dict)


class MCPConfig(BaseModel):
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8700
    api_key: str | None = None
    api_key_env: str | None = "LMH_API_KEY"
    # Let API clients run tools that need approval (shell, local python).
    auto_approve: bool = False

    def resolved_api_key(self) -> str | None:
        return self.api_key or (os.environ.get(self.api_key_env) if self.api_key_env else None)


class Config(BaseModel):
    harness: HarnessSettings = Field(default_factory=HarnessSettings)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    server: ServerSettings = Field(default_factory=ServerSettings)
    source: Path | None = None

    @classmethod
    def from_toml(cls, path: Path) -> Config:
        data = tomllib.loads(path.read_text())
        tools = data.get("tools", {})
        # Per-tool tables ([tools.web_search]) are collected into tools.settings.
        settings = {k: v for k, v in tools.items() if isinstance(v, dict) and k != "settings"}
        data["tools"] = {
            **{k: v for k, v in tools.items() if not isinstance(v, dict)},
            "settings": {**tools.get("settings", {}), **settings},
        }
        cfg = cls.model_validate(data)
        cfg.source = path
        return cfg


def find_config(explicit: str | Path | None = None) -> Path | None:
    candidates = [
        explicit,
        os.environ.get("LMH_CONFIG"),
        Path.cwd() / "lmh.toml",
        Path("~/.config/lmh/config.toml").expanduser(),
    ]
    for c in candidates:
        if c and Path(c).expanduser().is_file():
            return Path(c).expanduser()
    return None


def load_config(explicit: str | Path | None = None) -> Config:
    path = find_config(explicit)
    if path is None:
        if explicit:
            raise FileNotFoundError(explicit)
        # Zero-config: a single OpenAI-compatible endpoint from the environment.
        base = os.environ.get("LMH_BASE_URL", "http://localhost:8080/v1")
        return Config(
            providers={"default": ProviderConfig(base_url=base, api_key_env="LMH_PROVIDER_KEY")}
        )
    return Config.from_toml(path)
