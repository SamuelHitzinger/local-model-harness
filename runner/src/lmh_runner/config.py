from __future__ import annotations

import json
import logging
import os
import re
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

log = logging.getLogger("lmh_runner")


class ModelSpec(BaseModel):
    """One servable model. Fields map onto llama-server flags."""

    # Unknown keys are errors: catches typos and TOML gotchas such as
    # [models.qwen3-0.6b] (dots split tables; write [models."qwen3-0.6b"]).
    model_config = ConfigDict(extra="forbid")

    name: str
    path: Path | None = None  # local GGUF
    hf_repo: str | None = None  # or let llama-server fetch: "user/repo:Q4_K_M"
    ctx: int = 16384
    ngl: int = 999  # GPU layers (999 = all)
    parallel: int = 1  # concurrent slots
    draft: Path | None = None  # speculative decoding draft model
    chat_template_file: Path | None = None
    mmproj: Path | None = None  # vision projector
    reasoning_format: str | None = "auto"  # llama-server --reasoning-format
    args: list[str] = Field(default_factory=list)  # extra raw flags
    aliases: list[str] = Field(default_factory=list)
    kind: Literal["chat", "embedding", "rerank"] = "chat"  # adds --embeddings / --reranking
    # Small helper models (rerankers, embedders) stay loaded next to the chat
    # model: not counted against max_loaded and never evicted for another model.
    pinned: bool = False
    hidden: bool = False  # not listed in /v1/models (e.g. drafts)
    # Expected VRAM use in MiB for the free-VRAM check; default: GGUF size + 1 GiB
    # when fully offloaded (ngl >= 999), otherwise no estimate.
    vram_mib: int | None = None
    auto: bool = False  # true when discovered from models_dir


class RunnerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "0.0.0.0"
    port: int = 8600
    api_key: str | None = None
    api_key_env: str = "LMH_RUNNER_API_KEY"
    llama_server: str = "llama-server"
    models_dirs: list[Path] = Field(default_factory=list)
    logs_dir: Path = Path("logs")
    base_port: int = 18100
    default_model: str | None = None
    max_loaded: int = 1
    idle_unload_s: float = 0  # 0 = keep loaded
    # Before evicting a model to load another, wait this long for its in-flight
    # requests to finish; if they don't, refuse the new load instead of killing them.
    evict_wait_s: float = 1800
    load_timeout_s: float = 600
    default_args: list[str] = Field(default_factory=lambda: ["--jinja", "-fa", "on"])
    # Refuse to load a model when the GPU lacks the free VRAM it needs (other
    # programs may be using the GPU); oversubscribing can hang the driver.
    vram_check: bool = True

    def resolved_api_key(self) -> str | None:
        return self.api_key or os.environ.get(self.api_key_env) or None


class RunnerConfig(BaseModel):
    runner: RunnerSettings = Field(default_factory=RunnerSettings)
    models: dict[str, ModelSpec] = Field(default_factory=dict)
    # Runtime changes made through the API, persisted next to runner.toml so the
    # TOML file stays hand-edited and untouched.
    overrides_path: Path | None = None
    _discovered_once: bool = PrivateAttr(default=False)

    @classmethod
    def load(cls, path: Path | None) -> RunnerConfig:
        data: dict[str, Any] = tomllib.loads(path.read_text()) if path else {}
        models = {name: {**spec, "name": name} for name, spec in data.get("models", {}).items()}
        cfg = cls(runner=RunnerSettings(**data.get("runner", {})), models={})
        cfg.models = {k: ModelSpec(**v) for k, v in models.items()}
        if path:
            cfg.overrides_path = path.resolve().with_name("runner.overrides.json")
        # Discover first: overrides may target auto-discovered models and must be
        # merged onto their discovered spec (path, kind, ...), not replace it.
        cfg.discover()
        return cfg

    def _read_overrides(self) -> dict[str, dict[str, Any]]:
        if self.overrides_path and self.overrides_path.exists():
            # utf-8-sig: tolerate a BOM (PowerShell's Set-Content/Out-File add one).
            text = self.overrides_path.read_text(encoding="utf-8-sig")
            try:
                data = json.loads(text) if text.strip() else {}
            except json.JSONDecodeError as e:
                log.error("ignoring unreadable %s: %s", self.overrides_path, e)
                return {}
            return data if isinstance(data, dict) else {}
        return {}

    def _apply_overrides(self, names: set[str] | None = None) -> None:
        for name, fields in self._read_overrides().items():
            if names is not None and name not in names:
                continue
            base = self.models[name].model_dump() if name in self.models else {"name": name}
            try:
                spec = ModelSpec(**{**base, **fields})
            except ValueError:
                continue  # invalid override: skip, don't crash
            missing = (spec.path is None and not spec.hf_repo) or (
                spec.path is not None and not spec.path.exists()
            )
            if name not in self.models and missing:
                # A model that only exists as an override and whose GGUF is gone.
                log.warning("ignoring override for %s: model file not found", name)
                continue
            self.models[name] = spec

    def update_model(self, name: str, fields: dict[str, Any], *, persist: bool = True) -> ModelSpec:
        """Create or change a model spec at runtime (validated), optionally persisting it."""
        fields = {k: v for k, v in fields.items() if k != "name"}
        base = self.models[name].model_dump() if name in self.models else {"name": name}
        spec = ModelSpec(**{**base, **fields, "auto": False})
        self.models[name] = spec
        if persist and self.overrides_path:
            data = self._read_overrides()
            data[name] = {**data.get(name, {}), **fields}
            self.overrides_path.write_text(
                json.dumps(data, indent=2, default=str), encoding="utf-8"
            )
        return spec

    def discover(self) -> None:
        """Add every *.gguf under models_dirs that is not configured explicitly, then
        apply persisted overrides to whatever is new (configured or discovered)."""
        before = set(self.models)
        self._discover_files()
        new = set(self.models) - before
        if not self._discovered_once:
            self._discovered_once = True
            new |= before | set(self._read_overrides())
        self._apply_overrides(new)

    def _discover_files(self) -> None:
        known = {m.path.resolve() for m in self.models.values() if m.path}
        known |= {m.draft.resolve() for m in self.models.values() if m.draft}
        known |= {m.mmproj.resolve() for m in self.models.values() if m.mmproj}
        # Files that persisted overrides give a custom name (applied after discovery).
        for fields in self._read_overrides().values():
            for key in ("path", "draft", "mmproj"):
                if isinstance(fields, dict) and fields.get(key):
                    known.add(Path(fields[key]).expanduser().resolve())
        for d in self.runner.models_dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.rglob("*.gguf")):
                if f.resolve() in known or "mmproj" in f.name.lower():
                    continue
                # Split GGUFs: only the first shard is loadable.
                shard = re.search(r"-(\d{4,5})-of-\d{4,5}$", f.stem)
                if shard and int(shard.group(1)) != 1:
                    continue
                name = _model_name(f)
                if name in self.models:
                    continue
                low = f.name.lower()
                kind = "rerank" if "rerank" in low else "embedding" if "embed" in low else "chat"
                self.models[name] = ModelSpec(
                    name=name, path=f, auto=True, hidden="draft" in low,
                    kind=kind, pinned=kind != "chat",
                )  # fmt: skip

    def find(self, name: str) -> ModelSpec | None:
        if name in self.models:
            return self.models[name]
        for spec in self.models.values():
            if name in spec.aliases:
                return spec
        return None


def _model_name(f: Path) -> str:
    return re.sub(r"-\d+-of-\d+$", "", f.stem.lower())
