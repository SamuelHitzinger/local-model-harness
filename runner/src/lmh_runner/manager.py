"""Loads/unloads models and routes requests to the right backend."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator

from lmh_runner.backend import BackendError, LlamaServerBackend
from lmh_runner.config import ModelSpec, RunnerConfig

log = logging.getLogger("lmh_runner")


class ModelManager:
    def __init__(self, config: RunnerConfig) -> None:
        self.config = config
        self.backends: dict[str, LlamaServerBackend] = {}
        self._lock = asyncio.Lock()
        self._idle_task: asyncio.Task | None = None

    def start_background(self) -> None:
        if self.config.runner.idle_unload_s > 0:
            self._idle_task = asyncio.create_task(self._idle_reaper())

    async def shutdown(self) -> None:
        if self._idle_task:
            self._idle_task.cancel()
        for name in list(self.backends):
            await self.unload(name)

    def spec(self, name: str) -> ModelSpec:
        spec = self.config.find(name)
        if spec is None:
            raise KeyError(name)
        return spec

    async def ensure_loaded(self, name: str) -> LlamaServerBackend:
        spec = self.spec(name)
        async with self._lock:
            be = self.backends.get(spec.name)
            if be and be.running:
                return be
            if be:  # crashed
                self.backends.pop(spec.name)
            await self._make_room()
            port = self._free_port()
            be = LlamaServerBackend(spec, self.config.runner, port)
            log.info("loading %s on port %d", spec.name, port)
            t0 = time.monotonic()
            await be.start()
            log.info("loaded %s in %.1fs", spec.name, time.monotonic() - t0)
            self.backends[spec.name] = be
            return be

    async def unload(self, name: str) -> bool:
        spec = self.spec(name)
        be = self.backends.pop(spec.name, None)
        if not be:
            return False
        await be.stop()
        log.info("unloaded %s", spec.name)
        return True

    async def _make_room(self) -> None:
        limit = max(self.config.runner.max_loaded, 1)
        while len(self.backends) >= limit:
            # Evict least recently used; wait for its in-flight requests first.
            name, be = min(self.backends.items(), key=lambda kv: kv[1].last_used)
            for _ in range(600):
                if be.in_flight == 0:
                    break
                await asyncio.sleep(0.5)
            await be.stop()
            self.backends.pop(name, None)
            log.info("evicted %s", name)

    def _free_port(self) -> int:
        used = {b.port for b in self.backends.values()}
        port = self.config.runner.base_port
        while port in used:
            port += 1
        return port

    @contextlib.asynccontextmanager
    async def use(self, name: str) -> AsyncIterator[LlamaServerBackend]:
        be = await self.ensure_loaded(name)
        be.in_flight += 1
        be.last_used = time.time()
        try:
            yield be
        finally:
            be.in_flight -= 1
            be.last_used = time.time()

    async def _idle_reaper(self) -> None:
        idle = self.config.runner.idle_unload_s
        while True:
            await asyncio.sleep(min(idle, 30))
            now = time.time()
            for name, be in list(self.backends.items()):
                if be.in_flight == 0 and now - be.last_used > idle:
                    async with self._lock:
                        await be.stop()
                        self.backends.pop(name, None)
                        log.info("idle-unloaded %s", name)


__all__ = ["BackendError", "ModelManager"]
