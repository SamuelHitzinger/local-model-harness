"""Loads/unloads models and routes requests to the right backend."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator

from lmh_runner.backend import BackendError, LlamaServerBackend
from lmh_runner.config import ModelSpec, RunnerConfig
from lmh_runner.gpu import GPUQueryError, gpu_stats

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

    async def ensure_loaded(self, name: str, *, reserve: bool = False) -> LlamaServerBackend:
        """Load ``name`` if needed. ``reserve`` counts a request as in flight before the
        lock is released, so a concurrent load can't evict the backend under it.

        If every loaded model is busy, wait (without holding the lock, so requests to
        loaded models keep flowing) until one is idle, up to ``evict_wait_s``."""
        spec = self.spec(name)
        deadline = time.monotonic() + self.config.runner.evict_wait_s
        while True:
            async with self._lock:
                be = self.backends.get(spec.name)
                if be and be.running:
                    if reserve:
                        be.in_flight += 1
                    return be
                if be:  # crashed
                    self.backends.pop(spec.name)
                if spec.pinned or await self._make_room():
                    await self._check_vram(spec)
                    port = self._free_port()
                    be = LlamaServerBackend(spec, self.config.runner, port)
                    log.info("loading %s on port %d", spec.name, port)
                    t0 = time.monotonic()
                    await be.start()
                    log.info("loaded %s in %.1fs", spec.name, time.monotonic() - t0)
                    self.backends[spec.name] = be
                    if reserve:
                        be.in_flight += 1
                    return be
            if time.monotonic() > deadline:
                raise BackendError("all loaded models are busy; try again later")
            await asyncio.sleep(0.5)

    async def unload(self, name: str) -> bool:
        spec = self.spec(name)
        be = self.backends.pop(spec.name, None)
        if not be:
            return False
        await be.stop()
        log.info("unloaded %s", spec.name)
        return True

    async def _make_room(self) -> bool:
        """Evict idle models (least recently used first) until one more fits.
        False if that would need evicting a busy model: never kill a running generation."""
        limit = max(self.config.runner.max_loaded, 1)
        while True:
            evictable = {n: b for n, b in self.backends.items() if not b.spec.pinned}
            if len(evictable) < limit:
                return True
            idle = {n: b for n, b in evictable.items() if b.in_flight == 0}
            if not idle:
                return False
            name, be = min(idle.items(), key=lambda kv: kv[1].last_used)
            await be.stop()
            self.backends.pop(name, None)
            log.info("evicted %s", name)

    async def _check_vram(self, spec: ModelSpec) -> None:
        if not self.config.runner.vram_check or spec.ngl <= 0:
            return
        need = estimate_vram_mib(spec)
        if need is None:
            return
        try:
            gpus = await gpu_stats()
        except GPUQueryError as e:
            raise BackendError(f"GPU not responding ({e}); not loading {spec.name}") from e
        if not gpus:
            return
        free = sum((g["memory_total_mib"] or 0) - (g["memory_used_mib"] or 0) for g in gpus)
        if free < need:
            raise BackendError(
                f"not enough free VRAM to load {spec.name}: {free:.0f} MiB free, ~{need:.0f} MiB "
                "needed. Another program is probably using the GPU; free it or unload a "
                "model (set vram_mib on the model to adjust the estimate)."
            )

    def _free_port(self) -> int:
        used = {b.port for b in self.backends.values()}
        port = self.config.runner.base_port
        while port in used:
            port += 1
        return port

    @contextlib.asynccontextmanager
    async def use(self, name: str) -> AsyncIterator[LlamaServerBackend]:
        be = await self.ensure_loaded(name, reserve=True)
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
                if not be.spec.pinned and be.in_flight == 0 and now - be.last_used > idle:
                    async with self._lock:
                        # Re-check under the lock: a request may have reserved it meanwhile.
                        if be.in_flight or time.time() - be.last_used <= idle:
                            continue
                        if self.backends.get(name) is not be:
                            continue
                        await be.stop()
                        self.backends.pop(name, None)
                        log.info("idle-unloaded %s", name)


def estimate_vram_mib(spec: ModelSpec) -> float | None:
    if spec.vram_mib is not None:
        return float(spec.vram_mib)
    if spec.ngl < 999 or not spec.path:
        return None
    files = [p for p in (spec.path, spec.draft, spec.mmproj) if p]
    try:
        size = sum(p.stat().st_size for p in files)
    except OSError:
        return None
    return size / 2**20 + 1024


__all__ = ["BackendError", "ModelManager", "estimate_vram_mib"]
