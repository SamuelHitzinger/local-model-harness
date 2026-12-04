"""A single llama-server process serving one model."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import httpx

from lmh_runner.config import ModelSpec, RunnerSettings


class BackendError(RuntimeError):
    pass


class LlamaServerBackend:
    def __init__(self, spec: ModelSpec, settings: RunnerSettings, port: int) -> None:
        self.spec = spec
        self.settings = settings
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.started_at = 0.0
        self.last_used = 0.0
        self.in_flight = 0
        self.log_path = Path(settings.logs_dir) / f"{spec.name}.log"

    def command(self) -> list[str]:
        s = self.spec
        cmd = [self.settings.llama_server, "--host", "127.0.0.1", "--port", str(self.port)]
        if s.path:
            cmd += ["-m", str(s.path)]
        elif s.hf_repo:
            cmd += ["-hf", s.hf_repo]
        else:
            raise BackendError(f"model {s.name} has neither path nor hf_repo")
        cmd += ["-c", str(s.ctx), "-ngl", str(s.ngl), "-np", str(s.parallel)]
        cmd += ["-a", s.name]
        if s.draft:
            cmd += ["-md", str(s.draft), "-ngld", "999"]
        if s.mmproj:
            cmd += ["--mmproj", str(s.mmproj)]
        if s.chat_template_file:
            cmd += ["--chat-template-file", str(s.chat_template_file)]
        if s.kind == "rerank":
            cmd += ["--reranking"]
        elif s.kind == "embedding":
            cmd += ["--embeddings"]
        elif s.reasoning_format:
            cmd += ["--reasoning-format", s.reasoning_format]
        cmd += self.settings.default_args + s.args
        return cmd

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    async def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("ab")
        log.write(f"\n===== start {time.ctime()} =====\n{' '.join(self.command())}\n".encode())
        log.flush()
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        self.proc = subprocess.Popen(
            self.command(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags,
        )  # fmt: skip
        self.started_at = time.time()
        await self._wait_healthy()
        self.last_used = time.time()

    async def _wait_healthy(self) -> None:
        deadline = time.monotonic() + self.settings.load_timeout_s
        async with httpx.AsyncClient(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if not self.running:
                    raise BackendError(
                        f"llama-server for {self.spec.name} exited (code {self.proc.returncode}); "
                        f"see {self.log_path}:\n{self.tail_log(30)}"
                    )
                try:
                    r = await client.get(f"{self.url}/health")
                    if r.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
        await self.stop()
        raise BackendError(f"{self.spec.name} did not become healthy in time")

    async def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                await asyncio.to_thread(self.proc.wait, 15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                await asyncio.to_thread(self.proc.wait)
        self.proc = None

    def tail_log(self, lines: int = 100) -> str:
        if not self.log_path.exists():
            return ""
        with self.log_path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 64_000))
            data = f.read().decode(errors="replace")
        return "\n".join(data.splitlines()[-lines:])
