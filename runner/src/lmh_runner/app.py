"""HTTP API.

OpenAI-compatible (proxied to llama-server, model chosen by the ``model`` field):
    GET  /v1/models
    POST /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/rerank
Management:
    GET  /health                       (no auth)
    GET  /runner/status                GPU + loaded models
    GET  /runner/models                all known models with details
    POST /runner/models/{name}/load
    POST /runner/models/{name}/unload
    GET  /runner/models/{name}/props   llama-server /props (chat template, ctx, ...)
    GET  /runner/models/{name}/logs?lines=200
    PATCH /runner/models/{name}        change/create a model spec (persisted, reloads)
    POST /runner/rescan                re-scan models_dirs for new GGUFs
    POST /runner/pull                  download a GGUF from Hugging Face
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel

from lmh_runner import __version__
from lmh_runner.backend import BackendError
from lmh_runner.config import RunnerConfig
from lmh_runner.gpu import GPUQueryError, gpu_stats
from lmh_runner.manager import ModelManager

log = logging.getLogger("lmh_runner")


async def _gpus() -> list[dict[str, Any]]:
    try:
        return await gpu_stats()
    except GPUQueryError as e:
        return [{"name": f"GPU not responding: {e}", "memory_used_mib": 0,
                 "memory_total_mib": 0, "utilization_pct": 0, "temperature_c": 0}]  # fmt: skip


class PullRequest(BaseModel):
    # Module level: FastAPI cannot resolve body models defined inside a function
    # when annotations are postponed (from __future__ import annotations).
    repo: str
    filename: str
    name: str | None = None


def create_app(config: RunnerConfig) -> FastAPI:
    manager = ModelManager(config)
    http = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
    api_key = config.runner.resolved_api_key()
    pulls: dict[str, dict[str, Any]] = {}
    background: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.start_background()
        log.info("lmh-runner %s: %d models known", __version__, len(config.models))
        yield
        await manager.shutdown()
        await http.aclose()

    app = FastAPI(title="lmh-runner", version=__version__, lifespan=lifespan)

    async def auth(request: Request) -> None:
        if not api_key:
            return
        header = request.headers.get("authorization", "")
        token = header.removeprefix("Bearer ").strip()
        if not secrets.compare_digest(token, api_key):
            raise HTTPException(401, "invalid or missing API key")

    def resolve(name: str | None) -> str:
        name = name or config.runner.default_model or next(iter(manager.backends), None)
        if not name:
            raise HTTPException(400, "no model specified and no default_model configured")
        spec = config.find(name)
        if spec is None:
            known = ", ".join(n for n, s in config.models.items() if not s.hidden)
            raise HTTPException(404, f"unknown model {name!r}. Known: {known}")
        return spec.name

    # -- OpenAI-compatible -------------------------------------------------

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "loaded": list(manager.backends)}

    @app.get("/v1/models", dependencies=[Depends(auth)])
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "owned_by": "lmh-runner",
                    "created": 0,
                    "loaded": name in manager.backends,
                    "context_length": spec.ctx,
                    "kind": spec.kind,
                }
                for name, spec in config.models.items()
                if not spec.hidden
            ],
        }

    async def proxy(path: str, request: Request) -> Response:
        body = await request.json()
        name = resolve(body.get("model"))
        body["model"] = name
        stream = bool(body.get("stream"))
        try:
            ctx = manager.use(name)
            be = await ctx.__aenter__()
        except BackendError as e:
            raise HTTPException(503, str(e)) from e

        if not stream:
            try:
                r = await http.post(f"{be.url}{path}", json=body)
                return Response(r.content, status_code=r.status_code, media_type="application/json")
            finally:
                await ctx.__aexit__(None, None, None)

        req = http.build_request("POST", f"{be.url}{path}", json=body)
        try:
            upstream = await http.send(req, stream=True)
        except BaseException:
            await ctx.__aexit__(None, None, None)  # don't leak the in-flight count
            raise

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await ctx.__aexit__(None, None, None)

        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/chat/completions", dependencies=[Depends(auth)])
    async def chat_completions(request: Request) -> Response:
        return await proxy("/v1/chat/completions", request)

    @app.post("/v1/completions", dependencies=[Depends(auth)])
    async def completions(request: Request) -> Response:
        return await proxy("/v1/completions", request)

    @app.post("/v1/embeddings", dependencies=[Depends(auth)])
    async def embeddings(request: Request) -> Response:
        return await proxy("/v1/embeddings", request)

    @app.post("/v1/rerank", dependencies=[Depends(auth)])
    @app.post("/v1/reranking", dependencies=[Depends(auth)])
    async def rerank(request: Request) -> Response:
        return await proxy("/v1/rerank", request)

    # -- management --------------------------------------------------------

    @app.get("/runner/status", dependencies=[Depends(auth)])
    async def status() -> dict[str, Any]:
        now = time.time()
        return {
            "version": __version__,
            "gpus": await _gpus(),
            "max_loaded": config.runner.max_loaded,
            "loaded": [
                {
                    "name": n,
                    "pid": b.proc.pid if b.proc else None,
                    "port": b.port,
                    "uptime_s": round(now - b.started_at),
                    "idle_s": round(now - b.last_used),
                    "in_flight": b.in_flight,
                }
                for n, b in manager.backends.items()
            ],
            "pulls": pulls,
        }

    @app.get("/runner/models", dependencies=[Depends(auth)])
    async def models_detail() -> list[dict[str, Any]]:
        return [
            {**spec.model_dump(mode="json"), "loaded": name in manager.backends}
            for name, spec in config.models.items()
        ]

    @app.post("/runner/models/{name}/load", dependencies=[Depends(auth)])
    async def load(name: str) -> dict[str, Any]:
        name = resolve(name)
        t0 = time.monotonic()
        try:
            await manager.ensure_loaded(name)
        except BackendError as e:
            raise HTTPException(503, str(e)) from e
        return {"loaded": name, "seconds": round(time.monotonic() - t0, 1)}

    @app.post("/runner/models/{name}/unload", dependencies=[Depends(auth)])
    async def unload(name: str) -> dict[str, Any]:
        return {"unloaded": await manager.unload(resolve(name))}

    @app.get("/runner/models/{name}/props", dependencies=[Depends(auth)])
    async def props(name: str) -> Response:
        be = manager.backends.get(resolve(name))
        if not be:
            raise HTTPException(409, "model not loaded")
        r = await http.get(f"{be.url}/props")
        return Response(r.content, status_code=r.status_code, media_type="application/json")

    @app.get("/runner/models/{name}/logs", dependencies=[Depends(auth)])
    async def logs(name: str, lines: int = 200) -> PlainTextResponse:
        name = resolve(name)
        be = manager.backends.get(name)
        if be is None:
            from lmh_runner.backend import LlamaServerBackend

            be = LlamaServerBackend(config.find(name), config.runner, 0)  # type: ignore[arg-type]
        return PlainTextResponse(be.tail_log(lines))

    @app.post("/runner/rescan", dependencies=[Depends(auth)])
    async def rescan() -> dict[str, Any]:
        before = set(config.models)
        config.discover()
        return {"added": sorted(set(config.models) - before)}

    @app.patch("/runner/models/{name}", dependencies=[Depends(auth)])
    async def update_model(name: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Create/modify a model spec (persisted). Reloads the model if it was loaded."""
        spec = config.find(name)
        key = spec.name if spec else name
        try:
            new = config.update_model(key, fields)
        except ValueError as e:  # pydantic ValidationError is a ValueError
            raise HTTPException(422, str(e)) from e
        reloaded = False
        if key in manager.backends:
            await manager.unload(key)
            try:
                await manager.ensure_loaded(key)
            except BackendError as e:
                raise HTTPException(503, f"updated, but reload failed: {e}") from e
            reloaded = True
        return {"model": new.model_dump(mode="json"), "reloaded": reloaded}

    @app.post("/runner/pull", dependencies=[Depends(auth)])
    async def pull(req: PullRequest) -> dict[str, Any]:
        if not config.runner.models_dirs:
            raise HTTPException(400, "no models_dirs configured")
        dest = config.runner.models_dirs[0]
        key = f"{req.repo}/{req.filename}"
        pulls[key] = {"status": "downloading", "started": time.time()}

        async def run() -> None:
            from huggingface_hub import hf_hub_download

            try:
                path = await asyncio.to_thread(
                    hf_hub_download,
                    req.repo,
                    req.filename,
                    local_dir=dest / req.repo.split("/")[-1],
                )
                pulls[key] = {"status": "done", "path": path}
                config.discover()
            except Exception as e:
                pulls[key] = {"status": "error", "error": str(e)}

        task = asyncio.create_task(run())
        background.add(task)
        task.add_done_callback(background.discard)
        return {"pulling": key, "into": str(dest)}

    @app.exception_handler(KeyError)
    async def key_error(_: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse({"error": f"unknown model {exc}"}, status_code=404)

    return app
