"""FastAPI app.

``POST /v1/chat/completions`` works in two modes:

* **Agent mode** (request has no ``tools``): the harness runs its full agent
  loop with its own tools (web search, fetch, python, ...) and streams the
  answer. Tool activity is streamed inside ``reasoning_content`` so chat UIs
  show it in their "thinking" section. Disable tools per request with
  ``{"lmh": {"tools": false}}`` or pick a subset with ``{"lmh": {"tools": ["web_search"]}}``.
* **Adapter mode** (request has ``tools``): the harness does *not* run tools; it
  returns OpenAI ``tool_calls`` for the client to execute - but parses them out
  of whatever format the model produced, so any local model behaves like an
  OpenAI tool-calling model.

``POST /api/agent`` streams the raw harness events (JSON SSE) for rich clients.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from lmh import __version__
from lmh.app import Harness
from lmh.protocol.events import ErrorEvent, TurnComplete, Usage
from lmh.server.openai_format import (
    ChunkWriter,
    messages_from_openai,
    sampling_from_openai,
    tool_calls_to_openai,
    tools_from_openai,
)


def create_app(harness: Harness) -> FastAPI:
    settings = harness.config.server
    api_key = settings.resolved_api_key()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await harness.start()
        yield
        await harness.aclose()

    app = FastAPI(title="Local Model Harness", version=__version__, lifespan=lifespan)

    async def auth(request: Request) -> None:
        if not api_key:
            return
        token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(token, api_key):
            raise HTTPException(401, "invalid or missing API key")

    async def approve(tool: str, args: dict[str, Any]) -> bool:
        return settings.auto_approve

    def get_profile(name: str | None):
        try:
            return harness.profile(name)
        except LookupError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "models": len(harness.profiles)}

    @app.get("/v1/models", dependencies=[Depends(auth)])
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": p.name, "object": "model", "owned_by": f"lmh:{p.provider}", "created": 0}
                for p in harness.profiles.values()
            ],
        }

    @app.get("/api/tools", dependencies=[Depends(auth)])
    async def tools() -> list[dict[str, Any]]:
        return [t.spec().model_dump() for t in harness.tools]

    @app.get("/api/models", dependencies=[Depends(auth)])
    async def model_profiles() -> list[dict[str, Any]]:
        return [p.model_dump() for p in harness.profiles.values()]

    @app.post("/v1/chat/completions", dependencies=[Depends(auth)])
    async def chat(request: Request):
        body = await request.json()
        profile = get_profile(body.get("model"))
        messages = messages_from_openai(body.get("messages", []))
        sampling = sampling_from_openai(body)
        writer = ChunkWriter(profile.name)
        stream = bool(body.get("stream"))
        if body.get("tools"):
            return await _adapter(profile.name, body, messages, sampling, writer, stream)
        return await _agent(profile.name, body, messages, sampling, writer, stream)

    async def _adapter(model, body, messages, sampling, writer, stream):
        client = harness.client(model)
        specs = tools_from_openai(body.get("tools"))
        if body.get("tool_choice") == "none":
            specs = []
        events = client.stream(messages, tools=specs, sampling=sampling)

        if not stream:
            done = None
            async for ev in events:
                if ev.type == "done":
                    done = ev
            assert done is not None
            return writer.completion(done.message, done.finish_reason or "stop", _usage(done.usage))

        async def gen() -> AsyncIterator[str]:
            yield writer.chunk({"role": "assistant", "content": ""})
            async for ev in events:
                if ev.type == "reasoning":
                    yield writer.chunk({"reasoning_content": ev.text})
                elif ev.type == "text":
                    yield writer.chunk({"content": ev.text})
                elif ev.type == "tool_calls":
                    yield writer.chunk({"tool_calls": tool_calls_to_openai(ev.calls)})
                elif ev.type == "done":
                    yield writer.chunk({}, ev.finish_reason or "stop", usage=_usage(ev.usage))
            yield "data: [DONE]\n\n"

        return StreamingResponse(_safe(gen(), writer), media_type="text/event-stream")

    async def _agent(model, body, messages, sampling, writer, stream):
        opts = body.get("lmh") or {}
        tool_opt = opts.get("tools", True)
        overrides = {
            k: opts[k] for k in ("verify", "plan", "auto_memory", "summarize") if k in opts
        }
        agent = harness.agent(
            model,
            tools=tool_opt if isinstance(tool_opt, list) else None,
            approve=approve,
            max_steps=opts.get("max_steps"),
            source="api",
            **overrides,
        )
        events = agent.run(messages, sampling=sampling, use_tools=tool_opt is not False)
        show_tools = opts.get("show_tool_activity", True)
        # With verification on, a draft may be replaced: stream drafts into the
        # reasoning channel and send the final answer as content at the end.
        hold_text = agent.config.verify != "off"

        if not stream:
            final: TurnComplete | None = None
            async for ev in events:
                if isinstance(ev, ErrorEvent):
                    raise HTTPException(502, ev.message)
                if isinstance(ev, TurnComplete):
                    final = ev
            assert final is not None
            out = writer.completion(final.message, "stop", _usage(final.usage))
            out["lmh"] = {
                "steps": final.steps,
                "messages": [m.model_dump() for m in final.new_messages],
            }
            return out

        # Text before a tool call ("Let me look that up...") is activity, not the answer.
        # Hold a step's first characters until we know: a tool call -> reasoning channel;
        # more than `preamble_chars` without one -> it's the answer, stream as content.
        preamble_chars = int(opts.get("preamble_chars", 200))

        async def gen() -> AsyncIterator[str]:
            yield writer.chunk({"role": "assistant", "content": ""})
            held: list[str] = []
            streaming = False  # this step's text is going out as content
            sent = ""  # this step's text that went out as content
            async for ev in events:
                if ev.type == "step":
                    held, streaming, sent = [], False, ""
                elif ev.type == "reasoning":
                    yield writer.chunk({"reasoning_content": ev.text})
                elif ev.type == "text":
                    if hold_text:
                        yield writer.chunk({"reasoning_content": ev.text})
                    elif streaming:
                        sent += ev.text
                        yield writer.chunk({"content": ev.text})
                    else:
                        held.append(ev.text)
                        if sum(map(len, held)) > preamble_chars:
                            streaming = True
                            sent += "".join(held)
                            yield writer.chunk({"content": "".join(held)})
                            held = []
                elif ev.type == "done":  # the model's response for this step is complete
                    if held:
                        to_content = not ev.message.tool_calls
                        key = "content" if to_content else "reasoning_content"
                        yield writer.chunk({key: "".join(held)})
                        if to_content:
                            sent += "".join(held)
                        held = []
                elif ev.type == "error":
                    yield writer.chunk({"content": f"\n\n[harness error: {ev.message}]"}, "stop")
                elif ev.type == "turn_complete":
                    final = ev.message.content
                    if hold_text or not sent:  # e.g. calls dropped at the step limit
                        yield writer.chunk({"content": final})
                    elif final.startswith(sent) and len(final) > len(sent):
                        # Text the parser recovered at the end (e.g. a broken tool call).
                        yield writer.chunk({"content": final[len(sent) :]})
                    yield writer.chunk({}, "stop", usage=_usage(ev.usage))
                elif show_tools and (line := _activity_line(ev)):
                    yield writer.chunk({"reasoning_content": line})
            yield "data: [DONE]\n\n"

        return StreamingResponse(_safe(gen(), writer), media_type="text/event-stream")

    @app.post("/api/agent", dependencies=[Depends(auth)])
    async def agent_events(request: Request):
        """Raw harness events as JSON SSE. Body: {model, messages, tools?, max_steps?}."""
        body = await request.json()
        agent = harness.agent(
            body.get("model"),
            tools=body.get("tools"),
            approve=approve,
            max_steps=body.get("max_steps"),
            source="api-events",
            **{k: body[k] for k in ("verify", "plan", "auto_memory", "summarize") if k in body},
        )
        messages = messages_from_openai(body.get("messages", []))

        async def gen() -> AsyncIterator[str]:
            async for ev in agent.run(messages, use_tools=body.get("tools") != []):
                yield f"event: {ev.type}\ndata: {ev.model_dump_json()}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.exception_handler(LookupError)
    async def lookup_error(_: Request, exc: LookupError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=404)

    return app


def _activity_line(ev: Any) -> str | None:
    """Short human-readable line for tool/plan/memory/verify events."""
    if ev.type == "tool_start":
        args = json.dumps(ev.call.arguments, ensure_ascii=False)
        return f"\n\n🔧 {ev.call.name}({args[:300]})\n"
    if ev.type == "tool_end":
        status = "❌" if ev.is_error else "✅"
        preview = ev.output[:200].replace("\n", " ")
        return f"{status} {ev.call.name} ({ev.duration_s:.1f}s): {preview}\n\n"
    if ev.type == "plan":
        marks = {"done": "☑", "in_progress": "▸", "pending": "☐"}
        steps = "\n".join(f"{marks.get(s['status'], '☐')} {s['step']}" for s in ev.steps)
        return f"\n\n📋 Plan\n{steps}\n\n"
    if ev.type == "memory":
        return f"\n🧠 {len(ev.items)} memory item(s) attached\n"
    if ev.type == "compacted":
        return f"\n🗜️ {ev.dropped_messages} older messages summarised\n"
    if ev.type == "verify":
        if ev.ok:
            return "\n🔎 answer checked ✅\n"
        return "\n🔎 revising answer:\n" + "\n".join(f"- {p}" for p in ev.problems) + "\n\n"
    return None


def _usage(u: Usage) -> dict[str, int]:
    return {
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.total_tokens,
    }


async def _safe(gen: AsyncIterator[str], writer: ChunkWriter) -> AsyncIterator[str]:
    """Turn exceptions mid-stream into a visible error chunk instead of a dropped connection."""
    try:
        async for item in gen:
            yield item
    except Exception as e:
        yield writer.chunk({"content": f"\n\n[harness error: {type(e).__name__}: {e}]"}, "stop")
        yield "data: [DONE]\n\n"
