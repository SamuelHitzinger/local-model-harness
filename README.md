<img src="assets/icon.svg" width="64" height="64" alt="">

# Local Model Harness

A lightweight, model-agnostic harness that turns local open models (Apertus,
Qwen, Llama, Mistral, Gemma, gpt-oss, DeepSeek, …) into capable agents:
**reasoning + tool calling in the same turn**, web search, page reading,
sandboxed code execution, files, long-term memory, and MCP tools, behind a CLI
and an OpenAI-compatible API.

```
 samuelserver (harness)                               Samuel PC (GPU runner)
┌──────────────────────────────────────┐   HTTP     ┌──────────────────────────────┐
│ lmh chat / lmh ask / lmh serve :8700 │  /v1/...   │ lmh-runner :8600             │
│  agent loop ─ tools ─ MCP            │ ─────────► │  OpenAI-compatible proxy     │
│  model profiles + output parsing     │  Tailscale │  load / swap / unload models │
│  SearXNG (web search) · Docker (py)  │            │  llama-server (CUDA, RTX5080)│
└──────────────────────────────────────┘            └──────────────────────────────┘
```

## Layout

| Path | What |
|---|---|
| `harness/src/lmh/` | The harness (`lmh` package, runs on samuelserver) |
| `runner/src/lmh_runner/` | The inference runner (`lmh-runner`, runs on the GPU box) |
| `config/` | Example configs for both |
| `deploy/` | SearXNG compose file, systemd unit |
| `scripts/deploy-runner.sh` | Push code to the GPU box over SSH and restart the runner |
| `docs/architecture.md` | How the pieces fit and how to extend them |

## Quick start

```bash
uv sync --all-packages                                # install both packages + dev tools
cp config/lmh.example.toml ~/.config/lmh/config.toml  # then set the runner api_key
SEARXNG_SECRET=$(openssl rand -hex 32) \
  docker compose -f deploy/searxng/docker-compose.yml up -d

uv run lmh doctor              # provider reachable? tool calling works?
uv run lmh chat                # interactive agent (/help for commands)
uv run lmh ask "What changed in the latest Apertus release?"
uv run lmh models              # configured + discovered models
uv run lmh runner status       # GPU / VRAM / loaded models on the PC
uv run lmh serve               # OpenAI-compatible API on :8700
```

## Runner (GPU box)

`lmh-runner` wraps llama.cpp's `llama-server`. Every `*.gguf` in `models_dirs`
can be served without extra config; a `[models.<name>]` table tunes context,
GPU layers, draft model (speculative decoding), chat template, extra flags.
Models load on first request and swap automatically (`max_loaded`).

| Endpoint | |
|---|---|
| `GET /v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings` | OpenAI-compatible |
| `GET /runner/status` | GPUs, loaded models |
| `POST /runner/models/{name}/load` / `unload` | Manage VRAM |
| `GET /runner/models/{name}/props` / `logs` | Chat template, llama-server log |
| `POST /runner/pull` | Download a GGUF from Hugging Face |

On Windows: `runner/scripts/install-task.ps1` registers a logon task;
`restart-runner.ps1` restarts it. Config: `config/runner.example.toml` →
`runner.toml` at the repo root.

## Using the harness API

`lmh serve` exposes `/v1/chat/completions` in two modes:

* **Agent mode** (no `tools` in the request): the harness runs its tool loop
  server-side and streams the answer; tool activity appears in
  `reasoning_content`. Point Open WebUI or any OpenAI client at
  `http://samuelserver:8700/v1`.
* **Adapter mode** (request includes `tools`): returns proper OpenAI
  `tool_calls`, parsed from whatever format the model emits, so any local model
  works with tool-calling clients and frameworks.

`POST /api/agent` streams raw harness events (JSON SSE) for custom frontends.

## How "any model" works

1. **Profiles + presets**: per-family defaults (reasoning tags, sampling, tool
   strategy) detected from the model name and overridable in config.
2. **Three tool strategies**: `native` (server parses calls, e.g. llama.cpp
   `--jinja`), `template` (the model's own chat template renders the tools, the
   harness parses the calls; used for Apertus, whose markers llama.cpp can only
   keep with `--special`) and `prompted` (tools described in the system prompt,
   works with any model). `auto` starts native and falls back to prompted if the
   server rejects tools.
3. **Universal output parser**: reasoning (`<think>`, Apertus
   `<|inner_prefix|>`, server `reasoning_content`) and tool calls (Hermes,
   Qwen XML, Apertus, Mistral, Llama, fenced/bare JSON) are recognised in every
   mode, incrementally while streaming. Broken JSON is repaired.
4. **Self-correction**: unknown tools, invalid arguments (validated against the
   schema, with type coercion) and tool failures go back to the model as
   readable errors instead of crashing the loop.

## Development

```bash
uv run pytest            # tests (parser, agent loop, server, runner)
uv run ruff check . && uv run ruff format .
```

Add a tool: write a typed function with `@tool` in `harness/src/lmh/tools/builtin/`
and add it to `BUILTIN_TOOLS`. Add a model family: one entry in
`harness/src/lmh/models/presets.py`. Add a backend: implement
`lmh.providers.Provider`. See `docs/architecture.md`.
