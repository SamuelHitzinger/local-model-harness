<img src="assets/icon.svg" width="64" height="64" alt="">

# Local Model Harness

A lightweight, model-agnostic harness that turns local open models (Apertus,
Qwen, Llama, Mistral, Gemma, gpt-oss, DeepSeek, …) into capable agents:
**reasoning + tool calling in the same turn**, web research with a reranker,
sandboxed code execution, files, long-term memory and notes, planning, answer
verification and MCP tools, behind a CLI and an OpenAI-compatible API. Built to
make small models (Apertus 8B and friends) punch above their weight, and to
measure whether they do (`lmh eval`).

```
 server (harness)                                    GPU box (runner)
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
| `harness/src/lmh/` | The harness (`lmh` package, runs on server) |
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
uv run lmh eval run -m apertus-8b   # benchmark a model (see "Evals")
```

## What helps small models

| Feature | What it does | Config |
|---|---|---|
| Tool routing | Before a turn, one short yes/no request asks whether the request needs the tools at all. If not, the model answers exactly as it would without the harness (no tools in the prompt): offered tools, small models call python for word problems and *some* function for requests none fits. A larger model can make this one-word decision for a small one. Fails open (keeps the tools). | `[harness] route` (on), `agent.router_model` |
| Deliberation without tools | Turns on the model's own reasoning (`enable_thinking`) for answers given without tools; Apertus reasons well there but skips it when tools are offered. Text is streamed once final. | `agent.deliberate` (on in the Apertus preset) |
| Reply-language guard | After a reasoned answer the model is asked, in two separate one-word requests, which language the user expects and which one the answer is in; on a mismatch it translates its answer (Apertus reasons in English and tends to answer in it). | with `deliberate` |
| Grounding check | When the user asks about a text they gave, the router model judges (without seeing the answer) whether the question can be answered from it; if not, the answer is rewritten from the text only. Cuts invented answers (SQuAD 2.0 +4.8 / +9.8 for 8B / 70B). | `agent.ground` (on in the Apertus preset) |
| Reasoning between tool calls | Steps after a tool result start inside the model's reasoning block (prefill), so it thinks over what it found before the next call. MuSiQue +5.4 (8B), +5.5 (70B). Needs a server that continues a prefilled message (vLLM). | `agent.reason_between_tools` (opt-in; on in the example hosted profiles) |
| Model's own system prompt | For models trained with a fixed system prompt (Apertus), the harness keeps it and adds no instructions: any harness prompt measured worse. | preset `agent.default_system_prompt = false` |
| Output grammar | For the `template`/`prompted` tool strategies, a GBNF grammar (llama.cpp) makes tool calls valid by construction: real JSON, only offered tool names, schema-typed arguments. Free text is untouched. | profile `grammar` (on) |
| `research` tool | Searches 1-3 queries, reads the top pages in parallel, splits them into passages, ranks them (BM25 + reranker model) and returns the best few with numbered sources. A small model never has to read a raw web page. | `[tools.research]`, `[retrieval]` |
| Verification | Before an answer is returned, the model checks its draft against the request and the tool results; real problems send it back for one revision. | `[harness] verify = "off" \| "auto" \| "always"` |
| Planning | `update_plan` tool: the model writes a short task list for multi-step work; the harness shows it again after later tool results so it doesn't lose the thread. | `[harness] plan` (off) |
| Auto memory | Facts saved with `remember` (all of them when there are few) and relevant passages from your notes folders are attached to each user message, so the model doesn't need to remember to call `recall`. | `[harness] auto_memory`, `[retrieval] knowledge_dirs` |
| Summarising context | When the context fills up, older turns are folded into a running summary instead of being dropped. Summaries are cached, so stateless API clients don't pay for them every turn. | `[harness] summarize` |
| Per-model tuning | Every agent setting can be overridden per model, plus extra prompt instructions. | `[models.X] agent = { verify = "auto", system_prompt_extra = "..." }` |
| Traces | Every run (input, messages, tool calls, timings, settings) is logged as JSONL, for debugging, comparisons and future fine-tuning data. A run that is cancelled or times out still writes its trace, with the partial text of the step in progress. | `[harness] traces`, `<data_dir>/traces/` |
| Request dump | Every raw request body and streamed reply, appended as JSONL (to replay traffic against another server or backend). | env `LMH_DUMP_REQUESTS=path.jsonl` |
| Schema hints | Some chat templates render tool schemas lossily (Apertus shows `integer` as `number` and drops ranges, formats, nested field descriptions and array-item enums). With schema hints on, those details are copied into the parameter descriptions of the rendered copy; grammars and validation keep the original schema. | profile `schema_hints` (off) |
| Short argument errors | An invalid tool call gets back what was wrong (parameter, message, the value sent) and only that parameter's expected shape, not the whole JSON schema. | built in |
| Output limits | `max_tokens` per request (profile `max_output_tokens`, 8192) and a streaming repetition guard: once the tail of a reply is one block repeated (e.g. a 40-char phrase x 30, a paragraph x 3), the stream is closed, the repeats are cut from the message and the step ends with `finish_reason = "repetition"` (streaming clients have already seen the repeated text). | profile `max_output_tokens`, `stop_repetition` |
| Loop guards | A repeated identical call to a side-effect-free tool (calculator, research, web) is answered from the earlier result instead of re-run; after the same tool is called 3 steps in a row the model is told to batch the work or answer. The last step forces a text answer (the tools stay in the prompt). | built in; tools declare `pure=True` |
| Python like a notebook | If the code ends with an expression, the `python` tool prints its value, so `len(s)` works without `print()`. | built in |

## Speed

The slow part on small hardware is reading the prompt (system prompt + tool
definitions are ~2.5k tokens; ~35 tok/s on CPU). llama-server reuses the KV
cache for the longest unchanged prefix, so the harness never edits what it
already sent: memories are attached to the user message once and kept,
plan reminders and loop hints are appended to the newest tool result and kept,
a context summary goes into the first kept user message (not the system
prompt), and harness notes go at the end. Every request's cache hits and
prefill/decode times are recorded (`usage.cached_tokens`, `prompt_ms`,
`gen_ms` in traces and eval results). Measured on CPU (Apertus 8B): a follow-up
question reuses ~99% of the prompt and returns in ~10 s instead of ~75 s.

Server side, `--spec-type ngram-mod` (draftless speculative decoding) roughly
doubles generation speed when the model copies text from its context (quoting
tool results) and costs nothing otherwise; on a small-RAM box cap llama-server's
host prompt cache with `--cache-ram` (default 8 GiB). See
`config/runner.example.toml`.

## Evals

`lmh eval` runs ~44 realistic tasks (tools, reasoning, code, web research,
files, memory, instruction following, multilingual, multi-step, robustness),
each in a throwaway workspace, with deterministic checks.

```bash
lmh eval run -m apertus-8b --label baseline
lmh eval run -m apertus-8b --set agent.verify=auto --label verify
lmh eval run -m apertus-8b --set sampling.temperature=0.4 -k research --repeat 3
lmh eval compare <baseline file> <verify file> --changed
lmh eval list
```

`--set` takes profile fields (`tool_mode=prompted`, `grammar=false`,
`sampling.temperature=0.3`, `thinking=true`) and agent settings (`agent.plan=false`).
Results land in `<data_dir>/evals/`. Add cases in `harness/src/lmh/evals/cases.py`.

The own cases are a **dev set** (we look at them while tuning). To check that a
change generalises, run held-out samples of public benchmarks - GSM8K, MGSM
(de/fr), IFEval and BFCL function calling, plus opt-in multi-step suites (BFCL
parallel calls, MuSiQue multi-hop QA over fixed documents), pinned revisions,
seeded sampling - and compare paired runs (same items, same seeds):

```bash
lmh eval bench                      # available benchmarks, cache status
lmh eval run -m apertus-8b --bench gsm8k:15 --bench ifeval:20 --bench bfcl:15 \
    --sample-seed 7 --seed 1 --label a
lmh eval run ... --set thinking=true --label b
lmh eval compare <a> <b>            # Wilson CIs, paired diff + bootstrap CI, McNemar p,
                                    # time / tokens / cache-hit rate
lmh eval run ... --bench musique:300 --bench bfcl.parallel,parallel_multiple
lmh eval run ... --vote 3           # majority vote over 3 samples per case
lmh eval run ... -j 8               # 8 cases at once (llama-server -np 8)
```

Details and the dev/held-out policy: [docs/evals.md](docs/evals.md).

## Runner (GPU box)

`lmh-runner` wraps llama.cpp's `llama-server`. Every `*.gguf` in `models_dirs`
can be served without extra config; a `[models.<name>]` table tunes context,
GPU layers, draft model (speculative decoding), chat template, extra flags.
Models load on first request and swap automatically (`max_loaded`).
Rerankers and embedding models (detected by file name, or `kind = "rerank"`)
are *pinned*: they stay loaded next to the chat model and don't count against
`max_loaded`. Before loading, the runner checks that the GPU has enough free
VRAM and refuses with a clear error instead of oversubscribing it (other
programs may be using the GPU). A model is never evicted mid-generation: the
runner prefers an idle model and otherwise waits (`evict_wait_s`) and then
refuses the new load.

| Endpoint | |
|---|---|
| `GET /v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank` | OpenAI-compatible (+ llama.cpp rerank) |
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
  `reasoning_content` (as do plans, memory and verification notices, and any
  text the model writes before a tool call: each step's first
  `preamble_chars` (200) characters are held back until it's clear whether a
  tool call follows). Per request:
  `{"lmh": {"tools": [...], "verify": "auto", "plan": false}}`. Point Open WebUI or any OpenAI client at
  `http://server:8700/v1`.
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
4. **Constrained decoding**: where the harness parses tool calls itself, a
   grammar generated from the tool schemas keeps the model's calls well-formed.
5. **Self-correction**: unknown tools, invalid arguments (validated against the
   schema, with type coercion) and tool failures go back to the model as
   readable errors instead of crashing the loop.

## Development

```bash
uv run pytest            # tests (parser, grammar, agent features, server, runner)
uv run ruff check . && uv run ruff format .
```

Add a tool: write a typed function with `@tool` in `harness/src/lmh/tools/builtin/`
and add it to `BUILTIN_TOOLS`. Add a model family: one entry in
`harness/src/lmh/models/presets.py`. Add a backend: implement
`lmh.providers.Provider`. See `docs/architecture.md`.
