# Architecture

The harness is a stack of small layers with one-directional dependencies.
Each layer can be replaced or extended without touching the others.

```
cli/  server/              frontends: render events, translate wire formats
   └── app.Harness         wiring: config -> providers, profiles, tools, MCP, agents
        ├── agent/          loop: model -> tool calls -> results -> ... -> answer
        │    ├── context    fit history into the window (shrink, summarise, drop)
        │    └── verify     check a draft answer against request + evidence
        ├── tools/          Tool, @tool, ToolRegistry, builtin/, (mcp/ adapts MCP tools)
        ├── memory          saved facts + notes folders, relevance search
        ├── retrieval/      chunking, BM25, reranker client (research, notes, memory)
        ├── traces          JSONL record of every run
        ├── evals/          cases, checks, suite runner, comparisons
        └── models/         ModelProfile, presets, formatting, grammar, ModelClient
             ├── parsing/   splitter (tags->channels), toolcalls (formats), assembler
             └── providers/ transport only (OpenAI-compatible HTTP/SSE)
protocol/                   Message, ToolCall, ToolSpec, events: shared by all layers
```

## Data flow of one turn

1. A frontend calls `Agent.run(history)` (from `Harness.agent()`, which merges
   `[harness]` settings, the profile's `agent` overrides and per-call overrides).
2. Relevant memories/notes are looked up once for the user's message.
3. Per step, `ContextManager.compact` fits the history into the context window
   (shrink old tool outputs, then fold old turns into a cached summary, then
   drop). Every request must extend the previous one unchanged, so the server
   can reuse its KV cache for the prefix (the dominant cost on CPU): recalled
   memories are attached to the user message once (returned as
   `TurnComplete.user_message` for the frontend to store), plan reminders and
   loop hints are appended to the newest tool result and kept, a summary goes
   into the first kept user message rather than the system prompt, and
   notes like the step-limit nudge go last, as `user` messages named
   `harness` (they don't end the turn for reasoning replay).
4. `ModelClient.build_payload` renders messages for the profile's tool strategy:
   * **native**: OpenAI `tools`, `tool_calls`, `role: tool`; reasoning of the
     current turn is sent back as `reasoning_content` (interleaved thinking).
   * **template**: OpenAI message format, but the tool list goes into
     `chat_template_kwargs.tools` so the model's own template renders it while
     the server's tool parser stays off; the harness parses the calls (stop
     sequences from the profile end generation after a call).
   * **prompted**: tool schemas in the system prompt; calls/results as
     `<tool_call>` / `<tool_response>` text.
   For template/prompted, `models/grammar.py` adds a GBNF grammar describing the
   whole response (`reasoning? content tools?`) so calls are valid by
   construction; it is dropped automatically if the server rejects it.
5. The provider streams `RawDelta`s (content, reasoning, native tool-call
   fragments).
6. `ResponseAssembler` turns them into `ReasoningDelta` / `TextDelta` events and,
   at the end, a `Done` with the assembled `Message` (reasoning, content,
   tool calls). Tool-call markup never reaches the visible text stream.
7. If there are tool calls, `ToolRegistry.execute` runs them (in parallel,
   identical calls once), validating arguments first; results are appended as
   `role: tool` messages and the loop continues. A call to a `pure` tool that
   already ran with the same arguments this turn is answered with a pointer to
   the earlier result; three steps in a row with the same tool add a hint to
   batch the work. On the last allowed step the tools stay in the prompt but
   calls are disabled (`tool_choice: none`, or a text-only grammar).
8. A final answer may be checked by `Verifier` (`verify = auto|always`); if it
   finds real problems, the draft and the review are added (hidden from the
   final history) and the model revises.
9. `TurnComplete` carries the new messages for the frontend to persist; the
   trace writer records the run, including token usage with server-reported
   cache hits and prefill/decode times (`Usage.cached_tokens`, `prompt_ms`,
   `gen_ms`).

## Extension points

| Want to… | Do this |
|---|---|
| Support a new model family | Add a preset + regex in `models/presets.py` |
| Parse a new tool-call format | Add a pattern in `parsing/toolcalls.py` (+ a `TagRule` in `assembler.TOOL_TAGS` if it has an opening delimiter, to hide it while streaming) |
| Add a tool | `@tool` function in `tools/builtin/`, register in `BUILTIN_TOOLS` |
| Add external tools | `[mcp.servers.*]` in config |
| Add an inference backend that isn't OpenAI-compatible | Implement `providers.base.Provider` |
| Add a frontend | Consume `Agent.run()` events (see `cli/render.py`, `server/app.py`) |
| Tune a model | `[models.X] agent = {...}` / preset fields, then measure with `lmh eval run --set ...` and `lmh eval compare` |
| Add an eval case | Append a `Case` in `evals/cases.py` using the helpers in `evals/checks.py` |
| Another tool-call grammar | Add a format to `models/grammar.py` (`TOOL_FORMATS`) and set `tool_format` in the preset |

## Runner

`lmh_runner` is independent of the harness; the contract between them is the
OpenAI HTTP API plus `/runner/*` management routes. `ModelManager` owns
`LlamaServerBackend` processes (one per loaded model, on ports from
`base_port`), serialises loads with a lock, evicts LRU models beyond
`max_loaded` (waiting for in-flight requests), and optionally unloads idle
models. Helper models (`kind = "rerank" | "embedding"`) can be `pinned`: never
evicted and not counted against `max_loaded`. A free-VRAM check (`vram_check`)
refuses loads that would oversubscribe a GPU shared with other programs, and
GPU queries time out so a hung driver can't freeze the runner. Requests are
proxied byte-for-byte, so streaming and every
llama-server feature (grammars, `json_schema`, `chat_template_kwargs`,
`reasoning_format`, speculative decoding) pass straight through.
