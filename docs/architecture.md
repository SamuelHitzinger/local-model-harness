# Architecture

The harness is a stack of small layers with one-directional dependencies.
Each layer can be replaced or extended without touching the others.

```
cli/  server/              frontends: render events, translate wire formats
   └── app.Harness         wiring: config -> providers, profiles, tools, MCP, agents
        ├── agent/          loop: model -> tool calls -> results -> ... -> answer
        │    └── context    keep history inside the context window
        ├── tools/          Tool, @tool, ToolRegistry, builtin/, (mcp/ adapts MCP tools)
        └── models/         ModelProfile, presets, formatting (native|prompted), ModelClient
             ├── parsing/   splitter (tags->channels), toolcalls (formats), assembler
             └── providers/ transport only (OpenAI-compatible HTTP/SSE)
protocol/                   Message, ToolCall, ToolSpec, events: shared by all layers
```

## Data flow of one turn

1. A frontend calls `Agent.run(history)`.
2. `ContextManager.fit` trims history to the profile's context window.
3. `ModelClient.build_payload` renders messages for the profile's tool strategy:
   * **native**: OpenAI `tools`, `tool_calls`, `role: tool`; reasoning of the
     current turn is sent back as `reasoning_content` (interleaved thinking).
   * **template**: OpenAI message format, but the tool list goes into
     `chat_template_kwargs.tools` so the model's own template renders it while
     the server's tool parser stays off; the harness parses the calls (stop
     sequences from the profile end generation after a call).
   * **prompted**: tool schemas in the system prompt; calls/results as
     `<tool_call>` / `<tool_response>` text.
4. The provider streams `RawDelta`s (content, reasoning, native tool-call
   fragments).
5. `ResponseAssembler` turns them into `ReasoningDelta` / `TextDelta` events and,
   at the end, a `Done` with the assembled `Message` (reasoning, content,
   tool calls). Tool-call markup never reaches the visible text stream.
6. If there are tool calls, `ToolRegistry.execute` runs them (in parallel),
   validating arguments first; results are appended as `role: tool` messages
   and the loop continues. On the last allowed step the model is told to answer.
7. `TurnComplete` carries the new messages for the frontend to persist.

## Extension points

| Want to… | Do this |
|---|---|
| Support a new model family | Add a preset + regex in `models/presets.py` |
| Parse a new tool-call format | Add a pattern in `parsing/toolcalls.py` (+ a `TagRule` in `assembler.TOOL_TAGS` if it has an opening delimiter, to hide it while streaming) |
| Add a tool | `@tool` function in `tools/builtin/`, register in `BUILTIN_TOOLS` |
| Add external tools | `[mcp.servers.*]` in config |
| Add an inference backend that isn't OpenAI-compatible | Implement `providers.base.Provider` |
| Add a frontend | Consume `Agent.run()` events (see `cli/render.py`, `server/app.py`) |
| Smarter context handling | Add a strategy beside `agent/context.py` (e.g. summarisation) |

## Runner

`lmh_runner` is independent of the harness; the contract between them is the
OpenAI HTTP API plus `/runner/*` management routes. `ModelManager` owns
`LlamaServerBackend` processes (one per loaded model, on ports from
`base_port`), serialises loads with a lock, evicts LRU models beyond
`max_loaded` (waiting for in-flight requests), and optionally unloads idle
models. Requests are proxied byte-for-byte, so streaming and every
llama-server feature (grammars, `json_schema`, `chat_template_kwargs`,
`reasoning_format`, speculative decoding) pass straight through.
