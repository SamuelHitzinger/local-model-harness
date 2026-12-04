from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ToolMode = Literal["auto", "native", "prompted", "template", "off"]
KeepReasoning = Literal["none", "current_turn", "all"]


class Sampling(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    presence_penalty: float | None = None
    max_tokens: int | None = None
    seed: int | None = None

    def merged(self, other: Sampling | None) -> Sampling:
        if other is None:
            return self
        data = self.model_dump()
        data.update({k: v for k, v in other.model_dump().items() if v is not None})
        return Sampling(**data)

    def to_payload(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class ModelProfile(BaseModel):
    """How to talk to one model. All fields except name/provider/model have defaults."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Name used inside the harness (and exposed by its API).")
    provider: str = Field(description="Key of the provider in config.")
    model: str = Field(description="Model id as the provider knows it.")
    preset: str | None = Field(None, description="Family preset; auto-detected if unset.")

    # --- tool calling -------------------------------------------------------
    tool_mode: ToolMode = Field(
        "auto",
        description=(
            "native: send tools via the API and let the server's chat template handle them. "
            "prompted: describe tools in the system prompt and parse calls from text. "
            "template: pass tools to the model's own chat template (chat_template_kwargs) "
            "but parse calls in the harness; for llama-server run with --special when its "
            "built-in parser can't handle the model. "
            "auto: native, falling back to prompted if the server rejects tools; text "
            "tool calls are parsed in every mode."
        ),
    )
    tool_format: str | None = Field(
        None,
        description=(
            "The model's own tool-call syntax ('apertus' or 'hermes'), used by the template "
            "strategy to build an output grammar. Prompted strategy always uses 'hermes'."
        ),
    )
    grammar: bool = Field(
        True,
        description=(
            "Constrain sampling with a GBNF grammar (llama.cpp) for template/prompted tool "
            "strategies so tool calls are always well-formed: valid JSON, known tool names, "
            "schema-typed arguments. Free text is unaffected. Disabled automatically if the "
            "server rejects it."
        ),
    )
    # --- reasoning ----------------------------------------------------------
    reasoning_tags: list[tuple[str, str]] = Field(default_factory=lambda: [("<think>", "</think>")])
    reasoning_starts_open: bool = Field(
        False, description="The chat template opens the reasoning block in the prompt."
    )
    thinking: bool | None = Field(
        None,
        description="Enable/disable thinking for hybrid models (sent as chat_template_kwargs).",
    )
    reasoning_effort: str | None = Field(None, description="e.g. low/medium/high for gpt-oss.")
    keep_reasoning: KeepReasoning = Field(
        "current_turn",
        description=(
            "Which past reasoning to send back. current_turn keeps reasoning across the tool "
            "calls of the ongoing turn (needed for interleaved thinking) but drops it after."
        ),
    )
    # --- generation ---------------------------------------------------------
    sampling: Sampling = Field(default_factory=Sampling)
    context_window: int = 16384
    max_output_tokens: int | None = Field(
        8192,
        description=(
            "Default cap on tokens per model call when sampling.max_tokens is unset "
            "(bounds runaway generations; None = up to the server)."
        ),
    )
    schema_hints: bool = Field(
        False,
        description=(
            "Copy schema details the chat template drops (integer, ranges, item enums, "
            "nested fields) into parameter descriptions (template and native tool modes)."
        ),
    )
    stop_repetition: bool = Field(
        True,
        description="Cut a response whose tail is one block repeated over and over.",
    )
    system_prompt: str | None = None
    stop: list[str] = Field(default_factory=list)
    extra_body: dict[str, Any] = Field(
        default_factory=dict, description="Merged verbatim into every request payload."
    )
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    # --- harness behaviour ----------------------------------------------------
    agent: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Per-model overrides of the agent settings in [harness] (plan, auto_memory, "
            "summarize, verify, verify_rounds, max_steps, system_prompt_extra, ...)."
        ),
    )
