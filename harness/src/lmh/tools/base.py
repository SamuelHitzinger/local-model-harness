from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, get_args, get_origin, get_type_hints

import httpx
from pydantic import BaseModel, Field, ValidationError, create_model

from lmh.protocol.messages import ToolSpec

ApprovalFn = Callable[[str, dict[str, Any]], Awaitable[bool]]


@dataclass
class ToolContext:
    """Shared resources handed to every tool invocation."""

    workspace: Path
    data_dir: Path
    http: httpx.AsyncClient
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Asked before running tools marked ``requires_approval``. None = deny.
    approve: ApprovalFn | None = None
    # Shared harness services (e.g. "ranker" for retrieval), set by the Harness.
    services: dict[str, Any] = field(default_factory=dict)
    # Scratch state for the current agent run (e.g. the plan); reset per run.
    run_state: dict[str, Any] = field(default_factory=dict)

    def config(self, tool_name: str) -> dict[str, Any]:
        return self.settings.get(tool_name, {})


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


class ToolArgumentError(ValueError):
    """Bad arguments; ``params`` names the offending top-level parameters (if known)."""

    def __init__(self, message: str, params: list[str] | None = None) -> None:
        super().__init__(message)
        self.params = params or []


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]
    requires_approval: bool = False
    timeout: float = 120.0
    # Same arguments -> same result and no side effects (within one turn). The agent
    # answers a repeated identical call from the earlier result instead of re-running it.
    pure: bool = False

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        """Validate/coerce arguments. Raise ToolArgumentError with a model-readable message."""
        return args

    @abstractmethod
    async def run(self, args: dict[str, Any], ctx: ToolContext) -> str | ToolResult: ...


class FunctionTool(Tool):
    """A Tool backed by a typed (async or sync) Python function."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        requires_approval: bool = False,
        timeout: float = 120.0,
        pure: bool = False,
    ) -> None:
        self.fn = fn
        self.pure = pure
        self.name = name or fn.__name__
        self.description = (description or inspect.getdoc(fn) or self.name).strip()
        self.requires_approval = requires_approval
        self.timeout = timeout
        self._wants_ctx, self._model = _signature_model(fn, self.name)
        self.parameters = clean_schema(self._model.model_json_schema())

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return dict(self._model.model_validate(args))
        except ValidationError as e:
            errors = e.errors()
            problems = "; ".join(_problem(err) for err in errors)
            params = list(dict.fromkeys(str(err["loc"][0]) for err in errors if err["loc"]))
            raise ToolArgumentError(f"Invalid arguments for {self.name}: {problems}", params) from e

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> str | ToolResult:
        kwargs = dict(args)
        if self._wants_ctx:
            kwargs["ctx"] = ctx
        result = self.fn(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result if isinstance(result, ToolResult | str) else str(result)


def _problem(err: Any) -> str:
    where = ".".join(map(str, err["loc"])) or "arguments"
    text = f"{where}: {err['msg']}"
    if err.get("type") not in ("missing", "extra_forbidden") and "input" in err:
        got = repr(err["input"])
        text += f" (got {got[:60] + '...' if len(got) > 60 else got})"
    return text


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
    timeout: float = 120.0,
    pure: bool = False,
) -> Any:
    """Decorator turning a typed function into a :class:`FunctionTool`."""

    def wrap(f: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(
            f,
            name=name,
            description=description,
            requires_approval=requires_approval,
            timeout=timeout,
            pure=pure,
        )

    return wrap(fn) if fn is not None else wrap


def clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline ``$ref``s and drop pydantic ``title``s: chat templates (and small models)
    handle flat, self-contained schemas much better."""
    defs = schema.get("$defs", {})

    def walk(node: Any, depth: int = 0) -> Any:
        if isinstance(node, list):
            return [walk(x, depth) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node and depth < 8:
            target = defs.get(node["$ref"].split("/")[-1])
            if target is not None:
                merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
                return walk(merged, depth + 1)
        return {k: walk(v, depth) for k, v in node.items() if k not in ("title", "$defs")}

    return walk(schema)


def _signature_model(fn: Callable[..., Any], name: str) -> tuple[bool, type[BaseModel]]:
    hints = get_type_hints(fn, include_extras=True)
    fields: dict[str, Any] = {}
    wants_ctx = False
    for pname, param in inspect.signature(fn).parameters.items():
        hint = hints.get(pname, Any)
        if pname == "ctx" or hint is ToolContext:
            wants_ctx = True
            continue
        description = None
        if get_origin(hint) is Annotated:
            base, *meta = get_args(hint)
            description = next((m for m in meta if isinstance(m, str)), None)
            hint = base
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[pname] = (hint, Field(default, description=description))
    model = create_model(f"{name}_args", **fields)  # type: ignore[call-overload]
    return wants_ctx, model
