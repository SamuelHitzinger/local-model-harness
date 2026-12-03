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

    def config(self, tool_name: str) -> dict[str, Any]:
        return self.settings.get(tool_name, {})


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


class ToolArgumentError(ValueError):
    pass


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]
    requires_approval: bool = False
    timeout: float = 120.0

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
    ) -> None:
        self.fn = fn
        self.name = name or fn.__name__
        self.description = (description or inspect.getdoc(fn) or self.name).strip()
        self.requires_approval = requires_approval
        self.timeout = timeout
        self._wants_ctx, self._model = _signature_model(fn, self.name)
        schema = self._model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        self.parameters = schema

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return dict(self._model.model_validate(args))
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or 'arguments'}: {err['msg']}"
                for err in e.errors()
            )
            raise ToolArgumentError(f"Invalid arguments for {self.name}: {problems}") from e

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> str | ToolResult:
        kwargs = dict(args)
        if self._wants_ctx:
            kwargs["ctx"] = ctx
        result = self.fn(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result if isinstance(result, ToolResult | str) else str(result)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
    timeout: float = 120.0,
) -> Any:
    """Decorator turning a typed function into a :class:`FunctionTool`."""

    def wrap(f: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(
            f,
            name=name,
            description=description,
            requires_approval=requires_approval,
            timeout=timeout,
        )

    return wrap(fn) if fn is not None else wrap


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
