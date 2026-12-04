from __future__ import annotations

import ast
import math
import operator
import re
from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from lmh.tools.base import ToolResult, tool

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}  # fmt: skip
_NAMES = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_NAMES.update(abs=abs, round=round, min=min, max=max, sum=sum)


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 10000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _NAMES:
        return _NAMES[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _NAMES:
        return _NAMES[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, ast.List | ast.Tuple):
        return [_eval(e) for e in node.elts]  # type: ignore[return-value]
    raise ValueError(
        f"unsupported expression ({type(node).__name__}). The calculator only evaluates "
        "numbers, operators and math functions; use the python tool for dates, text or "
        "anything else"
    )


@tool(pure=True)
def calculator(
    expression: Annotated[
        str, "Numeric expression, e.g. 'sqrt(2) * (3 + 4)**2' or 'factorial(5) / 3'"
    ],
) -> ToolResult:
    """Evaluate one numeric expression exactly: + - * / // % ** (or ^), parentheses and math
    functions (sqrt, log, sin, factorial, ...). Use it instead of mental arithmetic. Numbers
    only: use python for anything else (dates, text, loops, several steps)."""
    # Calculator notation: 3! -> factorial(3), 2^10 -> 2**10.
    expr = re.sub(r"(\d+)!", r"factorial(\1)", expression).replace("^", "**")
    try:
        return ToolResult(repr(_eval(ast.parse(expr, mode="eval"))))
    except SyntaxError:
        return ToolResult(
            f"Error: {expression!r} is not a valid numeric expression. Write plain math "
            "such as 'sqrt(2) * (3 + 4)**2'; use python for anything else.",
            True,
        )
    except Exception as e:
        return ToolResult(f"Error: {e}", True)


@tool
def current_datetime(
    timezone: Annotated[str, "IANA timezone, e.g. 'Europe/Zurich'"] = "UTC",
) -> str:
    """Current date and time. Use it to resolve 'today', 'latest', 'this year', etc."""
    now = datetime.now(ZoneInfo(timezone))
    return now.strftime(f"%A, %Y-%m-%d %H:%M:%S ({timezone}, UTC%z)")
