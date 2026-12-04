"""Code execution.

``python`` runs code in a throwaway Docker container (no network, memory/CPU
limits, workspace mounted at /work) when Docker is available - this matters
because web content the model reads could try to steer it. Set
``[tools.python] runtime = "local"`` to run with the host interpreter instead;
local runs require user approval unless ``auto_approve = true``.
"""

from __future__ import annotations

import ast
import asyncio
import re
import shutil
import sys
from typing import Annotated

from lmh.tools.base import ToolContext, ToolResult, tool

_MAX_OUT = 12000


def echo_last_expression(code: str) -> str:
    """Like a REPL / notebook cell: if the code ends with an expression, print its value.
    Small models often write ``len(s)`` instead of ``print(len(s))`` and get nothing back."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # let Python report it
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body[-1]
    value = last.value
    if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "print":
        return code
    expr = ast.get_source_segment(code, value)
    if expr is None:
        return code
    # Line breaks as Python counts them (str.splitlines also splits on \x0c, U+2028...).
    lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$", code)
    col = len(lines[last.lineno - 1].encode()[: last.col_offset].decode(errors="ignore"))
    start = sum(len(ln) for ln in lines[: last.lineno - 1]) + col  # col_offset is in bytes
    return (
        code[:start]
        + f"__lmh_value = ({expr})\nif __lmh_value is not None:\n    print(repr(__lmh_value))\n"
    )


async def _run(cmd: list[str], *, stdin: str | None, cwd: str, timeout: float) -> ToolResult:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=cwd,
    )
    try:
        out, _ = await asyncio.wait_for(
            proc.communicate(stdin.encode() if stdin is not None else None), timeout
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return ToolResult(f"Error: timed out after {timeout:.0f}s", True)
    text = out.decode(errors="replace")
    if len(text) > _MAX_OUT:
        text = text[:_MAX_OUT] + f"\n[truncated {len(text) - _MAX_OUT} chars]"
    if not text.strip() and proc.returncode == 0:
        text = "(no output - print() the values you need)"
    status = f"[exit code {proc.returncode}]"
    return ToolResult(f"{text}\n{status}".strip(), proc.returncode != 0)


@tool(timeout=180)
async def python(
    code: Annotated[str, "Python 3 source. Use print() to show results."],
    ctx: ToolContext,
) -> ToolResult:
    """Execute Python code and return what it prints (print() your result!). Use it for \
anything beyond a single arithmetic expression: dates and times, text processing, loops and \
search, data and statistics. Files in the working directory persist between calls."""
    cfg = ctx.config("python")
    runtime = cfg.get("runtime", "auto")
    timeout = float(cfg.get("timeout", 60))
    ctx.workspace.mkdir(parents=True, exist_ok=True)
    if runtime == "auto":
        runtime = "docker" if shutil.which("docker") else "local"

    code = echo_last_expression(code)
    if runtime == "docker":
        image = cfg.get("image", "python:3.13-slim")
        cmd = [
            "docker", "run", "--rm", "-i",
            "--network", "bridge" if cfg.get("network") else "none",
            "--memory", cfg.get("memory", "1g"), "--cpus", str(cfg.get("cpus", 2)),
            "--pids-limit", "256",
            "-v", f"{ctx.workspace.resolve()}:/work", "-w", "/work",
            image, "python", "-",
        ]  # fmt: skip
        return await _run(cmd, stdin=code, cwd=str(ctx.workspace), timeout=timeout)

    if not cfg.get("auto_approve") and not (
        ctx.approve and await ctx.approve("python (local, unsandboxed)", {"code": code})
    ):
        return ToolResult("Error: the user did not approve running local Python.", True)
    return await _run([sys.executable, "-"], stdin=code, cwd=str(ctx.workspace), timeout=timeout)


@tool(requires_approval=True, timeout=300)
async def shell(
    command: Annotated[str, "Shell command to run in the working directory"],
    ctx: ToolContext,
) -> ToolResult:
    """Run a shell command on the host (requires user approval)."""
    timeout = float(ctx.config("shell").get("timeout", 120))
    ctx.workspace.mkdir(parents=True, exist_ok=True)
    return await _run(["bash", "-lc", command], stdin=None, cwd=str(ctx.workspace), timeout=timeout)
