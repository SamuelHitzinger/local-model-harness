"""File tools, confined to the workspace directory."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from lmh.tools.base import ToolContext, ToolResult, tool


def _resolve(ctx: ToolContext, path: str) -> Path:
    root = ctx.workspace.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise PermissionError(f"{path!r} is outside the workspace")
    return target


@tool
async def read_file(
    path: Annotated[str, "Path relative to the workspace"],
    ctx: ToolContext,
    offset: Annotated[int, "First line to read (1-based)"] = 1,
    limit: Annotated[int, "Maximum number of lines"] = 400,
) -> ToolResult:
    """Read a text file from the workspace, with line numbers."""
    p = _resolve(ctx, path)
    if not p.is_file():
        return ToolResult(f"Error: {path} does not exist or is not a file", True)
    lines = p.read_text(errors="replace").splitlines()
    start = max(offset, 1) - 1
    chunk = lines[start : start + limit]
    body = "\n".join(f"{i:>5}\t{line}" for i, line in enumerate(chunk, start + 1))
    more = len(lines) - (start + len(chunk))
    if more > 0:
        body += f"\n[{more} more lines; use offset={start + len(chunk) + 1}]"
    return ToolResult(body or "(empty file)")


@tool
async def write_file(
    path: Annotated[str, "Path relative to the workspace"],
    content: Annotated[str, "Full new file content"],
    ctx: ToolContext,
) -> str:
    """Create or overwrite a file in the workspace."""
    p = _resolve(ctx, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Wrote {len(content)} characters to {path}"


@tool
async def edit_file(
    path: Annotated[str, "Path relative to the workspace"],
    old: Annotated[str, "Exact text to replace (must occur exactly once)"],
    new: Annotated[str, "Replacement text"],
    ctx: ToolContext,
) -> ToolResult:
    """Replace one exact occurrence of a string in a workspace file."""
    p = _resolve(ctx, path)
    text = p.read_text()
    count = text.count(old)
    if count != 1:
        return ToolResult(f"Error: expected exactly one match, found {count}", True)
    p.write_text(text.replace(old, new, 1))
    return ToolResult(f"Edited {path}")


@tool
async def list_files(
    ctx: ToolContext,
    path: Annotated[str, "Directory relative to the workspace"] = ".",
    pattern: Annotated[str, "Glob pattern, e.g. '**/*.py'"] = "*",
) -> ToolResult:
    """List files in the workspace."""
    base = _resolve(ctx, path)
    if not base.exists():
        return ToolResult(f"Error: {path} does not exist", True)
    root = ctx.workspace.resolve()
    entries = sorted(base.glob(pattern))[:500]
    lines = [
        f"{e.relative_to(root)}{'/' if e.is_dir() else ''}"
        + ("" if e.is_dir() else f"  ({e.stat().st_size} bytes)")
        for e in entries
    ]
    return ToolResult("\n".join(lines) or "(no matches)")
