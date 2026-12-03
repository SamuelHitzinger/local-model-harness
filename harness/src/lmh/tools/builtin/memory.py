"""A tiny persistent memory the model can write to and search across sessions."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Annotated

from lmh.tools.base import ToolContext, ToolResult, tool


def _path(ctx: ToolContext):
    ctx.data_dir.mkdir(parents=True, exist_ok=True)
    return ctx.data_dir / "memory.jsonl"


@tool
async def remember(
    fact: Annotated[str, "A self-contained fact worth remembering for future conversations"],
    ctx: ToolContext,
    tags: Annotated[list[str], "Optional keywords"] = [],  # noqa: B006
) -> str:
    """Save a fact to long-term memory."""
    entry = {"fact": fact, "tags": tags, "at": datetime.now(UTC).isoformat(timespec="seconds")}
    with _path(ctx).open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return "Saved."


@tool
async def recall(
    query: Annotated[str, "Keywords to search memory for; empty returns the most recent facts"],
    ctx: ToolContext,
    limit: int = 10,
) -> ToolResult:
    """Search long-term memory for previously saved facts."""
    p = _path(ctx)
    if not p.exists():
        return ToolResult("Memory is empty.")
    entries = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]

    def score(e: dict) -> int:
        hay = (e["fact"] + " " + " ".join(e.get("tags", []))).lower()
        return sum(w in hay for w in words)

    if words:
        ranked = [e for e in sorted(entries, key=score, reverse=True) if score(e) > 0]
    else:
        ranked = list(reversed(entries))
    if not ranked:
        return ToolResult("No matching memories.")
    return ToolResult("\n".join(f"- {e['fact']} ({e['at']})" for e in ranked[:limit]))
