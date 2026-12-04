"""Persistent memory tools: save facts, search facts, search the user's notes."""

from __future__ import annotations

from typing import Annotated

from lmh.memory import MemoryStore
from lmh.tools.base import ToolContext, ToolResult, tool


def _store(ctx: ToolContext) -> MemoryStore:
    store = ctx.services.get("memory")
    if isinstance(store, MemoryStore):
        return store
    return MemoryStore(ctx.data_dir, ranker=ctx.services.get("ranker"))


@tool
async def remember(
    fact: Annotated[str, "A self-contained fact worth remembering for future conversations"],
    ctx: ToolContext,
    tags: Annotated[list[str], "Optional keywords"] = [],  # noqa: B006
) -> str:
    """Save a fact to long-term memory (e.g. user preferences, names, decisions)."""
    _store(ctx).add(fact, tags)
    return "Saved."


@tool
async def recall(
    query: Annotated[str, "What to look for; empty returns the most recent facts"],
    ctx: ToolContext,
    limit: int = 10,
) -> ToolResult:
    """Search long-term memory for previously saved facts."""
    store = _store(ctx)
    if not query.strip():
        facts = store.facts()[-limit:]
        if not facts:
            return ToolResult("Memory is empty.")
        return ToolResult("\n".join(f"- {store.fact_text(e)}" for e in reversed(facts)))
    hits = await store.search(query, k=limit, notes=False)
    if not hits:
        return ToolResult("No matching memories." if store.facts() else "Memory is empty.")
    return ToolResult("\n".join(f"- {h.text}" for h in hits))


@tool(pure=True)
async def search_notes(
    query: Annotated[str, "What to look for in the user's notes and documents"],
    ctx: ToolContext,
    limit: Annotated[int, "Number of passages (1-10)"] = 5,
) -> ToolResult:
    """Search the user's own notes/documents (configured knowledge folders)."""
    store = _store(ctx)
    if not store.knowledge_dirs:
        return ToolResult("No notes folders are configured ([retrieval] knowledge_dirs).", True)
    hits = await store.search(query, k=max(1, min(int(limit), 10)), facts=False)
    if not hits:
        return ToolResult("No matching notes.")
    return ToolResult("\n\n".join(f"[{h.source}] {h.text}" for h in hits))
