"""``research``: search, read several pages, and return only the passages that matter.

Small models struggle with raw web pages (long, noisy, mostly irrelevant). This
tool does the reading for them::

    search (1-3 queries) -> fetch top pages in parallel -> split into passages
    -> BM25 prefilter -> reranker model (if configured) -> best passages, cited

Settings (``[tools.research]``): ``max_pages`` (6), ``passages`` (8),
``per_source`` (3), ``fetch_timeout`` (12 s), ``results_per_query`` (6).
The reranker comes from ``[retrieval]`` in the config; without one, BM25 ranks.
"""

from __future__ import annotations

import asyncio
import re
from typing import Annotated, Any

from lmh.retrieval import Chunk, Ranker, chunk_text
from lmh.tools.base import ToolContext, ToolResult, tool
from lmh.tools.builtin.web import FetchError, fetch_text, search


@tool(timeout=120, pure=True)
async def research(
    question: Annotated[str, "The question to answer, as a full sentence"],
    ctx: ToolContext,
    queries: Annotated[
        list[str],
        "1-3 web search queries (different phrasings/languages); defaults to the question",
    ] = [],  # noqa: B006
) -> ToolResult:
    """Research a question on the web: searches, reads the top pages and returns the most
    relevant passages with numbered sources. Prefer this over web_search + fetch_url for
    factual questions. Cite sources as [n]."""
    cfg = ctx.config("research")
    max_pages = int(cfg.get("max_pages", 6))
    n_passages = int(cfg.get("passages", 8))
    per_source = int(cfg.get("per_source", 3))
    per_query = int(cfg.get("results_per_query", 6))
    timeout = float(cfg.get("fetch_timeout", 12))

    qs = [q.strip() for q in (queries or []) if q and q.strip()][:3] or [question]
    results = await asyncio.gather(*(search(ctx, q, per_query) for q in qs), return_exceptions=True)
    hits = _interleave([r for r in results if isinstance(r, list)])
    if not hits:
        errors = [str(r) for r in results if isinstance(r, BaseException)]
        return ToolResult(
            "No search results." + (f" Errors: {'; '.join(errors)}" if errors else ""),
            bool(errors),
        )
    sources = hits[:max_pages]

    pages = await asyncio.gather(
        *(fetch_text(ctx, s["url"], timeout=timeout) for s in sources), return_exceptions=True
    )
    chunks: list[Chunk] = []
    for i, (src, page) in enumerate(zip(sources, pages, strict=True)):
        if src.get("snippet"):
            chunks.append(Chunk(src["snippet"].strip(), i, src.get("title", ""), {"snippet": True}))
        if isinstance(page, tuple):
            src["url"] = page[0]
            chunks.extend(chunk_text(clean_markdown(page[1]), source=i))
        elif isinstance(page, FetchError | Exception):
            src["error"] = str(page)

    ranker: Ranker = ctx.services.get("ranker") or Ranker()
    query = question if len(qs) == 1 and qs[0] == question else f"{question}\n" + "; ".join(qs)
    ranked, neural = await ranker.rank_scored(query, [c.render() for c in chunks])

    # With a neural reranker (raw logits), passages far below zero are off-topic: skip
    # them once a few passages are in, so the model reads less noise and fewer tokens.
    floor = float(cfg.get("min_score", -6.0)) if neural else None
    min_passages = int(cfg.get("min_passages", 3))
    picked: list[Chunk] = []
    used: dict[int, int] = {}
    seen: set[str] = set()
    for idx, score in ranked:
        if floor is not None and score < floor and len(picked) >= min_passages:
            break
        c = chunks[idx]
        key = re.sub(r"\W+", "", c.text.lower())[:100]  # near-duplicates (mirrors, wikis)
        if used.get(c.source, 0) >= per_source or key in seen:
            continue
        picked.append(c)
        used[c.source] = used.get(c.source, 0) + 1
        seen.add(key)
        if len(picked) >= n_passages:
            break

    if not picked:  # nothing readable: an error, so a retry isn't treated as a repeat
        failed = ", ".join(s["url"] for s in sources if "error" in s)
        return ToolResult(
            "Found search results but could not read any of them"
            + (f" (failed: {failed})" if failed else "")
            + ". Try different queries or fetch_url a specific page.",
            True,
        )
    cited = sorted(used)
    number = {src: n for n, src in enumerate(cited, 1)}
    lines = [f"Research results for: {question}", "", "Sources:"]
    for src in cited:
        s = sources[src]
        lines.append(f"[{number[src]}] {s.get('title') or s['url']} - {s['url']}")
    lines += ["", "Passages (most relevant first):"]
    for c in picked:
        text = c.render()  # with its section heading: context for the passage
        text = text if len(text) <= 1200 else text[:1200] + " …"
        lines.append(f"[{number[c.source]}] {text}")
    failed = [s["url"] for s in sources if "error" in s]
    if failed:
        lines.append(f"\n(could not read: {', '.join(failed)})")
    lines.append("\nAnswer from these passages and cite them as [n]. If they don't answer the "
                 "question, research again with different queries or fetch_url a source.")  # fmt: skip
    return ToolResult("\n".join(lines))


_LINK = re.compile(r"!?\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)")


def clean_markdown(text: str) -> str:
    """Drop what costs tokens but carries no facts: link targets, images, footnote
    markers, HTML tags."""
    text = re.sub(r"<sup>.*?</sup>", "", text, flags=re.S)
    text = _LINK.sub(lambda m: m.group(1), text)
    text = re.sub(r"\[\d+\]|\[citation needed\]|\[edit\]", "", text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)
    return re.sub(r"[ \t]{2,}", " ", text)


def _interleave(result_lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Round-robin merge of several result lists, dropping duplicate URLs."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rank in range(max((len(r) for r in result_lists), default=0)):
        for results in result_lists:
            if rank < len(results):
                hit = results[rank]
                url = hit.get("url", "").rstrip("/")
                if url and url not in seen:
                    seen.add(url)
                    out.append(dict(hit))
    return out
