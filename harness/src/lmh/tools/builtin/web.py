"""Web search and page fetching.

Search backends (``[tools.web_search] backend = ...``):

* ``searxng`` - self-hosted SearXNG (``url``), best quality, no rate limits
* ``ddgs``    - DuckDuckGo & co. via the ``ddgs`` package, no key needed
* ``brave``   - Brave Search API (``api_key`` or env ``BRAVE_API_KEY``)
* ``auto``    - searxng if a url is configured, else ddgs (default)
"""

from __future__ import annotations

import asyncio
import os
from typing import Annotated, Any

import httpx

from lmh.tools.base import ToolContext, ToolResult, tool

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)


@tool(timeout=60, pure=True)
async def web_search(
    query: Annotated[str, "Search query. Be specific; include names, dates, versions."],
    ctx: ToolContext,
    max_results: Annotated[int, "Number of results (1-20)"] = 6,
) -> ToolResult:
    """Search the web. Returns titles, URLs and snippets. Use fetch_url to read a result in full."""
    results = await search(ctx, query, max(1, min(int(max_results), 20)))
    if not results:
        return ToolResult(f"No results for {query!r}.")
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}\n    {r['url']}\n    {r.get('snippet', '').strip()}")
    return ToolResult("\n".join(lines))


async def search(ctx: ToolContext, query: str, n: int) -> list[dict[str, Any]]:
    """Run a web search with the configured backend: [{title, url, snippet}]."""
    cfg = ctx.config("web_search")
    backend = cfg.get("backend", "auto")
    if backend == "auto":
        backend = "searxng" if cfg.get("url") else "ddgs"
    if backend == "searxng":
        return await _searxng(ctx.http, cfg["url"], query, n)
    if backend == "brave":
        key = cfg.get("api_key") or os.environ.get("BRAVE_API_KEY", "")
        return await _brave(ctx.http, key, query, n)
    return await asyncio.to_thread(_ddgs, query, n, cfg.get("region", "wt-wt"))


async def _searxng(http: httpx.AsyncClient, url: str, query: str, n: int) -> list[dict[str, Any]]:
    r = await http.get(
        url.rstrip("/") + "/search",
        params={"q": query, "format": "json"},
        headers={"User-Agent": USER_AGENT},
    )
    r.raise_for_status()
    return [
        {"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")}
        for x in r.json().get("results", [])[:n]
    ]


async def _brave(http: httpx.AsyncClient, key: str, query: str, n: int) -> list[dict[str, Any]]:
    if not key:
        raise RuntimeError("Brave backend needs tools.web_search.api_key or BRAVE_API_KEY")
    r = await http.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": n},
        headers={"X-Subscription-Token": key, "Accept": "application/json"},
    )
    r.raise_for_status()
    return [
        {"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("description", "")}
        for x in r.json().get("web", {}).get("results", [])[:n]
    ]


def _ddgs(query: str, n: int, region: str) -> list[dict[str, Any]]:
    from ddgs import DDGS

    return [
        {"title": x.get("title", ""), "url": x.get("href", ""), "snippet": x.get("body", "")}
        for x in DDGS().text(query, region=region, max_results=n)
    ]


@tool(timeout=60, pure=True)
async def fetch_url(
    url: Annotated[str, "Absolute http(s) URL to read"],
    ctx: ToolContext,
    start: Annotated[int, "Character offset to continue reading from"] = 0,
    max_chars: Annotated[int, "Maximum characters to return"] = 8000,
) -> ToolResult:
    """Fetch a web page and return its main content as Markdown (boilerplate removed)."""
    if not url.startswith(("http://", "https://")):
        return ToolResult("Error: url must start with http:// or https://", True)
    try:
        final_url, text = await fetch_text(ctx, url)
    except FetchError as e:
        return ToolResult(f"Error: {e}", True)

    total = len(text)
    max_chars = max(500, min(int(max_chars), 40000))
    chunk = text[start : start + max_chars]
    header = f"# {final_url}\n"
    if start + max_chars < total:
        chunk += (
            f"\n\n[showing characters {start}-{start + len(chunk)} of {total}; "
            f"call fetch_url again with start={start + max_chars} to continue]"
        )
    return ToolResult(header + chunk)


class FetchError(RuntimeError):
    pass


async def fetch_text(ctx: ToolContext, url: str, *, timeout: float = 30.0) -> tuple[str, str]:
    """Download a page and return ``(final_url, main text as markdown)``."""
    try:
        r = await ctx.http.get(
            url, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=timeout
        )
    except httpx.HTTPError as e:
        raise FetchError(f"{type(e).__name__} fetching {url}") from e
    if r.status_code >= 400:
        raise FetchError(f"HTTP {r.status_code} fetching {url}")
    ctype = r.headers.get("content-type", "")
    if "html" in ctype or not ctype:
        return str(r.url), await asyncio.to_thread(_html_to_markdown, r.text, str(r.url))
    if ctype.startswith("text/") or "json" in ctype or "xml" in ctype:
        return str(r.url), r.text
    raise FetchError(f"unsupported content type {ctype!r} at {url}")


def _html_to_markdown(html: str, url: str) -> str:
    import trafilatura

    text = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_links=True,
        include_tables=True,
        favor_recall=True,
    )
    if text:
        return text
    # Fallback: crude tag strip.
    import re

    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()
