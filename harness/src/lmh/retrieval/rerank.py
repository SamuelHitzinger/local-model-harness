"""Rank passages for a query: BM25 always, plus a reranker model when available."""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from lmh.retrieval.bm25 import BM25

log = logging.getLogger(__name__)


class Reranker(Protocol):
    async def scores(self, query: str, docs: list[str]) -> list[float]: ...


class HTTPReranker:
    """llama-server style ``POST {base_url}/rerank`` (also served by lmh-runner)."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout: float = 30.0,
    ) -> None:
        # Optional component: a slow reranker (cold load, busy GPU) shouldn't stall a
        # research call for minutes; on timeout the Ranker falls back to BM25.
        self.timeout = timeout
        self.http = http
        self.url = base_url.rstrip("/") + "/rerank"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def scores(self, query: str, docs: list[str]) -> list[float]:
        r = await self.http.post(
            self.url,
            json={"model": self.model, "query": query, "documents": docs, "top_n": len(docs)},
            headers=self.headers,
            timeout=self.timeout,
        )
        r.raise_for_status()
        out = [float("-inf")] * len(docs)
        for item in r.json().get("results", []):
            out[item["index"]] = float(item.get("relevance_score", item.get("score", 0.0)))
        return out


class Ranker:
    """BM25 prefilter, then (optionally) a reranker over the best candidates."""

    def __init__(self, reranker: Reranker | None = None, *, prefilter: int = 40) -> None:
        self.reranker = reranker
        self.prefilter = prefilter
        self.last_error: str | None = None

    async def rank(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
        """Return ``(doc_index, score)`` pairs, best first. Scores are not comparable
        between the BM25 and reranker paths; see :meth:`rank_scored`."""
        return (await self.rank_scored(query, docs))[0]

    async def rank_scored(
        self, query: str, docs: list[str]
    ) -> tuple[list[tuple[int, float]], bool]:
        """Like :meth:`rank`, plus whether *these* scores are reranker logits (the
        shared ``neural`` flag can change under concurrent calls)."""
        if not docs:
            return [], False
        bm = BM25(docs).scores(query)
        order = sorted(range(len(docs)), key=lambda i: bm[i], reverse=True)
        candidates = order[: self.prefilter]
        if self.reranker is not None:
            try:
                rs = await self.reranker.scores(query, [docs[i] for i in candidates])
                self.last_error = None
                ranked = sorted(zip(candidates, rs, strict=True), key=lambda x: x[1], reverse=True)
                return ranked, True
            except Exception as e:  # reranker down -> BM25 still works
                self.last_error = f"{type(e).__name__}: {e}"
                log.warning("reranker failed, using BM25: %s", self.last_error)
        return [(i, bm[i]) for i in candidates], False

    @property
    def neural(self) -> bool:
        return self.reranker is not None and self.last_error is None
