"""Lightweight retrieval: chunking, BM25 ranking and optional neural reranking.

Used by the research tool, the notes search and automatic memory recall. Pure
Python and dependency-free; a reranker model served by llama-server
(``--reranking``, e.g. bge-reranker-v2-m3) sharpens the ordering when configured.
"""

from lmh.retrieval.bm25 import BM25, tokenize
from lmh.retrieval.chunking import Chunk, chunk_text
from lmh.retrieval.rerank import HTTPReranker, Ranker, Reranker

__all__ = ["BM25", "Chunk", "HTTPReranker", "Ranker", "Reranker", "chunk_text", "tokenize"]
