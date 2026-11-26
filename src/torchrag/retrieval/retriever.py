from __future__ import annotations

from typing import Protocol

from torchrag.domain import ScoredChunk
from torchrag.embeddings.base import Embedder
from torchrag.observability import STAGE_LATENCY
from torchrag.retrieval.vector_store import VectorStore


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


class Retriever:
    """Dense retrieval + optional cross-encoder re-ranking."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

    def retrieve(self, query: str, top_k: int, document_id: str | None = None) -> list[ScoredChunk]:
        with STAGE_LATENCY.labels("embed_query").time():
            q = self.embedder.embed_query(query)
        n_candidates = max(top_k, self.rerank_candidates) if self.reranker else top_k
        with STAGE_LATENCY.labels("vector_search").time():
            candidates = self.store.search(q, n_candidates, document_id=document_id)
        if self.reranker is None:
            return candidates[:top_k]
        with STAGE_LATENCY.labels("rerank").time():
            return self.reranker.rerank(query, candidates, top_k)
