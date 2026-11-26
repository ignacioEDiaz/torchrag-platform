"""Vector store abstraction with two implementations.

* ``TorchVectorStore`` - exact cosine search with a single ``torch.matmul`` +
  ``topk``. Zero infra, great for tests and small corpora.
* ``QdrantVectorStore`` - production backend (HNSW index, payload filtering,
  horizontal scaling).
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import torch

from torchrag.domain import Chunk, ScoredChunk


@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], embeddings: torch.Tensor) -> None: ...

    def search(
        self, query: torch.Tensor, top_k: int, document_id: str | None = None
    ) -> list[ScoredChunk]: ...

    def delete_document(self, document_id: str) -> int: ...

    def count(self) -> int: ...

    def ping(self) -> bool: ...


def _validate(chunks: Sequence[Chunk], embeddings: torch.Tensor) -> None:
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError(
            f"Expected embeddings of shape ({len(chunks)}, dim), got {tuple(embeddings.shape)}"
        )


class TorchVectorStore:
    """Thread-safe in-memory store. Embeddings must be L2-normalised."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._lock = threading.RLock()
        self._matrix = torch.empty(0, dim, dtype=torch.float32)
        self._chunks: list[Chunk] = []
        self._index: dict[str, int] = {}

    def upsert(self, chunks: Sequence[Chunk], embeddings: torch.Tensor) -> None:
        _validate(chunks, embeddings)
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {embeddings.shape[1]}")
        emb = embeddings.detach().to(torch.float32).cpu()
        with self._lock:
            new_rows: list[torch.Tensor] = []
            for chunk, vector in zip(chunks, emb, strict=True):
                if chunk.id in self._index:  # update in place
                    row = self._index[chunk.id]
                    self._matrix[row] = vector
                    self._chunks[row] = chunk
                else:
                    self._index[chunk.id] = len(self._chunks) + len(new_rows)
                    new_rows.append(vector)
                    self._chunks.append(chunk)
            if new_rows:
                self._matrix = torch.cat([self._matrix, torch.stack(new_rows)])

    def search(
        self, query: torch.Tensor, top_k: int, document_id: str | None = None
    ) -> list[ScoredChunk]:
        with self._lock:
            if not self._chunks:
                return []
            scores = self._matrix @ query.to(torch.float32).flatten()
            if document_id is not None:
                mask = torch.tensor([c.document_id == document_id for c in self._chunks])
                scores = scores.masked_fill(~mask, float("-inf"))
            k = min(top_k, len(self._chunks))
            values, indices = torch.topk(scores, k)
            return [
                ScoredChunk(self._chunks[i], float(v))
                for v, i in zip(values.tolist(), indices.tolist(), strict=True)
                if v != float("-inf")
            ]

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.document_id != document_id]
            removed = len(self._chunks) - len(keep)
            if removed:
                self._matrix = self._matrix[keep] if keep else torch.empty(0, self.dim)
                self._chunks = [self._chunks[i] for i in keep]
                self._index = {c.id: i for i, c in enumerate(self._chunks)}
            return removed

    def count(self) -> int:
        return len(self._chunks)

    def ping(self) -> bool:
        return True


class QdrantVectorStore:
    def __init__(self, url: str, collection: str, dim: int, api_key: str | None = None) -> None:
        from qdrant_client import QdrantClient

        self.collection = collection
        self.dim = dim
        self.client = QdrantClient(url=url, api_key=api_key, timeout=30)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from qdrant_client import models

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            )
            self.client.create_payload_index(
                self.collection, "document_id", models.PayloadSchemaType.KEYWORD
            )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    @staticmethod
    def _doc_filter(document_id: str) -> Any:
        from qdrant_client import models

        return models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ]
        )

    def upsert(self, chunks: Sequence[Chunk], embeddings: torch.Tensor) -> None:
        from qdrant_client import models

        _validate(chunks, embeddings)
        points = [
            models.PointStruct(
                id=self._point_id(c.id),
                vector=v.tolist(),
                payload={
                    "chunk_id": c.id,
                    "document_id": c.document_id,
                    "index": c.index,
                    "text": c.text,
                    "metadata": c.metadata,
                },
            )
            for c, v in zip(chunks, embeddings.cpu(), strict=True)
        ]
        for start in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[start : start + 256], wait=True)

    def search(
        self, query: torch.Tensor, top_k: int, document_id: str | None = None
    ) -> list[ScoredChunk]:
        response = self.client.query_points(
            self.collection,
            query=query.flatten().tolist(),
            limit=top_k,
            with_payload=True,
            query_filter=self._doc_filter(document_id) if document_id else None,
        )
        results: list[ScoredChunk] = []
        for point in response.points:
            p = point.payload or {}
            chunk = Chunk(
                id=p["chunk_id"],
                document_id=p["document_id"],
                index=p["index"],
                text=p["text"],
                metadata=p.get("metadata", {}),
            )
            results.append(ScoredChunk(chunk, float(point.score)))
        return results

    def delete_document(self, document_id: str) -> int:
        from qdrant_client import models

        flt = self._doc_filter(document_id)
        existing = self.client.count(self.collection, count_filter=flt, exact=True).count
        if existing:
            self.client.delete(
                self.collection, points_selector=models.FilterSelector(filter=flt), wait=True
            )
        return int(existing)

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def ping(self) -> bool:
        try:
            self.client.get_collection(self.collection)
        except Exception:
            return False
        return True
