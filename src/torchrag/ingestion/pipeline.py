"""Ingestion pipeline: extract -> clean/chunk -> embed -> load.

Idempotent by design: chunk ids are deterministic and previous vectors for
the document are removed first, so a retried job never duplicates data.
"""

from __future__ import annotations

import time

from torchrag.domain import Chunk, IngestionResult, chunk_id_for
from torchrag.embeddings.base import Embedder
from torchrag.ingestion.chunking import RecursiveChunker
from torchrag.ingestion.loaders import load_text
from torchrag.logging_config import get_logger
from torchrag.observability import (
    CHUNKS_INGESTED,
    DOCUMENTS_INGESTED,
    INGESTION_LATENCY,
    STAGE_LATENCY,
)
from torchrag.retrieval.vector_store import VectorStore
from torchrag.storage.object_store import ObjectStore

log = get_logger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        object_store: ObjectStore,
        chunker: RecursiveChunker,
        embedder: Embedder,
        vector_store: VectorStore,
        embed_batch_size: int = 64,
    ) -> None:
        self.object_store = object_store
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.embed_batch_size = embed_batch_size

    def run(self, document_id: str, object_key: str, filename: str) -> IngestionResult:
        start = time.perf_counter()
        bound = log.bind(document_id=document_id, filename=filename)
        try:
            with STAGE_LATENCY.labels("extract").time():
                text = load_text(self.object_store.get(object_key), filename)
            with STAGE_LATENCY.labels("chunk").time():
                pieces = self.chunker.split(text)
            chunks = [
                Chunk(
                    id=chunk_id_for(document_id, i),
                    document_id=document_id,
                    index=i,
                    text=piece,
                    metadata={"filename": filename, "object_key": object_key},
                )
                for i, piece in enumerate(pieces)
            ]
            self.vector_store.delete_document(document_id)
            for start_idx in range(0, len(chunks), self.embed_batch_size):
                batch = chunks[start_idx : start_idx + self.embed_batch_size]
                with STAGE_LATENCY.labels("embed").time():
                    vectors = self.embedder.embed_documents([c.text for c in batch])
                with STAGE_LATENCY.labels("load").time():
                    self.vector_store.upsert(batch, vectors)
        except Exception:
            DOCUMENTS_INGESTED.labels("failed").inc()
            bound.exception("ingestion_failed")
            raise

        duration = time.perf_counter() - start
        DOCUMENTS_INGESTED.labels("succeeded").inc()
        CHUNKS_INGESTED.inc(len(chunks))
        INGESTION_LATENCY.observe(duration)
        bound.info("ingestion_succeeded", chunks=len(chunks), duration_s=round(duration, 3))
        return IngestionResult(document_id, filename, len(chunks), len(text), duration)
