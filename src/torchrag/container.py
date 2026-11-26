"""Composition root: builds every component from ``Settings``.

All wiring lives here, so business logic depends only on small Protocols
(``Embedder``, ``VectorStore``, ``ObjectStore``, ``JobQueue``, ``LLM``) and
backends can be swapped through configuration alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from torchrag.config import Settings, get_settings
from torchrag.embeddings.base import Embedder
from torchrag.embeddings.hashing import HashingEmbedder
from torchrag.ingestion.chunking import RecursiveChunker
from torchrag.ingestion.pipeline import IngestionPipeline
from torchrag.llm.base import LLM
from torchrag.llm.extractive import ExtractiveLLM
from torchrag.queueing.jobs import InlineJobQueue, JobQueue, RedisJobQueue
from torchrag.rag.service import RAGService
from torchrag.retrieval.retriever import Reranker, Retriever
from torchrag.retrieval.vector_store import QdrantVectorStore, TorchVectorStore, VectorStore
from torchrag.storage.object_store import LocalObjectStore, ObjectStore, S3ObjectStore


@dataclass
class Container:
    settings: Settings
    embedder: Embedder
    vector_store: VectorStore
    object_store: ObjectStore
    pipeline: IngestionPipeline
    retriever: Retriever
    llm: LLM
    rag: RAGService
    queue: JobQueue


def build_embedder(s: Settings) -> Embedder:
    if s.embedding_backend == "hashing":
        return HashingEmbedder(dim=s.embedding_dim)
    from torchrag.embeddings.transformer import TransformerEmbedder

    return TransformerEmbedder(
        s.embedding_model,
        device=s.device,
        batch_size=s.embedding_batch_size,
        max_length=s.embedding_max_length,
    )


def build_vector_store(s: Settings, dim: int) -> VectorStore:
    if s.vector_backend == "qdrant":
        return QdrantVectorStore(s.qdrant_url, s.qdrant_collection, dim, api_key=s.qdrant_api_key)
    return TorchVectorStore(dim)


def build_object_store(s: Settings) -> ObjectStore:
    if s.storage_backend == "s3":
        return S3ObjectStore(s.s3_bucket, endpoint_url=s.s3_endpoint_url, region=s.s3_region)
    return LocalObjectStore(s.local_storage_dir)


def build_llm(s: Settings) -> LLM:
    if s.llm_backend == "anthropic":
        from torchrag.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM(s.anthropic_model, s.max_answer_tokens, effort=s.anthropic_effort)
    if s.llm_backend == "hf_local":
        from torchrag.llm.hf_local import LocalHFLLM

        return LocalHFLLM(s.hf_llm_model, device=s.device, max_new_tokens=s.max_answer_tokens)
    return ExtractiveLLM()


def build_reranker(s: Settings) -> Reranker | None:
    if not s.reranker_model:
        return None
    from torchrag.retrieval.reranker import CrossEncoderReranker

    return CrossEncoderReranker(s.reranker_model, device=s.device)


def build_container(settings: Settings) -> Container:
    embedder = build_embedder(settings)
    vector_store = build_vector_store(settings, embedder.dim)
    object_store = build_object_store(settings)
    pipeline = IngestionPipeline(
        object_store,
        RecursiveChunker(settings.chunk_size, settings.chunk_overlap),
        embedder,
        vector_store,
        embed_batch_size=settings.embedding_batch_size,
    )
    retriever = Retriever(
        embedder, vector_store, build_reranker(settings), settings.rerank_candidates
    )
    llm = build_llm(settings)
    queue: JobQueue = (
        RedisJobQueue(
            settings.redis_url,
            settings.queue_name,
            job_timeout_s=settings.job_timeout_s,
            max_retries=settings.job_max_retries,
        )
        if settings.queue_backend == "redis"
        else InlineJobQueue(pipeline)
    )
    return Container(
        settings=settings,
        embedder=embedder,
        vector_store=vector_store,
        object_store=object_store,
        pipeline=pipeline,
        retriever=retriever,
        llm=llm,
        rag=RAGService(retriever, llm),
        queue=queue,
    )


@lru_cache(maxsize=1)
def get_container() -> Container:
    return build_container(get_settings())
