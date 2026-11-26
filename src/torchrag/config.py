"""Typed, environment-driven configuration (12-factor style).

Every setting can be overridden with an environment variable prefixed with
``TORCHRAG_`` (e.g. ``TORCHRAG_VECTOR_BACKEND=qdrant``) or via a ``.env`` file.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TORCHRAG_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ------------------------------------------------------------------ runtime
    env: Literal["local", "dev", "staging", "prod"] = "local"
    log_level: str = "INFO"
    log_json: bool = True

    # --------------------------------------------------------------- embeddings
    embedding_backend: Literal["hf", "hashing"] = "hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=384, gt=0, description="Used by the hashing backend")
    embedding_batch_size: int = Field(default=32, gt=0)
    embedding_max_length: int = Field(default=256, gt=0)
    device: str = "auto"

    # ----------------------------------------------------------------- chunking
    chunk_size: int = Field(default=800, gt=50)
    chunk_overlap: int = Field(default=120, ge=0)

    # ------------------------------------------------------------ vector store
    vector_backend: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "documents"

    # ---------------------------------------------------------------- retrieval
    top_k: int = Field(default=5, gt=0, le=50)
    reranker_model: str | None = None  # e.g. cross-encoder/ms-marco-MiniLM-L-6-v2
    rerank_candidates: int = Field(default=20, gt=0)

    # ---------------------------------------------------------------------- LLM
    llm_backend: Literal["anthropic", "hf_local", "extractive"] = "extractive"
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    hf_llm_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_answer_tokens: int = Field(default=4096, gt=0)

    # ------------------------------------------------------------ object store
    storage_backend: Literal["local", "s3"] = "local"
    local_storage_dir: str = "./data/objects"
    s3_bucket: str = "torchrag-documents"
    s3_endpoint_url: str | None = None  # set to MinIO URL locally; omit for AWS S3
    s3_region: str = "us-east-1"

    # -------------------------------------------------------------------- queue
    queue_backend: Literal["inline", "redis"] = "inline"
    redis_url: str = "redis://localhost:6379/0"
    queue_name: str = "ingestion"
    job_timeout_s: int = Field(default=900, gt=0)
    job_max_retries: int = Field(default=3, ge=0)

    # ---------------------------------------------------------------------- API
    max_upload_mb: int = Field(default=20, gt=0)

    @model_validator(mode="after")
    def _check_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
