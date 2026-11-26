"""Core domain objects shared across the pipeline, retrieval and API layers."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any


def chunk_id_for(document_id: str, index: int) -> str:
    """Deterministic chunk id -> re-ingesting a document is idempotent."""
    return hashlib.sha256(f"{document_id}:{index}".encode()).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_id: str
    index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class IngestionResult:
    document_id: str
    filename: str
    num_chunks: int
    num_characters: int
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Answer:
    answer: str
    sources: list[ScoredChunk]
    model: str
