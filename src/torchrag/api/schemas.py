from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from torchrag.domain import ScoredChunk


class UploadResponse(BaseModel):
    document_id: str
    job_id: str
    status: str
    filename: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    result: dict[str, Any] | None = None
    error: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    document_id: str | None = Field(default=None, description="Restrict search to one document")


class Source(BaseModel):
    index: int
    document_id: str
    chunk_id: str
    filename: str | None
    score: float
    text: str

    @classmethod
    def from_scored(cls, index: int, sc: ScoredChunk) -> Source:
        return cls(
            index=index,
            document_id=sc.chunk.document_id,
            chunk_id=sc.chunk.id,
            filename=sc.chunk.metadata.get("filename"),
            score=round(sc.score, 4),
            text=sc.chunk.text,
        )


class QueryResponse(BaseModel):
    answer: str
    model: str
    sources: list[Source]


class DeleteResponse(BaseModel):
    document_id: str
    chunks_deleted: int


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, bool] = Field(default_factory=dict)
