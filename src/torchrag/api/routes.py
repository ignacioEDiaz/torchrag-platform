from __future__ import annotations

import json
import re
import uuid
from collections.abc import AsyncIterator
from pathlib import PurePath

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response

from torchrag.api.schemas import (
    DeleteResponse,
    HealthResponse,
    JobStatusResponse,
    QueryRequest,
    QueryResponse,
    Source,
    UploadResponse,
)
from torchrag.container import Container
from torchrag.errors import JobNotFoundError
from torchrag.ingestion.loaders import SUPPORTED_EXTENSIONS, is_supported
from torchrag.queueing.jobs import IngestionJob

router = APIRouter()
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def _safe_filename(name: str | None) -> str:
    base = PurePath(name or "document.txt").name
    return _SAFE_NAME.sub("_", base)[:200] or "document.txt"


# ------------------------------------------------------------------ operations
@router.get("/healthz", response_model=HealthResponse, tags=["ops"])
async def liveness() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/readyz", response_model=HealthResponse, tags=["ops"])
async def readiness(c: Container = Depends(get_container)) -> JSONResponse:
    checks = {"vector_store": c.vector_store.ping(), "queue": c.queue.ping()}
    ready = all(checks.values())
    body = HealthResponse(status="ready" if ready else "degraded", checks=checks)
    return JSONResponse(body.model_dump(), status_code=200 if ready else 503)


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ------------------------------------------------------------------- documents
@router.post(
    "/v1/documents",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["documents"],
)
async def upload_document(
    file: UploadFile, c: Container = Depends(get_container)
) -> UploadResponse:
    filename = _safe_filename(file.filename)
    if not is_supported(filename):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    max_bytes = c.settings.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"Max upload size is {c.settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty file")

    document_id = uuid.uuid4().hex
    object_key = f"raw/{document_id}/{filename}"
    c.object_store.put(object_key, data, file.content_type or "application/octet-stream")
    job = IngestionJob(document_id=document_id, object_key=object_key, filename=filename)
    c.queue.enqueue(job)
    job_status = c.queue.status(job.job_id).status
    return UploadResponse(
        document_id=document_id, job_id=job.job_id, status=job_status, filename=filename
    )


@router.get("/v1/jobs/{job_id}", response_model=JobStatusResponse, tags=["documents"])
async def job_status(job_id: str, c: Container = Depends(get_container)) -> JobStatusResponse:
    try:
        s = c.queue.status(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found") from exc
    return JobStatusResponse(job_id=s.job_id, status=s.status, result=s.result, error=s.error)


@router.delete("/v1/documents/{document_id}", response_model=DeleteResponse, tags=["documents"])
async def delete_document(
    document_id: str, c: Container = Depends(get_container)
) -> DeleteResponse:
    removed = c.vector_store.delete_document(document_id)
    if not removed:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return DeleteResponse(document_id=document_id, chunks_deleted=removed)


# ----------------------------------------------------------------------- query
@router.post("/v1/query", response_model=QueryResponse, tags=["query"])
async def query(body: QueryRequest, c: Container = Depends(get_container)) -> QueryResponse:
    top_k = body.top_k or c.settings.top_k
    result = await c.rag.answer(body.question, top_k=top_k, document_id=body.document_id)
    return QueryResponse(
        answer=result.answer,
        model=result.model,
        sources=[Source.from_scored(i, s) for i, s in enumerate(result.sources, start=1)],
    )


@router.post("/v1/query/stream", tags=["query"])
async def query_stream(
    body: QueryRequest, c: Container = Depends(get_container)
) -> StreamingResponse:
    """Server-Sent Events: ``sources`` once, then ``token`` events, then ``done``."""
    top_k = body.top_k or c.settings.top_k

    async def events() -> AsyncIterator[str]:
        async for event in c.rag.stream_answer(body.question, top_k, body.document_id):
            if event.type == "sources":
                payload = [
                    Source.from_scored(i, s).model_dump()
                    for i, s in enumerate(event.sources or [], start=1)
                ]
            else:
                payload = {"text": event.text}  # type: ignore[assignment]
            yield f"event: {event.type}\ndata: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )
