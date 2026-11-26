"""Prometheus metrics. Scraped from ``GET /metrics``."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter(
    "torchrag_http_requests_total", "HTTP requests", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "torchrag_http_request_duration_seconds", "HTTP request latency", ["method", "route"]
)
DOCUMENTS_INGESTED = Counter("torchrag_documents_ingested_total", "Documents ingested", ["status"])
CHUNKS_INGESTED = Counter("torchrag_chunks_ingested_total", "Chunks written to the vector store")
INGESTION_LATENCY = Histogram(
    "torchrag_ingestion_duration_seconds",
    "End-to-end ingestion latency per document",
    buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)
STAGE_LATENCY = Histogram(
    "torchrag_stage_duration_seconds", "Latency per pipeline stage", ["stage"]
)
