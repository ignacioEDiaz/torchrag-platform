"""Asynchronous job queue for ingestion.

The API only stores the raw file and enqueues a job; GPU/CPU-heavy embedding
work happens in horizontally scalable workers. ``RedisJobQueue`` (RQ) is used
in docker-compose / Kubernetes, ``InlineJobQueue`` runs jobs in-process.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from torchrag.errors import JobNotFoundError
from torchrag.ingestion.pipeline import IngestionPipeline

JobState = Literal["queued", "started", "finished", "failed", "deferred", "scheduled", "canceled"]

TASK_PATH = "torchrag.queueing.tasks.ingest_document"


@dataclass(frozen=True, slots=True)
class JobStatus:
    job_id: str
    status: str
    result: dict[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class IngestionJob:
    document_id: str
    object_key: str
    filename: str
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)


@runtime_checkable
class JobQueue(Protocol):
    def enqueue(self, job: IngestionJob) -> str: ...

    def status(self, job_id: str) -> JobStatus: ...

    def ping(self) -> bool: ...


class InlineJobQueue:
    """Executes jobs synchronously. For local development and tests."""

    def __init__(self, pipeline: IngestionPipeline) -> None:
        self.pipeline = pipeline
        self._jobs: dict[str, JobStatus] = {}

    def enqueue(self, job: IngestionJob) -> str:
        try:
            result = self.pipeline.run(job.document_id, job.object_key, job.filename)
            self._jobs[job.job_id] = JobStatus(job.job_id, "finished", result=result.to_dict())
        except Exception as exc:
            self._jobs[job.job_id] = JobStatus(job.job_id, "failed", error=str(exc))
        return job.job_id

    def status(self, job_id: str) -> JobStatus:
        if job_id not in self._jobs:
            raise JobNotFoundError(job_id)
        return self._jobs[job_id]

    def ping(self) -> bool:
        return True


class RedisJobQueue:
    def __init__(
        self,
        redis_url: str | None = None,
        queue_name: str = "ingestion",
        job_timeout_s: int = 900,
        max_retries: int = 3,
        connection: Any = None,
    ) -> None:
        from redis import Redis
        from rq import Queue

        self.connection = connection or Redis.from_url(redis_url or "redis://localhost:6379/0")
        self.queue = Queue(queue_name, connection=self.connection)
        self.job_timeout_s = job_timeout_s
        self.max_retries = max_retries

    def enqueue(self, job: IngestionJob) -> str:
        from rq import Retry

        retry = (
            Retry(max=self.max_retries, interval=[10, 30, 60][: self.max_retries])
            if self.max_retries
            else None
        )
        self.queue.enqueue(
            TASK_PATH,
            kwargs={
                "document_id": job.document_id,
                "object_key": job.object_key,
                "filename": job.filename,
            },
            job_id=job.job_id,
            job_timeout=self.job_timeout_s,
            result_ttl=7 * 24 * 3600,
            failure_ttl=7 * 24 * 3600,
            retry=retry,
        )
        return job.job_id

    def status(self, job_id: str) -> JobStatus:
        from rq.exceptions import NoSuchJobError
        from rq.job import Job

        try:
            rq_job = Job.fetch(job_id, connection=self.connection)
        except NoSuchJobError as exc:
            raise JobNotFoundError(job_id) from exc
        state = rq_job.get_status(refresh=True)
        state_str = getattr(state, "value", str(state))
        error = None
        if state_str == "failed":
            latest = rq_job.latest_result()
            exc_info = getattr(latest, "exc_string", None) if latest else None
            error = (exc_info or "failed").strip().splitlines()[-1]
        result = rq_job.return_value() if state_str == "finished" else None
        return JobStatus(job_id, state_str, result=result, error=error)

    def ping(self) -> bool:
        try:
            return bool(self.connection.ping())
        except Exception:
            return False
