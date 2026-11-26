import fakeredis
import pytest

from torchrag.container import Container
from torchrag.errors import JobNotFoundError
from torchrag.queueing.jobs import TASK_PATH, IngestionJob, RedisJobQueue


@pytest.fixture
def queue() -> RedisJobQueue:
    return RedisJobQueue(queue_name="test-ingestion", connection=fakeredis.FakeRedis())


def test_enqueue_creates_queued_job(queue: RedisJobQueue) -> None:
    job = IngestionJob(document_id="d1", object_key="raw/d1/a.md", filename="a.md")
    job_id = queue.enqueue(job)

    assert job_id == job.job_id
    assert queue.status(job_id).status == "queued"
    assert queue.queue.count == 1
    rq_job = queue.queue.fetch_job(job_id)
    assert rq_job.func_name == TASK_PATH
    assert rq_job.kwargs == {"document_id": "d1", "object_key": "raw/d1/a.md", "filename": "a.md"}
    assert rq_job.retries_left == 3


def test_unknown_job_raises(queue: RedisJobQueue) -> None:
    with pytest.raises(JobNotFoundError):
        queue.status("nope")


def test_ping(queue: RedisJobQueue) -> None:
    assert queue.ping() is True


def test_worker_executes_ingestion_job(
    queue: RedisJobQueue, container: Container, sample_doc: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full async path: enqueue -> RQ worker -> pipeline -> vector store -> job result."""
    from rq import SimpleWorker
    from rq.timeouts import TimerDeathPenalty

    import torchrag.container

    monkeypatch.setattr(torchrag.container, "get_container", lambda: container)
    key = container.object_store.put("raw/d1/guide.md", sample_doc)
    job_id = queue.enqueue(IngestionJob(document_id="d1", object_key=key, filename="guide.md"))

    class _Worker(SimpleWorker):
        death_penalty_class = TimerDeathPenalty  # portable (no SIGALRM on Windows)

    _Worker([queue.queue], connection=queue.connection).work(burst=True)

    status = queue.status(job_id)
    assert status.status == "finished", status.error
    assert status.result is not None
    assert status.result["num_chunks"] == container.vector_store.count() > 0
