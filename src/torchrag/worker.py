"""RQ worker process: ``python -m torchrag.worker``.

Models are loaded once in the parent process before jobs are consumed, so
each forked job inherits them (copy-on-write) instead of reloading weights.
Scale horizontally by running more replicas.
"""

from __future__ import annotations

from redis import Redis
from rq import Worker

from torchrag.config import get_settings
from torchrag.container import get_container
from torchrag.logging_config import configure_logging, get_logger


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log = get_logger(__name__)

    container = get_container()  # warm-up: load embedding model, connect to stores
    log.info(
        "worker_starting",
        queue=settings.queue_name,
        embedder=container.embedder.name,
        vector_backend=settings.vector_backend,
    )
    connection = Redis.from_url(settings.redis_url)
    Worker([settings.queue_name], connection=connection).work(with_scheduler=True)


if __name__ == "__main__":
    main()
