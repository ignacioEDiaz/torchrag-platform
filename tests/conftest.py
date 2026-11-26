from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from torchrag.api.main import create_app
from torchrag.config import Settings
from torchrag.container import Container, build_container

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        embedding_backend="hashing",
        embedding_dim=256,
        vector_backend="memory",
        storage_backend="local",
        local_storage_dir=str(tmp_path / "objects"),
        queue_backend="inline",
        llm_backend="extractive",
        chunk_size=300,
        chunk_overlap=50,
        log_json=False,
        log_level="WARNING",
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def container(settings: Settings) -> Container:
    return build_container(settings)


@pytest.fixture
def client(container: Container) -> Iterator[TestClient]:
    with TestClient(create_app(container=container)) as c:
        yield c


@pytest.fixture
def sample_doc() -> bytes:
    return (SAMPLE_DIR / "cloud_native_rag.md").read_bytes()
