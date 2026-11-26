import pytest

from torchrag.container import Container
from torchrag.errors import EmptyDocumentError, UnsupportedFileTypeError
from torchrag.ingestion.loaders import load_text


def test_loader_rejects_unsupported_types() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        load_text(b"\x00\x01", "malware.exe")


def test_loader_rejects_empty_documents() -> None:
    with pytest.raises(EmptyDocumentError):
        load_text(b"   \n ", "empty.txt")


def test_pipeline_end_to_end(container: Container, sample_doc: bytes) -> None:
    key = container.object_store.put("raw/doc1/guide.md", sample_doc)
    result = container.pipeline.run("doc1", key, "guide.md")

    assert result.num_chunks > 1
    assert container.vector_store.count() == result.num_chunks
    hits = container.retriever.retrieve("Which component stores the vectors?", top_k=3)
    assert hits
    assert all(h.chunk.document_id == "doc1" for h in hits)
    assert hits[0].chunk.metadata["filename"] == "guide.md"


def test_reingestion_is_idempotent(container: Container, sample_doc: bytes) -> None:
    key = container.object_store.put("raw/doc1/guide.md", sample_doc)
    first = container.pipeline.run("doc1", key, "guide.md")
    second = container.pipeline.run("doc1", key, "guide.md")
    assert first.num_chunks == second.num_chunks == container.vector_store.count()


def test_local_object_store_blocks_path_traversal(container: Container) -> None:
    with pytest.raises(ValueError, match="Invalid object key"):
        container.object_store.put("../../outside.txt", b"x")
