import pytest
import torch
import torch.nn.functional as F

from torchrag.domain import Chunk, chunk_id_for
from torchrag.retrieval.vector_store import TorchVectorStore, VectorStore


def _chunks(doc: str, n: int) -> list[Chunk]:
    return [Chunk(chunk_id_for(doc, i), doc, i, f"{doc}-{i}") for i in range(n)]


@pytest.fixture
def store() -> TorchVectorStore:
    return TorchVectorStore(dim=4)


def test_satisfies_protocol(store: TorchVectorStore) -> None:
    assert isinstance(store, VectorStore)


def test_search_returns_best_match_first(store: TorchVectorStore) -> None:
    store.upsert(_chunks("a", 4), torch.eye(4))
    hits = store.search(torch.tensor([0.0, 0.0, 1.0, 0.0]), top_k=2)
    assert hits[0].chunk.index == 2
    assert hits[0].score == pytest.approx(1.0)
    assert len(hits) == 2


def test_upsert_same_id_replaces(store: TorchVectorStore) -> None:
    chunks = _chunks("a", 2)
    store.upsert(chunks, torch.eye(4)[:2])
    store.upsert(chunks[:1], torch.eye(4)[3:4])
    assert store.count() == 2
    hits = store.search(torch.eye(4)[3], top_k=1)
    assert hits[0].chunk.id == chunks[0].id


def test_filter_by_document(store: TorchVectorStore) -> None:
    store.upsert(_chunks("a", 2) + _chunks("b", 2), F.normalize(torch.rand(4, 4), dim=-1))
    hits = store.search(torch.rand(4), top_k=10, document_id="b")
    assert {h.chunk.document_id for h in hits} == {"b"}
    assert len(hits) == 2


def test_delete_document(store: TorchVectorStore) -> None:
    store.upsert(_chunks("a", 2) + _chunks("b", 2), torch.eye(4))
    assert store.delete_document("a") == 2
    assert store.count() == 2
    assert all(h.chunk.document_id == "b" for h in store.search(torch.ones(4), top_k=10))
    assert store.delete_document("missing") == 0


def test_shape_validation(store: TorchVectorStore) -> None:
    with pytest.raises(ValueError, match="shape"):
        store.upsert(_chunks("a", 2), torch.eye(4))
    with pytest.raises(ValueError, match="dim"):
        store.upsert(_chunks("a", 2), torch.ones(2, 3))


def test_empty_store_search(store: TorchVectorStore) -> None:
    assert store.search(torch.ones(4), top_k=3) == []
