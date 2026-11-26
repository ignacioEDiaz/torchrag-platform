import torch

from torchrag.embeddings.base import Embedder
from torchrag.embeddings.hashing import HashingEmbedder
from torchrag.embeddings.pooling import mean_pool


def test_hashing_embedder_satisfies_protocol() -> None:
    assert isinstance(HashingEmbedder(64), Embedder)


def test_embeddings_are_normalized_and_deterministic() -> None:
    emb = HashingEmbedder(128)
    a = emb.embed_documents(["PyTorch tensors on GPU", "Redis job queue"])
    b = emb.embed_documents(["PyTorch tensors on GPU", "Redis job queue"])
    assert a.shape == (2, 128)
    assert a.dtype == torch.float32
    torch.testing.assert_close(a.norm(dim=-1), torch.ones(2))
    torch.testing.assert_close(a, b)


def test_lexically_similar_texts_score_higher() -> None:
    emb = HashingEmbedder(512)
    q = emb.embed_query("how does the redis queue work")
    docs = emb.embed_documents(
        ["The ingestion queue is backed by Redis and RQ workers.", "Bananas are yellow fruit."]
    )
    scores = docs @ q
    assert scores[0] > scores[1]


def test_mean_pool_ignores_padding() -> None:
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    torch.testing.assert_close(mean_pool(hidden, mask), torch.tensor([[2.0, 2.0]]))


def test_mean_pool_handles_all_padding() -> None:
    out = mean_pool(torch.ones(1, 2, 3), torch.zeros(1, 2, dtype=torch.long))
    assert torch.isfinite(out).all()
