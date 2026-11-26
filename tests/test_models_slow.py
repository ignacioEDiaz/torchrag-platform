"""Integration tests with real pretrained weights. Run with ``pytest -m slow``."""

import pytest

pytestmark = pytest.mark.slow

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def embedder():  # type: ignore[no-untyped-def]
    from torchrag.embeddings.transformer import TransformerEmbedder

    return TransformerEmbedder(MODEL, device="cpu", batch_size=2)


def test_transformer_embedder_semantics(embedder) -> None:  # type: ignore[no-untyped-def]
    docs = embedder.embed_documents(
        ["Vectors are stored in a vector database.", "The cat sat on the mat.", "Short"]
    )
    assert docs.shape == (3, embedder.dim)
    q = embedder.embed_query("Where are embeddings kept?")
    scores = docs @ q
    assert scores.argmax().item() == 0


def test_batching_preserves_input_order(embedder) -> None:  # type: ignore[no-untyped-def]
    texts = ["a", "a much longer sentence about pytorch", "mid length text"]
    batched = embedder.embed_documents(texts)
    for i, t in enumerate(texts):
        single = embedder.embed_documents([t])[0]
        assert (batched[i] - single).abs().max() < 1e-4
