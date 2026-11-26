import itertools

import pytest

from torchrag.ingestion.chunking import RecursiveChunker, normalize_text


def test_normalize_collapses_whitespace() -> None:
    assert normalize_text("a  \t b\r\n\n\n\nc  ") == "a b\n\nc"


def test_short_text_is_single_chunk() -> None:
    assert RecursiveChunker(100, 10).split("Hello world.") == ["Hello world."]


def test_empty_text_returns_no_chunks() -> None:
    assert RecursiveChunker(100, 10).split("   \n\n ") == []


@pytest.mark.parametrize(("size", "overlap"), [(120, 0), (200, 40), (500, 100)])
def test_chunks_respect_max_size(size: int, overlap: int) -> None:
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = RecursiveChunker(size, overlap).split(text)
    assert len(chunks) > 1
    assert all(len(c) <= size for c in chunks)


def test_overlap_carries_context_between_chunks() -> None:
    sentences = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = RecursiveChunker(200, 60).split(sentences)
    for prev, nxt in itertools.pairwise(chunks):
        tail_words = prev.split()[-3:]
        assert any(w in nxt for w in tail_words)


def test_all_content_is_preserved() -> None:
    words = [f"token{i}" for i in range(500)]
    chunks = RecursiveChunker(150, 0).split(" ".join(words))
    joined = " ".join(chunks)
    assert all(w in joined for w in words)


def test_unbreakable_text_is_hard_split() -> None:
    chunks = RecursiveChunker(100, 0).split("x" * 350)
    assert [len(c) for c in chunks] == [100, 100, 100, 50]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="chunk_"):
        RecursiveChunker(size, overlap)
