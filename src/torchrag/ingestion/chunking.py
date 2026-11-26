"""Recursive, structure-aware text chunking with overlap.

Splits on the coarsest separator first (paragraphs -> lines -> sentences ->
words) and greedily merges pieces up to ``chunk_size`` characters, carrying
``chunk_overlap`` characters of context into the next chunk so that facts that
straddle a boundary remain retrievable.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")

_MULTI_NEWLINE = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[ \t]+")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MULTI_NEWLINE.sub("\n\n", text).strip()


class RecursiveChunker:
    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def split(self, text: str) -> list[str]:
        text = normalize_text(text)
        if not text:
            return []
        return self._merge(self._split_recursive(text, self.separators))

    # ------------------------------------------------------------------ internals
    def _split_recursive(self, text: str, separators: Sequence[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:  # hard split as a last resort
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        sep, rest = separators[0], separators[1:]
        if sep not in text:
            return self._split_recursive(text, rest)

        parts = text.split(sep)
        pieces: list[str] = []
        for i, part in enumerate(parts):
            piece = part + sep if i < len(parts) - 1 else part  # keep the separator
            if not piece:
                continue
            if len(piece) > self.chunk_size:
                pieces.extend(self._split_recursive(piece, rest))
            else:
                pieces.append(piece)
        return pieces

    def _overlap_tail(self, text: str) -> str:
        if not self.chunk_overlap:
            return ""
        tail = text[-self.chunk_overlap :]
        # Start the overlap on a word boundary to avoid half-words.
        space = tail.find(" ")
        return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            if current and len(current) + len(piece) > self.chunk_size:
                chunks.append(current.strip())
                overlap = self._overlap_tail(current)
                current = overlap + piece if len(overlap) + len(piece) <= self.chunk_size else piece
            else:
                current += piece
        if current.strip():
            chunks.append(current.strip())
        return [c for c in chunks if c]
