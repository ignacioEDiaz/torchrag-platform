"""Dependency-free embedder based on the signed hashing trick.

No model download, fully deterministic: ideal for unit tests, CI and offline
demos. Quality is far below a transformer encoder, but lexical overlap is
captured well enough for the pipeline to behave realistically.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import torch
import torch.nn.functional as F

_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashingEmbedder:
    def __init__(self, dim: int = 384, ngram_range: tuple[int, int] = (3, 4)) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self.ngram_range = ngram_range

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"hashing-{self._dim}"

    def _features(self, text: str) -> list[str]:
        tokens = [t.lower() for t in _TOKEN.findall(text)]
        feats = [f"w:{t}" for t in tokens]
        lo, hi = self.ngram_range
        for tok in tokens:
            padded = f"<{tok}>"
            for n in range(lo, hi + 1):
                feats.extend(f"c:{padded[i : i + n]}" for i in range(len(padded) - n + 1))
        return feats

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        sign = 1.0 if value & 1 else -1.0
        return (value >> 1) % self._dim, sign

    def embed_documents(self, texts: Sequence[str]) -> torch.Tensor:
        out = torch.zeros(len(texts), self._dim, dtype=torch.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                idx, sign = self._bucket(feat)
                out[row, idx] += sign
        return F.normalize(out, dim=-1)

    def embed_query(self, text: str) -> torch.Tensor:
        return self.embed_documents([text])[0]
