from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class Embedder(Protocol):
    """Maps text to L2-normalised ``float32`` CPU tensors of shape ``(n, dim)``."""

    @property
    def dim(self) -> int: ...

    @property
    def name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> torch.Tensor: ...

    def embed_query(self, text: str) -> torch.Tensor: ...
