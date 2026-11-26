from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from torchrag.embeddings.pooling import mean_pool


class BiEncoder(nn.Module):
    """Wraps any HF encoder (``AutoModel``) into a sentence embedding model."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return F.normalize(mean_pool(hidden, attention_mask), dim=-1)

    def save_pretrained(self, path: str | Path, tokenizer: Any = None) -> None:
        """Saves in HF format so ``TORCHRAG_EMBEDDING_MODEL=<path>`` serves it directly."""
        self.encoder.save_pretrained(str(path))  # type: ignore[operator]
        if tokenizer is not None:
            tokenizer.save_pretrained(str(path))
