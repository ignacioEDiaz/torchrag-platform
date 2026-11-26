"""Cross-encoder re-ranking: a second, more precise scoring stage.

The bi-encoder retrieves ``rerank_candidates`` chunks cheaply; the
cross-encoder then reads (query, chunk) pairs jointly and re-orders them.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from torchrag.device import resolve_device
from torchrag.domain import ScoredChunk


class CrossEncoderReranker:
    def __init__(
        self, model_name: str, device: str = "auto", batch_size: int = 16, max_length: int = 512
    ) -> None:
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        )

    @torch.inference_mode()
    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores: list[float] = []
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            enc = self.tokenizer(
                [query] * len(batch),
                [c.chunk.text for c in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            scores.extend(logits.view(len(batch), -1)[:, -1].float().cpu().tolist())
        ranked = sorted(
            (ScoredChunk(c.chunk, s) for c, s in zip(candidates, scores, strict=True)),
            key=lambda sc: sc.score,
            reverse=True,
        )
        return ranked[:top_k]
