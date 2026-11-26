from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class PairDataset(Dataset[tuple[str, str]]):
    """(query, positive passage) pairs loaded from JSONL: ``{"query": .., "positive": ..}``."""

    def __init__(self, pairs: Sequence[tuple[str, str]]) -> None:
        self.pairs = list(pairs)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> PairDataset:
        pairs = []
        with Path(path).open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if "query" not in row or "positive" not in row:
                    raise ValueError(f"{path}:{line_no} must contain 'query' and 'positive'")
                pairs.append((row["query"], row["positive"]))
        return cls(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.pairs[idx]


class PairCollator:
    def __init__(self, tokenizer: Any, max_length: int = 256) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _tok(self, texts: list[str], prefix: str) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        return {
            f"{prefix}_input_ids": enc["input_ids"],
            f"{prefix}_attention_mask": enc["attention_mask"],
        }

    def __call__(self, batch: list[tuple[str, str]]) -> dict[str, torch.Tensor]:
        queries, positives = zip(*batch, strict=True)
        return {**self._tok(list(queries), "q"), **self._tok(list(positives), "p")}
