from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce_loss(
    queries: torch.Tensor,
    positives: torch.Tensor,
    temperature: float = 0.05,
    symmetric: bool = True,
) -> torch.Tensor:
    """Contrastive loss with in-batch negatives (a.k.a. MultipleNegativesRanking).

    For a batch of ``B`` (query, positive) pairs, every other positive in the
    batch acts as a negative for a given query, giving ``B - 1`` negatives per
    example for free. Inputs must be L2-normalised ``(B, dim)`` tensors.
    """
    if queries.shape != positives.shape:
        raise ValueError("queries and positives must have the same shape")
    logits = queries @ positives.T / temperature
    labels = torch.arange(queries.size(0), device=queries.device)
    loss = F.cross_entropy(logits, labels)
    if symmetric:
        loss = (loss + F.cross_entropy(logits.T, labels)) / 2
    return loss
