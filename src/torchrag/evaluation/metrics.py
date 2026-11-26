"""Retrieval metrics computed with vectorised torch ops.

Convention: ``similarity[i, j]`` is the score of query ``i`` vs. candidate
``j`` and the single relevant candidate for query ``i`` is ``targets[i]``.
"""

from __future__ import annotations

import torch


def _ranks(similarity: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """1-based rank of the relevant candidate for each query."""
    target_scores = similarity.gather(1, targets.view(-1, 1))
    return (similarity > target_scores).sum(dim=1) + 1


def recall_at_k(similarity: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    return float((_ranks(similarity, targets) <= k).float().mean())


def mrr(similarity: torch.Tensor, targets: torch.Tensor) -> float:
    return float((1.0 / _ranks(similarity, targets).float()).mean())


def retrieval_report(
    query_emb: torch.Tensor,
    corpus_emb: torch.Tensor,
    targets: torch.Tensor,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    sim = query_emb @ corpus_emb.T
    report = {f"recall@{k}": recall_at_k(sim, targets, k) for k in ks}
    report["mrr"] = mrr(sim, targets)
    return report
