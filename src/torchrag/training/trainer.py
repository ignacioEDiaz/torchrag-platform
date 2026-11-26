"""Framework-free PyTorch training loop for the bi-encoder.

Includes the things you expect in production training code: seeding,
AdamW with decoupled weight decay, linear warmup/decay, gradient
accumulation, gradient clipping, mixed precision (CUDA), per-epoch
evaluation and best-checkpoint selection.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from torchrag.logging_config import get_logger
from torchrag.training.losses import info_nce_loss

log = get_logger(__name__)

Batch = dict[str, torch.Tensor]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    epochs: int = 3
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    temperature: float = 0.05
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    use_amp: bool = True
    seed: int = 42


@dataclass
class TrainResult:
    history: list[dict[str, float]] = field(default_factory=list)
    best_metric: float = -math.inf
    best_epoch: int = -1


def linear_warmup_schedule(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> LambdaLR:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return LambdaLR(optimizer, factor)


def _param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim < 2 or "norm" in name.lower() else decay).append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def train_biencoder(
    model: nn.Module,
    train_loader: Iterable[Batch],
    config: TrainConfig,
    device: torch.device,
    steps_per_epoch: int,
    eval_fn: Callable[[nn.Module], dict[str, float]] | None = None,
    metric_for_best: str = "recall@1",
    on_best: Callable[[nn.Module, int], None] | None = None,
) -> TrainResult:
    """Each batch must contain ``q_input_ids``, ``q_attention_mask``,
    ``p_input_ids`` and ``p_attention_mask``."""
    seed_everything(config.seed)
    model.to(device)
    optimizer = AdamW(_param_groups(model, config.weight_decay), lr=config.lr)
    total_steps = math.ceil(steps_per_epoch / config.grad_accum_steps) * config.epochs
    scheduler = linear_warmup_schedule(
        optimizer, int(total_steps * config.warmup_ratio), total_steps
    )
    use_amp = config.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    result = TrainResult()

    for epoch in range(config.epochs):
        model.train()
        running, n_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                q = model(batch["q_input_ids"], batch["q_attention_mask"])
                p = model(batch["p_input_ids"], batch["p_attention_mask"])
            loss = info_nce_loss(q.float(), p.float(), config.temperature)
            scaler.scale(loss / config.grad_accum_steps).backward()

            if (step + 1) % config.grad_accum_steps == 0 or step + 1 == steps_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            n_batches += 1

        record: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": running / max(1, n_batches),
        }
        if eval_fn is not None:
            model.eval()
            with torch.inference_mode():
                record.update(eval_fn(model))
            metric = record.get(metric_for_best, -record["train_loss"])
            if metric > result.best_metric:
                result.best_metric, result.best_epoch = metric, epoch
                if on_best is not None:
                    on_best(model, epoch)
        result.history.append(record)
        log.info("epoch_end", **record)
    return result
