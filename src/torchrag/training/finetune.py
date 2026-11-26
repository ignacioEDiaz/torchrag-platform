"""Fine-tune the retrieval embedding model on domain (query, passage) pairs.

    python -m torchrag.training.finetune \
        --train data/sample/train_pairs.jsonl --eval data/sample/eval_pairs.jsonl \
        --base-model sentence-transformers/all-MiniLM-L6-v2 --output checkpoints/minilm-domain

The best checkpoint is saved in HF format, so it can be served right away with
``TORCHRAG_EMBEDDING_BACKEND=hf TORCHRAG_EMBEDDING_MODEL=checkpoints/minilm-domain``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from torchrag.device import resolve_device
from torchrag.evaluation.metrics import retrieval_report
from torchrag.logging_config import configure_logging, get_logger
from torchrag.training.data import PairCollator, PairDataset
from torchrag.training.model import BiEncoder
from torchrag.training.trainer import TrainConfig, train_biencoder


def _encode(
    model: nn.Module, tokenizer: object, texts: list[str], device: torch.device
) -> torch.Tensor:
    out = []
    for i in range(0, len(texts), 64):
        enc = tokenizer(  # type: ignore[operator]
            texts[i : i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(device)
        out.append(model(enc["input_ids"], enc["attention_mask"]).cpu())
    return torch.cat(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--eval", type=Path, default=None)
    p.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--output", type=Path, default=Path("checkpoints/embedder"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    configure_logging(json=False)
    log = get_logger(__name__)
    args = parse_args(argv)
    device = resolve_device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = BiEncoder(AutoModel.from_pretrained(args.base_model))
    train_ds = PairDataset.from_jsonl(args.train)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_ds) > args.batch_size,  # keep batch size (= #negatives) constant
        collate_fn=PairCollator(tokenizer),
    )

    eval_fn = None
    if args.eval:
        eval_ds = PairDataset.from_jsonl(args.eval)
        queries = [q for q, _ in eval_ds.pairs]
        corpus = [p for _, p in eval_ds.pairs]
        targets = torch.arange(len(eval_ds))

        def eval_fn(m: nn.Module) -> dict[str, float]:
            return retrieval_report(
                _encode(m, tokenizer, queries, device),
                _encode(m, tokenizer, corpus, device),
                targets,
            )

        model.to(device).eval()
        with torch.inference_mode():
            log.info("baseline_eval", **eval_fn(model))

    args.output.mkdir(parents=True, exist_ok=True)

    def save_best(m: nn.Module, epoch: int) -> None:
        m.save_pretrained(args.output, tokenizer)  # type: ignore[operator]
        log.info("checkpoint_saved", epoch=epoch, path=str(args.output))

    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        temperature=args.temperature,
        grad_accum_steps=args.grad_accum,
        seed=args.seed,
    )
    result = train_biencoder(
        model,
        loader,
        config,
        device,
        steps_per_epoch=len(loader),
        eval_fn=eval_fn,
        on_best=save_best,
    )
    if eval_fn is None:
        save_best(model, config.epochs - 1)
    (args.output / "training_history.json").write_text(json.dumps(result.history, indent=2))
    log.info("training_done", best_epoch=result.best_epoch, best_metric=result.best_metric)


if __name__ == "__main__":
    main()
