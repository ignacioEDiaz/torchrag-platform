import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertConfig, BertModel

from torchrag.evaluation.metrics import mrr, recall_at_k, retrieval_report
from torchrag.training.losses import info_nce_loss
from torchrag.training.model import BiEncoder
from torchrag.training.trainer import TrainConfig, linear_warmup_schedule, train_biencoder


def test_info_nce_low_when_aligned_high_when_shuffled() -> None:
    x = torch.nn.functional.normalize(torch.randn(16, 32), dim=-1)
    aligned = info_nce_loss(x, x, temperature=0.05)
    shuffled = info_nce_loss(x, x.roll(1, dims=0), temperature=0.05)
    assert aligned < 0.1
    assert shuffled > aligned * 10


def test_retrieval_metrics() -> None:
    sim = torch.tensor([[0.9, 0.1, 0.0], [0.8, 0.5, 0.1], [0.1, 0.2, 0.3]])
    targets = torch.tensor([0, 1, 2])  # ranks: 1, 2, 1
    assert recall_at_k(sim, targets, 1) == pytest.approx(2 / 3)
    assert recall_at_k(sim, targets, 2) == 1.0
    assert mrr(sim, targets) == pytest.approx((1 + 0.5 + 1) / 3)


def test_warmup_schedule_shape() -> None:
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = linear_warmup_schedule(opt, warmup_steps=2, total_steps=10)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[1] <= 1.0
    assert lrs[-1] < lrs[2]


def _tiny_biencoder() -> BiEncoder:
    config = BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=32,
    )
    return BiEncoder(BertModel(config))


def test_training_loop_reduces_loss_and_improves_retrieval() -> None:
    torch.manual_seed(0)
    n, seq = 32, 8
    q_ids = torch.randint(1, 64, (n, seq))
    p_ids = q_ids.clone()
    p_ids[:, -2:] = torch.randint(1, 64, (n, 2))  # positives = noisy copy of the query
    mask = torch.ones(n, seq, dtype=torch.long)

    def collate(rows: list[tuple[torch.Tensor, ...]]) -> dict[str, torch.Tensor]:
        q, p = zip(*rows, strict=True)
        qs, ps = torch.stack(q), torch.stack(p)
        return {
            "q_input_ids": qs,
            "q_attention_mask": torch.ones_like(qs),
            "p_input_ids": ps,
            "p_attention_mask": torch.ones_like(ps),
        }

    loader = DataLoader(
        TensorDataset(q_ids, p_ids), batch_size=16, shuffle=True, collate_fn=collate
    )
    model = _tiny_biencoder()

    def eval_fn(m: torch.nn.Module) -> dict[str, float]:
        return retrieval_report(m(q_ids, mask), m(p_ids, mask), torch.arange(n), ks=(1,))

    model.eval()
    with torch.inference_mode():
        before = eval_fn(model)

    best_epochs: list[int] = []
    result = train_biencoder(
        model,
        loader,
        TrainConfig(epochs=8, lr=1e-3, warmup_ratio=0.1, use_amp=False),
        torch.device("cpu"),
        steps_per_epoch=len(loader),
        eval_fn=eval_fn,
        on_best=lambda _m, epoch: best_epochs.append(epoch),
    )
    losses = [h["train_loss"] for h in result.history]
    assert losses[-1] < losses[0]
    assert result.history[-1]["recall@1"] >= before["recall@1"]
    assert best_epochs  # checkpoint callback fired
    assert result.best_epoch == best_epochs[-1]
