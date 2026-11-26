from __future__ import annotations

import torch


def resolve_device(device: str = "auto") -> torch.device:
    """Pick the best available accelerator unless one is requested explicitly."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
