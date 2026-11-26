"""Transformer bi-encoder implemented directly on PyTorch + HF ``transformers``.

Features: length-sorted dynamic batching (less padding = faster), mixed
precision on GPU, ``torch.inference_mode`` and mean pooling. Works with any
HF encoder, including checkpoints produced by ``torchrag.training.finetune``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from torchrag.device import resolve_device
from torchrag.embeddings.pooling import mean_pool
from torchrag.logging_config import get_logger

log = get_logger(__name__)


class TransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 256,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix

        log.info("loading_embedding_model", model=model_name, device=str(self.device))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self._dim = int(self.model.config.hidden_size)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return self.model_name

    @torch.inference_mode()
    def _encode(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.empty(0, self._dim)

        # Sort by length so each batch has similar-sized sequences, then restore order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        use_amp = self.device.type == "cuda"
        chunks: list[torch.Tensor] = []
        for start in range(0, len(order), self.batch_size):
            batch = [texts[i] for i in order[start : start + self.batch_size]]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                hidden = self.model(**enc).last_hidden_state
            pooled = mean_pool(hidden.float(), enc["attention_mask"])
            chunks.append(F.normalize(pooled, dim=-1).cpu())

        sorted_embeddings = torch.cat(chunks)
        result = torch.empty_like(sorted_embeddings)
        result[torch.tensor(order)] = sorted_embeddings
        return result

    def embed_documents(self, texts: Sequence[str]) -> torch.Tensor:
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> torch.Tensor:
        return self._encode([self.query_prefix + text])[0]
