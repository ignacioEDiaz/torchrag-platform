"""Self-hosted generation with a small instruction-tuned model on PyTorch.

Useful for air-gapped deployments or GPU nodes where calling an external API
is not an option. Generation runs in a worker thread so the event loop stays
responsive; streaming uses ``TextIteratorStreamer``.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from torchrag.device import resolve_device


class LocalHFLLM:
    def __init__(self, model_name: str, device: str = "auto", max_new_tokens: int = 512) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.max_new_tokens = max_new_tokens
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.model = model.to(self.device).eval()  # type: ignore[arg-type,unused-ignore]
        self._lock = threading.Lock()  # one generation at a time per model replica

    @property
    def name(self) -> str:
        return self.model_name

    def _inputs(self, system: str, prompt: str) -> dict[str, Any]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return dict(self.tokenizer(text, return_tensors="pt").to(self.device))

    def _generate_sync(self, system: str, prompt: str) -> str:
        inputs = self._inputs(system, prompt)
        with self._lock, torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    async def generate(self, system: str, prompt: str) -> str:
        return await asyncio.to_thread(self._generate_sync, system, prompt)

    async def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        inputs = self._inputs(system, prompt)

        def _run() -> None:
            with self._lock, torch.inference_mode():
                self.model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, streamer=streamer
                )

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        iterator = iter(streamer)
        sentinel = object()
        while (token := await asyncio.to_thread(next, iterator, sentinel)) is not sentinel:
            yield str(token)
        thread.join()
