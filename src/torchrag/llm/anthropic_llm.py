"""Claude (Anthropic API) generation backend.

Uses the official async SDK, streaming for token-by-token responses, and the
server-side refusal fallback so a safety decline is transparently retried on
a fallback model instead of failing the user request.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import anthropic

from torchrag.errors import LLMError, LLMRefusalError

_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _text_of(message: Any) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


class AnthropicLLM:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        max_tokens: int = 4096,
        effort: str = "medium",
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        # Credentials resolved by the SDK (ANTHROPIC_API_KEY, profiles, WIF...).
        self.client = client or anthropic.AsyncAnthropic(max_retries=3)

    @property
    def name(self) -> str:
        return self.model

    def _request(self, system: str, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": self.effort},
            "betas": [_FALLBACK_BETA],
            "fallbacks": "default",
        }

    @staticmethod
    def _check(message: Any) -> None:
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None)
            raise LLMRefusalError(f"Model declined to answer (category={category})")

    async def generate(self, system: str, prompt: str) -> str:
        try:
            message = await self.client.beta.messages.create(**self._request(system, prompt))
        except anthropic.RateLimitError as exc:
            raise LLMError("LLM provider rate limit exceeded") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"LLM provider error ({exc.status_code})") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach LLM provider") from exc
        self._check(message)
        return _text_of(message)

    async def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        try:
            async with self.client.beta.messages.stream(**self._request(system, prompt)) as s:
                async for text in s.text_stream:
                    yield text
                final = await s.get_final_message()
        except anthropic.APIStatusError as exc:
            raise LLMError(f"LLM provider error ({exc.status_code})") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach LLM provider") from exc
        self._check(final)
