from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable


@runtime_checkable
class LLM(Protocol):
    """Provider-agnostic text generation interface."""

    @property
    def name(self) -> str: ...

    async def generate(self, system: str, prompt: str) -> str: ...

    def stream(self, system: str, prompt: str) -> AsyncIterator[str]: ...
