"""Zero-dependency baseline "LLM": returns the most relevant retrieved passage.

Lets the whole platform run offline (CI, demos without API keys) while
exercising exactly the same code paths as a real generator.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

_DOC = re.compile(r'<document index="(\d+)"[^>]*>\s*(.*?)\s*</document>', re.DOTALL)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class ExtractiveLLM:
    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    @property
    def name(self) -> str:
        return "extractive-baseline"

    async def generate(self, system: str, prompt: str) -> str:
        docs = _DOC.findall(prompt)
        if not docs:
            return "I could not find relevant information in the indexed documents."
        index, text = docs[0]
        sentences = [s for s in _SENTENCE.split(text) if s.strip()]
        summary = " ".join(sentences[: self.max_sentences])
        return f"{summary} [{index}]"

    async def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        answer = await self.generate(system, prompt)
        for word in answer.split(" "):
            yield word + " "
