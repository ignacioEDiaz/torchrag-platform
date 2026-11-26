from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from torchrag.domain import Answer, ScoredChunk
from torchrag.llm.base import LLM
from torchrag.observability import STAGE_LATENCY
from torchrag.rag.prompts import SYSTEM_PROMPT, build_prompt
from torchrag.retrieval.retriever import Retriever

NO_CONTEXT_ANSWER = "I could not find relevant information in the indexed documents."


@dataclass(frozen=True, slots=True)
class StreamEvent:
    type: Literal["sources", "token", "done"]
    sources: list[ScoredChunk] | None = None
    text: str = ""


class RAGService:
    def __init__(self, retriever: Retriever, llm: LLM, min_score: float = 0.0) -> None:
        self.retriever = retriever
        self.llm = llm
        self.min_score = min_score

    async def _retrieve(
        self, question: str, top_k: int, document_id: str | None
    ) -> list[ScoredChunk]:
        # Retrieval is CPU/GPU-bound torch code: keep it off the event loop.
        hits = await asyncio.to_thread(self.retriever.retrieve, question, top_k, document_id)
        return [h for h in hits if h.score >= self.min_score]

    async def answer(self, question: str, top_k: int = 5, document_id: str | None = None) -> Answer:
        sources = await self._retrieve(question, top_k, document_id)
        if not sources:
            return Answer(NO_CONTEXT_ANSWER, [], self.llm.name)
        with STAGE_LATENCY.labels("generate").time():
            text = await self.llm.generate(SYSTEM_PROMPT, build_prompt(question, sources))
        return Answer(text, sources, self.llm.name)

    async def stream_answer(
        self, question: str, top_k: int = 5, document_id: str | None = None
    ) -> AsyncIterator[StreamEvent]:
        sources = await self._retrieve(question, top_k, document_id)
        yield StreamEvent("sources", sources=sources)
        if not sources:
            yield StreamEvent("token", text=NO_CONTEXT_ANSWER)
        else:
            async for token in self.llm.stream(SYSTEM_PROMPT, build_prompt(question, sources)):
                yield StreamEvent("token", text=token)
        yield StreamEvent("done")
