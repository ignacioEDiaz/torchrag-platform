from __future__ import annotations

from collections.abc import Sequence
from html import escape

from torchrag.domain import ScoredChunk

SYSTEM_PROMPT = """You answer questions using only the documents provided by the user.

Each document is wrapped in <document index="N"> tags. Cite the documents you rely on \
with their index in square brackets, e.g. [1] or [2][3]. If the documents do not contain \
the answer, say so plainly instead of guessing. Answer in the language of the question, \
in a few short paragraphs at most."""


def build_prompt(question: str, sources: Sequence[ScoredChunk]) -> str:
    docs = "\n".join(
        f'<document index="{i}" source="{escape(str(s.chunk.metadata.get("filename", "")))}">\n'
        f"{s.chunk.text}\n</document>"
        for i, s in enumerate(sources, start=1)
    )
    return f"<documents>\n{docs}\n</documents>\n\nQuestion: {question}"
