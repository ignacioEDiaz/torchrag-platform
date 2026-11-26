"""LLM adapters tested against a fake Anthropic client (no network, no API key)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from torchrag.errors import LLMRefusalError
from torchrag.llm.anthropic_llm import AnthropicLLM
from torchrag.llm.base import LLM
from torchrag.llm.extractive import ExtractiveLLM


def _message(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
    )


class _FakeStream:
    def __init__(self, tokens: list[str], final: SimpleNamespace) -> None:
        self._tokens, self._final = tokens, final

    async def __aenter__(self) -> _FakeStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    @property
    def text_stream(self) -> Any:
        async def gen() -> Any:
            for t in self._tokens:
                yield t

        return gen()

    async def get_final_message(self) -> SimpleNamespace:
        return self._final


class _FakeMessages:
    def __init__(self, message: SimpleNamespace) -> None:
        self.message = message
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.message

    def stream(self, **kwargs: Any) -> _FakeStream:
        self.calls.append(kwargs)
        return _FakeStream(["Hel", "lo"], self.message)


def _llm(message: SimpleNamespace) -> tuple[AnthropicLLM, _FakeMessages]:
    messages = _FakeMessages(message)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return AnthropicLLM(model="claude-opus-5-5", client=client), messages  # type: ignore[arg-type]


def test_adapters_satisfy_protocol() -> None:
    assert isinstance(ExtractiveLLM(), LLM)
    assert isinstance(_llm(_message("x"))[0], LLM)


def test_anthropic_generate_returns_only_text_blocks() -> None:
    llm, messages = _llm(_message("Answer [1]"))
    assert asyncio.run(llm.generate("sys", "prompt")) == "Answer [1]"
    call = messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["system"] == "sys"
    assert call["fallbacks"] == "default"
    assert call["messages"] == [{"role": "user", "content": "prompt"}]


def test_anthropic_refusal_raises() -> None:
    llm, _ = _llm(_message("", stop_reason="refusal"))
    with pytest.raises(LLMRefusalError, match="cyber"):
        asyncio.run(llm.generate("sys", "prompt"))


def test_anthropic_stream() -> None:
    llm, _ = _llm(_message("Hello"))

    async def collect() -> list[str]:
        return [t async for t in llm.stream("sys", "prompt")]

    assert asyncio.run(collect()) == ["Hel", "lo"]


def test_extractive_llm_cites_first_document() -> None:
    prompt = (
        '<documents>\n<document index="1" source="a.md">\n'
        "First. Second. Third. Fourth.\n</document>\n</documents>"
    )
    answer = asyncio.run(ExtractiveLLM(max_sentences=2).generate("", prompt))
    assert answer == "First. Second. [1]"
