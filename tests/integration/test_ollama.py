"""Opt-in smoke test for an installed local Ollama model."""

import os

import pytest

from echothread.llm import ChatMessage, ChatRequest
from echothread.llm.ollama import OllamaProvider


def test_local_ollama_model() -> None:
    model = os.environ.get("ECHOTHREAD_TEST_OLLAMA_MODEL")
    if not model:
        pytest.skip("Set ECHOTHREAD_TEST_OLLAMA_MODEL to opt in.")
    provider = OllamaProvider()
    assert any(
        (item.get("model") or item.get("name")) == model
        and not item.get("remote_host") and not item.get("remote_model")
        for item in provider.model_inventory()
    ), "Choose an already-installed local model from ollama list."
    chunks: list[str] = []
    response = provider.stream(
        ChatRequest(model, (ChatMessage("user", "Say hello in one short sentence."),)),
        chunks.append,
    )
    assert response.completed and response.text.strip()
    assert "".join(chunks) == response.text
    assert response.time_to_first_text_seconds is not None
