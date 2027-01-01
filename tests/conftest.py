"""Shared fixtures and small fakes for the scrapeit unit tests.

Nothing here touches the network, Chrome, or a real LLM.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import pytest

from scrapeit.config import LLMConfig


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch):
    """Keep tests independent of a developer's shell or a local .env."""
    for key in list(os.environ):
        if key.startswith(("LLM_", "SINK_")):
            monkeypatch.delenv(key, raising=False)
    yield


def llm_cfg(role: str = "extract", model: str = "fake-model") -> LLMConfig:
    return LLMConfig(
        role=role,
        base_url="http://fake-llm.invalid/v1",
        api_key="fake-key",
        model=model,
    )


def fake_usage(
    total_tokens: int | None = None,
    *,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> SimpleNamespace:
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens
    return SimpleNamespace(
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def fake_tool_call(
    name: str,
    arguments: str | dict[str, Any],
    call_id: str = "call_1",
) -> SimpleNamespace:
    import json

    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def fake_response(
    content: str = "",
    tool_calls: list[SimpleNamespace] | None = None,
    *,
    total_tokens: int | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=fake_usage(
            total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


class FakeCompletions:
    def __init__(self, responses: list[Any]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs):
        # Snapshot messages: the reader keeps mutating its list after the call.
        snapshot = dict(kwargs)
        if "messages" in snapshot:
            snapshot["messages"] = [dict(message) for message in snapshot["messages"]]
        self.calls.append(snapshot)
        if not self._responses:
            raise AssertionError("fake LLM ran out of scripted responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        if callable(nxt):
            return nxt(**kwargs)
        return nxt


class FakeClient:
    """Minimal stand-in for openai.OpenAI, supporting chat.completions.create."""

    def __init__(self, responses: list[Any]):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


@pytest.fixture
def make_fake_client():
    return FakeClient
