"""LiteLLMClient tests with litellm.acompletion mocked (no network)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from forgeagent.errors import LLMError
from forgeagent.llm.base import Message
from forgeagent.llm.litellm_client import LiteLLMClient
from forgeagent.tools.schema import ToolSpec


def _install_fake_litellm(monkeypatch, *, response=None, raises=None) -> dict:
    captured: dict = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        if raises is not None:
            raise raises
        return response

    fake = SimpleNamespace(acompletion=fake_acompletion)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    return captured


def _ok_response():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="hi", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
    )


async def test_complete_happy_path(monkeypatch) -> None:
    captured = _install_fake_litellm(monkeypatch, response=_ok_response())
    client = LiteLLMClient(model="anthropic/claude-x", api_key="k")
    resp = await client.complete([Message.user("hello")], max_tokens=128)
    assert resp.text == "hi"
    assert captured["model"] == "anthropic/claude-x"
    assert captured["api_key"] == "k"
    assert captured["max_tokens"] == 128


async def test_complete_passes_tools(monkeypatch) -> None:
    captured = _install_fake_litellm(monkeypatch, response=_ok_response())
    client = LiteLLMClient(model="m")
    spec = ToolSpec(name="fs.read", description="d", input_schema={"type": "object", "properties": {}})
    await client.complete([Message.user("x")], tools=[spec])
    assert captured["tools"][0]["function"]["name"] == "fs.read"
    assert captured["tool_choice"] == "auto"


async def test_complete_wraps_errors_as_llmerror(monkeypatch) -> None:
    _install_fake_litellm(monkeypatch, raises=RuntimeError("boom"))
    client = LiteLLMClient(model="m")
    with pytest.raises(LLMError) as ei:
        await client.complete([Message.user("x")])
    assert ei.value.code == "llm.completion_failed"
