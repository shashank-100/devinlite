"""Tests for the neutral-message <-> LiteLLM wire-format conversion."""

from __future__ import annotations

import json
from types import SimpleNamespace

from forgeagent.llm.base import Message, ToolCall, ToolResultBlock
from forgeagent.llm.messages import (
    from_litellm_response,
    to_litellm_messages,
    to_litellm_tools,
)
from forgeagent.tools.schema import ToolSpec


def test_system_user_assistant_text() -> None:
    msgs = [Message.system("S"), Message.user("U"), Message.assistant("A")]
    out = to_litellm_messages(msgs)
    assert out == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "A"},
    ]


def test_assistant_tool_calls_serialized() -> None:
    msg = Message(role="assistant", tool_calls=[ToolCall(id="c1", name="fs.read", input={"path": "a"})])
    out = to_litellm_messages([msg])
    assert out[0]["tool_calls"][0]["function"]["name"] == "fs.read"
    assert json.loads(out[0]["tool_calls"][0]["function"]["arguments"]) == {"path": "a"}


def test_tool_results_become_tool_role() -> None:
    msg = Message(role="user", tool_results=[ToolResultBlock(tool_call_id="c1", content="result")])
    out = to_litellm_messages([msg])
    assert out[0]["role"] == "tool"
    assert out[0]["tool_call_id"] == "c1"
    assert out[0]["content"] == "result"


def test_to_litellm_tools() -> None:
    spec = ToolSpec(name="fs.read", description="read", input_schema={"type": "object", "properties": {}})
    tools = to_litellm_tools([spec])
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "fs.read"
    assert to_litellm_tools(None) is None
    assert to_litellm_tools([]) is None


def test_from_litellm_response_with_tool_call() -> None:
    fake = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="c1",
                            function=SimpleNamespace(name="fs.read", arguments='{"path": "x"}'),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    resp = from_litellm_response(fake)
    assert resp.tool_calls[0].name == "fs.read"
    assert resp.tool_calls[0].input == {"path": "x"}
    assert resp.usage["prompt_tokens"] == 10


def test_from_litellm_response_text_only() -> None:
    fake = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="hello", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=None,
    )
    resp = from_litellm_response(fake)
    assert resp.text == "hello"
    assert resp.is_terminal() is True


def test_from_litellm_response_bad_tool_args_tolerated() -> None:
    fake = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(id="c1", function=SimpleNamespace(name="t", arguments="not json"))
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=None,
    )
    resp = from_litellm_response(fake)
    assert resp.tool_calls[0].input == {}  # invalid JSON degrades to empty dict
