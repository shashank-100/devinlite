"""Conversion between ForgeAgent's neutral message model and LiteLLM's wire format.

LiteLLM normalizes most providers to the OpenAI chat shape: a system string, user/
assistant turns, ``assistant.tool_calls`` for tool requests, and ``role="tool"`` turns
carrying results keyed by ``tool_call_id``. This module is the single place that
translation lives, so the rest of the codebase only ever sees :class:`Message`.
"""

from __future__ import annotations

import json
from typing import Any

from forgeagent.tools.schema import ToolSpec

from .base import LLMResponse, Message, ToolCall


def to_litellm_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Translate neutral messages into LiteLLM/OpenAI message dicts."""

    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            out.append({"role": "system", "content": msg.text or ""})
        elif msg.role == "user":
            if msg.tool_results:
                for tr in msg.tool_results:
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.tool_call_id,
                            "content": tr.content,
                        }
                    )
            else:
                out.append({"role": "user", "content": msg.text or ""})
        elif msg.role == "assistant":
            if msg.tool_calls:
                out.append(
                    {
                        "role": "assistant",
                        "content": msg.text or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.input),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                out.append({"role": "assistant", "content": msg.text or ""})
    return out


def to_litellm_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]] | None:
    """Translate tool specs into LiteLLM/OpenAI function-tool definitions."""

    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.input_schema,
            },
        }
        for spec in tools
    ]


def from_litellm_response(response: Any) -> LLMResponse:
    """Translate a LiteLLM completion response into an :class:`LLMResponse`."""

    choice = response.choices[0]
    message = choice.message
    tool_calls: list[ToolCall] = []
    for tc in getattr(message, "tool_calls", None) or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, input=args))

    usage_obj = getattr(response, "usage", None)
    usage = {}
    if usage_obj is not None:
        usage = {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage_obj, "completion_tokens", 0) or 0,
        }

    return LLMResponse(
        text=message.content,
        tool_calls=tool_calls,
        stop_reason=choice.finish_reason or "end_turn",
        usage=usage,
    )


__all__ = ["from_litellm_response", "to_litellm_messages", "to_litellm_tools"]
