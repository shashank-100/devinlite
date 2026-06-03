"""LLM client protocol and message types.

The agent loop talks to *any* LLM through :class:`LLMClient`. The two concrete
implementations — :class:`~forgeagent.llm.litellm_client.LiteLLMClient` (real) and
:class:`~forgeagent.llm.scripted_client.ScriptedLLMClient` (deterministic) — are
interchangeable: the loop is identical regardless of which is wired in. This is what
lets the full 20+ tool-call run execute offline in tests and the eval harness.

Messages use a provider-neutral block model that mirrors Anthropic tool-use semantics
(``tool_use`` in assistant turns, ``tool_result`` in user turns) because that is the
shape the context manager must preserve when compacting.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from forgeagent.tools.schema import ToolSpec

Role = Literal["system", "user", "assistant"]


class ToolCall(BaseModel):
    """A single tool invocation requested by the model."""

    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    """The result of a tool call, returned to the model on the next turn."""

    tool_call_id: str
    content: str
    is_error: bool = False


class Message(BaseModel):
    """A provider-neutral conversation message.

    Exactly one of ``text``, ``tool_calls``, or ``tool_results`` carries the payload for
    a given message, mirroring how Anthropic structures tool-use turns.
    """

    role: Role
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResultBlock] = Field(default_factory=list)

    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role="system", text=text)

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role="user", text=text)

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role="assistant", text=text)


class LLMResponse(BaseModel):
    """A single model response."""

    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: dict[str, int] = Field(default_factory=dict)

    def is_terminal(self) -> bool:
        """True when the model has finished and is not requesting more tools."""

        return not self.tool_calls and self.stop_reason in {"end_turn", "stop", "stop_sequence"}


@runtime_checkable
class LLMClient(Protocol):
    """The contract the agent loop depends on."""

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


__all__ = [
    "LLMClient",
    "LLMResponse",
    "Message",
    "Role",
    "ToolCall",
    "ToolResultBlock",
]
