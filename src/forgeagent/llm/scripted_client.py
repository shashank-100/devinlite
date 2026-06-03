"""Deterministic, offline LLM client.

``ScriptedLLMClient`` replays a fixed list of :class:`ScriptedTurn` objects, one per
``complete`` call. Each turn either emits tool calls or a terminal text response. This
drives the *real* agent loop end to end with no network — the loop cannot tell it apart
from :class:`LiteLLMClient` — which is what makes long-horizon runs reproducible in
tests, CI, and the evaluation harness.

A turn may carry an ``assert_fn`` that inspects the messages it was handed, so tests can
assert the loop is feeding the model coherent context (e.g. that the plan is present, or
that a prior tool result is visible) at a specific point in the run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from forgeagent.errors import LLMError
from forgeagent.tools.schema import ToolSpec

from .base import LLMResponse, Message, ToolCall


@dataclass
class ScriptedTurn:
    """One scripted model response.

    Provide ``tool_calls`` to make the model request tools, or ``text`` (with no tool
    calls) for a terminal turn. ``assert_fn``, if given, is called with the messages
    handed to ``complete`` for in-loop context assertions.
    """

    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str | None = None
    stop_reason: str | None = None
    assert_fn: Callable[[list[Message]], None] | None = None

    def to_response(self) -> LLMResponse:
        stop = self.stop_reason or ("tool_use" if self.tool_calls else "end_turn")
        return LLMResponse(text=self.text, tool_calls=list(self.tool_calls), stop_reason=stop)


def call(name: str, _id: str | None = None, **kwargs: object) -> ToolCall:
    """Concise helper for building a ToolCall in a script.

    The generated id is derived from a stable repr of the args (which may contain nested
    dicts), so it is deterministic without requiring the args to be hashable.
    """

    suffix = abs(hash(repr(sorted(kwargs.items())))) % 100_000
    return ToolCall(id=_id or f"call_{name}_{suffix}", name=name, input=dict(kwargs))


def turn(*tool_calls: ToolCall, text: str | None = None) -> ScriptedTurn:
    """Concise helper for a tool-emitting or terminal turn."""

    return ScriptedTurn(tool_calls=list(tool_calls), text=text)


class ScriptedLLMClient:
    """An :class:`~forgeagent.llm.base.LLMClient` that replays a script."""

    def __init__(self, script: list[ScriptedTurn]) -> None:
        self._script = list(script)
        self._index = 0
        #: Recorded message snapshots per call, for test introspection.
        self.calls: list[list[Message]] = []

    @property
    def exhausted(self) -> bool:
        return self._index >= len(self._script)

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self.exhausted:
            # Defensive: a well-formed script ends with a terminal turn before this.
            raise LLMError(
                "scripted client exhausted: the loop requested more turns than scripted",
                code="scripted.exhausted",
                context={"turns": len(self._script)},
            )
        scripted = self._script[self._index]
        self._index += 1
        if scripted.assert_fn is not None:
            scripted.assert_fn(messages)
        return scripted.to_response()


class ConstantSummarizer:
    """A trivial scripted summarizer used where a real summarization model would run.

    Returns a fixed, structured-looking summary regardless of input. The context
    manager only needs *a* summarizer that satisfies the :class:`LLMClient` protocol;
    deterministic output keeps compaction tests stable.
    """

    def __init__(self, summary: str = "[compacted summary of earlier steps]") -> None:
        self._summary = summary
        self.calls = 0

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=self._summary, stop_reason="end_turn")


__all__ = ["ConstantSummarizer", "ScriptedLLMClient", "ScriptedTurn", "call", "turn"]
