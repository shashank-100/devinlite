"""Real LLM client backed by LiteLLM.

Wraps ``litellm.acompletion`` for native tool-use. Resilience (Tenacity retries) and
rate limiting (aiolimiter) are injected so this class stays a thin adapter; the
defaults are no-ops, and Phase 6 wires the real policies in. ``litellm`` is imported
lazily inside ``complete`` so importing this module never requires the dependency at
collection time (keeping the scripted path importable in minimal environments).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from forgeagent.errors import LLMError
from forgeagent.tools.schema import ToolSpec

from .base import LLMResponse, Message
from .messages import from_litellm_response, to_litellm_messages, to_litellm_tools

RetryRunner = Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]]


async def _passthrough(fn: Callable[[], Awaitable[Any]]) -> Any:
    return await fn()


class _NullLimiter:
    async def __aenter__(self) -> _NullLimiter:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class LiteLLMClient:
    """An :class:`~forgeagent.llm.base.LLMClient` backed by LiteLLM."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        retry_runner: RetryRunner | None = None,
        limiter: Any | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key or None
        self._retry = retry_runner or _passthrough
        self._limiter = limiter or _NullLimiter()

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> LLMResponse:
        import litellm

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": to_litellm_messages(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        litellm_tools = to_litellm_tools(tools)
        if litellm_tools:
            payload["tools"] = litellm_tools
            payload["tool_choice"] = "auto"
        if self._api_key:
            payload["api_key"] = self._api_key

        async def _call() -> Any:
            async with self._limiter:
                return await litellm.acompletion(**payload)

        try:
            response = await self._retry(_call)
        except Exception as exc:  # noqa: BLE001 - normalize provider/transport errors
            raise LLMError(
                f"LLM completion failed: {exc}",
                code="llm.completion_failed",
                context={"model": self.model, "exception": type(exc).__name__},
            ) from exc
        return from_litellm_response(response)


__all__ = ["LiteLLMClient"]
