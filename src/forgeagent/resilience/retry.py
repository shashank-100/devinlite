"""Retry policies via Tenacity.

Two runners are exposed, matching the two injection points in the codebase:

* :func:`make_llm_retry_runner` wraps an LLM call coroutine; it retries transient
  :class:`LLMError` with exponential backoff + jitter.
* :func:`make_tool_retry_runner` wraps a tool's ``run``; it retries *only* when the
  raised :class:`AgentError` is marked ``retryable`` — so sandbox violations and
  validation errors (never retryable) fail fast, while flaky subprocess/web calls get a
  second chance.

The runners match the ``RetryRunner`` signatures the executor and LLM client expect, so
wiring resilience in is a one-line injection rather than a refactor.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from forgeagent.errors import AgentError, LLMError
from forgeagent.observability.metrics import METRICS


def _is_retryable_agent_error(exc: BaseException) -> bool:
    return isinstance(exc, AgentError) and exc.retryable


def make_llm_retry_runner(
    *, attempts: int = 4, initial: float = 0.5, maximum: float = 8.0
) -> Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]]:
    """Return a runner that retries transient LLM errors with backoff."""

    async def run(fn: Callable[[], Awaitable[Any]]) -> Any:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=initial, max=maximum),
            retry=retry_if_exception(lambda e: isinstance(e, LLMError) and e.retryable),
            reraise=True,
        ):
            with attempt:
                if attempt.retry_state.attempt_number > 1:
                    METRICS.incr("llm_retries")
                return await fn()
        raise AssertionError("unreachable")  # pragma: no cover

    return run


def make_tool_retry_runner(
    *, attempts: int = 3, initial: float = 0.25, maximum: float = 4.0
) -> Callable[[Callable[[], Awaitable[Any]], bool], Awaitable[Any]]:
    """Return a runner matching the executor's ``RetryRunner`` signature.

    The second positional arg (``retryable``) gates whether retries are attempted at all;
    even then, the exception itself must be a retryable :class:`AgentError`.
    """

    async def run(fn: Callable[[], Awaitable[Any]], retryable: bool) -> Any:
        if not retryable:
            return await fn()
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=initial, max=maximum),
            retry=retry_if_exception(_is_retryable_agent_error),
            reraise=True,
        ):
            with attempt:
                if attempt.retry_state.attempt_number > 1:
                    METRICS.incr("tool_retries")
                return await fn()
        raise AssertionError("unreachable")  # pragma: no cover

    return run


__all__ = ["make_llm_retry_runner", "make_tool_retry_runner"]
