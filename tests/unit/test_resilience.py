"""Retry and rate-limiting tests."""

from __future__ import annotations

import time

import pytest

from forgeagent.errors import ExecutionError, SandboxViolationError, ValidationError
from forgeagent.observability.metrics import METRICS
from forgeagent.resilience.ratelimit import build_limiter_registry
from forgeagent.resilience.retry import make_tool_retry_runner


async def test_tool_retry_retries_retryable_then_succeeds() -> None:
    runner = make_tool_retry_runner(attempts=3, initial=0.001, maximum=0.002)
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ExecutionError("flaky", retryable=True)
        return "ok"

    result = await runner(flaky, True)
    assert result == "ok"
    assert calls["n"] == 3


async def test_tool_retry_does_not_retry_when_flag_false() -> None:
    runner = make_tool_retry_runner(attempts=3)
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise ExecutionError("nope", retryable=True)

    with pytest.raises(ExecutionError):
        await runner(fn, False)
    assert calls["n"] == 1  # not retried because retryable=False was passed


async def test_tool_retry_never_retries_sandbox_violation() -> None:
    runner = make_tool_retry_runner(attempts=3, initial=0.001)
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise SandboxViolationError("escape")

    with pytest.raises(SandboxViolationError):
        await runner(fn, True)
    assert calls["n"] == 1  # non-retryable error stops immediately


async def test_tool_retry_never_retries_validation_error() -> None:
    runner = make_tool_retry_runner(attempts=3, initial=0.001)
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise ValidationError("bad input")

    with pytest.raises(ValidationError):
        await runner(fn, True)
    assert calls["n"] == 1


async def test_rate_limiter_throttles() -> None:
    # 5/sec means the 6th acquisition within a second must wait.
    reg = build_limiter_registry(web_per_sec=1000, terminal_per_sec=1000, llm_per_sec=2)
    limiter = reg.for_class("llm")
    start = time.perf_counter()
    for _ in range(4):  # exceed 2/sec -> forced wait
        async with limiter:
            pass
    elapsed = time.perf_counter() - start
    assert elapsed > 0.3  # had to wait for token replenishment


async def test_null_limiter_for_unknown_class() -> None:
    reg = build_limiter_registry(web_per_sec=1, terminal_per_sec=1, llm_per_sec=1)
    # No dependency class -> null limiter, no throttling.
    async with reg.for_class(""):
        pass
    async with reg.for_class("unknown"):
        pass


def test_metrics_counter() -> None:
    METRICS.reset()
    METRICS.incr("x")
    METRICS.incr("x", 2)
    assert METRICS.get("x") == 3
    assert "x" in METRICS.snapshot()
