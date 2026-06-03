"""The tool executor.

``ToolExecutor.execute`` is the single path through which the agent loop runs a tool.
It validates input against the tool's ``Input`` model, runs the tool under an optional
retry policy and rate limiter, validates the output, and always returns a structured
:class:`ToolResult` — never a raw string and never a bare exception. Returning a typed
result (rather than raising) lets the agent loop record failures in history and lets
the model decide how to recover, which is essential for long-horizon autonomy.

The executor performs **no routing logic**: it looks the tool up by the name the model
chose and runs it. Tool *selection* is the model's job; the executor only enforces the
contract.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from forgeagent.errors import AgentError, ToolError, ValidationError
from forgeagent.observability.metrics import METRICS
from forgeagent.observability.tracing import tool_span

from .base import Tool, ToolContext
from .registry import ScopedRegistry, ToolRegistry


class _RegistryLike(Protocol):
    def get(self, qualified_name: str) -> type[Tool]: ...


@dataclass
class ToolResult:
    """Structured outcome of a single tool invocation."""

    tool: str
    ok: bool
    output: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    duration_ms: float = 0.0

    def render(self) -> str:
        """A compact text rendering for inclusion in the LLM tool_result block."""

        if self.ok:
            return _truncate(_to_json(self.output))
        assert self.error is not None
        return f"ERROR[{self.error.get('code')}]: {self.error.get('message')}"


def _to_json(obj: Any) -> str:
    import json

    return json.dumps(obj, default=str, ensure_ascii=False)


def _truncate(text: str, limit: int = 8_000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


#: An async wrapper that runs ``fn`` possibly with retries. Injected by the resilience
#: layer in Phase 6; defaults to a passthrough so the executor works standalone.
RetryRunner = Callable[[Callable[[], Awaitable[Any]], bool], Awaitable[Any]]

#: An async context-manager factory keyed by dependency class, for rate limiting.
LimiterProvider = Callable[[str], "Any"]


async def _passthrough_retry(fn: Callable[[], Awaitable[Any]], _retryable: bool) -> Any:
    return await fn()


class _NullLimiter:
    async def __aenter__(self) -> _NullLimiter:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


def _null_limiter(_dep_class: str) -> _NullLimiter:
    return _NullLimiter()


class ToolExecutor:
    """Runs tools against a (possibly scoped) registry with validation + resilience."""

    def __init__(
        self,
        registry: ToolRegistry | ScopedRegistry,
        *,
        retry_runner: RetryRunner | None = None,
        limiter_provider: LimiterProvider | None = None,
    ) -> None:
        self._registry: _RegistryLike = registry
        self._retry = retry_runner or _passthrough_retry
        self._limiter = limiter_provider or _null_limiter

    async def execute(
        self,
        qualified_name: str,
        raw_input: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolResult:
        """Validate, run, and structure the result of one tool call."""

        start = time.perf_counter()
        log = ctx.logger.bind(tool=qualified_name)
        try:
            tool_cls = self._registry.get(qualified_name)  # ValidationError if unknown/out-of-scope
            tool = tool_cls()
            inp = self._validate_input(tool_cls, raw_input)

            async def _run() -> BaseModel:
                async with self._limiter(tool_cls.dependency_class):
                    return await tool.run(inp, ctx)

            retryable = _default_retryable(tool_cls)
            with tool_span(
                tool=qualified_name, namespace=tool_cls.namespace, task_id=ctx.task_id
            ):
                output_model = await self._retry(_run, retryable)
            output = self._validate_output(tool_cls, output_model)
            duration = (time.perf_counter() - start) * 1000
            METRICS.incr("tool_calls")
            METRICS.incr(f"tool_calls.{tool_cls.namespace}")
            log.info("tool.ok", duration_ms=round(duration, 2))
            return ToolResult(
                tool=qualified_name,
                ok=True,
                output=output.model_dump(mode="json"),
                duration_ms=duration,
            )
        except AgentError as exc:
            duration = (time.perf_counter() - start) * 1000
            METRICS.incr("tool_errors")
            log.warning("tool.error", code=exc.code, message=exc.message)
            return ToolResult(
                tool=qualified_name,
                ok=False,
                error=exc.to_dict(),
                duration_ms=duration,
            )
        except Exception as exc:  # noqa: BLE001 - normalize unexpected failures
            duration = (time.perf_counter() - start) * 1000
            wrapped = ToolError(
                f"unhandled error in tool {qualified_name}: {exc}",
                code="tool.unhandled",
                context={"exception": type(exc).__name__},
            )
            log.error("tool.unhandled", error=str(exc))
            return ToolResult(
                tool=qualified_name,
                ok=False,
                error=wrapped.to_dict(),
                duration_ms=duration,
            )

    def _validate_input(self, tool_cls: type[Tool], raw: dict[str, Any]) -> BaseModel:
        try:
            return tool_cls.Input.model_validate(raw)
        except PydanticValidationError as exc:
            raise ValidationError(
                f"invalid input for {tool_cls.namespace}.{tool_cls.name}",
                code="tool.bad_input",
                context={"errors": exc.errors(include_url=False)},
            ) from exc

    def _validate_output(self, tool_cls: type[Tool], output: Any) -> BaseModel:
        if isinstance(output, tool_cls.Output):
            return output
        try:
            return tool_cls.Output.model_validate(
                output if isinstance(output, dict) else output
            )
        except PydanticValidationError as exc:
            raise ValidationError(
                f"tool {tool_cls.namespace}.{tool_cls.name} returned an invalid output",
                code="tool.bad_output",
                context={"errors": exc.errors(include_url=False)},
            ) from exc


def _default_retryable(tool_cls: type[Tool]) -> bool:
    """Tools touching external/flaky dependencies are retry-eligible by default."""

    return tool_cls.dependency_class in {"web", "terminal", "llm"}


__all__ = ["ToolExecutor", "ToolResult"]
