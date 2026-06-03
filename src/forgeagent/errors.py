"""Typed error hierarchy for ForgeAgent.

Every failure in the system raises a subclass of :class:`AgentError`. Errors carry
a stable ``code`` (for log/metric aggregation), a ``context`` dict (emitted as
structured log fields), and a ``retryable`` flag that the resilience layer uses to
decide whether Tenacity should retry the operation. Sandbox and validation errors
are *never* retryable — retrying them would either repeat an illegal action or
re-submit input that cannot become valid.
"""

from __future__ import annotations

from typing import Any


class AgentError(Exception):
    """Root of the ForgeAgent error hierarchy."""

    #: Default retryability for the class; instances may override.
    default_retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: dict[str, Any] | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.__class__.__name__
        self.context: dict[str, Any] = context or {}
        self.retryable = self.default_retryable if retryable is None else retryable

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error for inclusion in structured results/logs."""

        return {
            "error_type": self.__class__.__name__,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "context": self.context,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{self.__class__.__name__}(code={self.code!r}, message={self.message!r})"


class PlanningError(AgentError):
    """The planner failed to produce or repair a valid plan."""


class ToolError(AgentError):
    """Base class for failures originating inside a tool."""


class ValidationError(ToolError):
    """Tool input or output did not satisfy its schema. Never retryable."""

    default_retryable = False


class ExecutionError(ToolError):
    """A tool ran but failed. May be retryable (e.g. a flaky subprocess)."""

    default_retryable = True


class SandboxViolationError(ExecutionError):
    """A tool attempted to escape its workspace jail. Never retryable."""

    default_retryable = False


class ContextOverflowError(AgentError):
    """Context could not be compacted to fit within the token budget."""


class LLMError(AgentError):
    """Transport/provider error from the LLM client. Often retryable."""

    default_retryable = True


class SubagentError(AgentError):
    """A spawned subagent failed to return a valid structured result."""

    def __init__(
        self,
        message: str,
        *,
        child_task_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        context = kwargs.pop("context", {}) or {}
        if child_task_id is not None:
            context = {**context, "child_task_id": child_task_id}
        super().__init__(message, context=context, **kwargs)
        self.child_task_id = child_task_id
