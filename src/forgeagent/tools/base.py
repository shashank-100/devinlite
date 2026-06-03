"""Tool base classes, execution context, and the ``@tool`` decorator.

A :class:`Tool` declares typed Pydantic ``Input``/``Output`` models; its JSON schema is
*derived* from those models (see ``schema.py``), never hand-written. Tools come in two
flavours that register identically:

* class-based — subclass :class:`Tool` (preferred for stateful/complex tools), or
* function-based — decorate an ``async def`` with :func:`tool` (preferred for thin ones).

The :class:`ToolContext` is the only channel through which a tool touches the outside
world: the jailed workspace, the logger, the memory store, artifact emission, and —
for the orchestrator only — the ``spawn`` capability. Keeping side effects behind the
context is what makes subagent isolation enforceable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel

from forgeagent.models.tool_io import ToolInput, ToolOutput

if TYPE_CHECKING:  # avoid import cycles; these are runtime-injected
    from structlog.stdlib import BoundLogger

    from forgeagent.agent.memory import MemoryStore
    from forgeagent.tools.sandbox import Workspace

#: Namespaces a tool may declare. Registration fails for anything outside this set,
#: which prevents namespace sprawl as the catalog grows past 50 tools.
ALLOWED_NAMESPACES: frozenset[str] = frozenset(
    {
        "filesystem",
        "repository",
        "terminal",
        "research",
        "planning",
        "memory",
        "orchestration",
    }
)


@dataclass
class ToolContext:
    """Runtime context handed to every tool invocation.

    Constructed per task (and per subagent) by the orchestrator. ``spawn`` is populated
    only for the orchestrator's context — subagents receive ``None`` so they cannot
    recurse, which is part of how isolation is enforced.
    """

    task_id: str
    workspace: Workspace
    logger: BoundLogger
    memory: MemoryStore | None = None
    emit_artifact: Callable[[Any], None] = lambda _artifact: None
    spawn: Callable[..., Awaitable[Any]] | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    """Abstract base for all tools.

    Subclasses set the class variables and implement :meth:`run`. ``Input``/``Output``
    must be Pydantic models (subclasses of ``ToolInput``/``ToolOutput`` by convention).
    """

    namespace: ClassVar[str]
    name: ClassVar[str]
    description: ClassVar[str]
    Input: ClassVar[type[BaseModel]]
    Output: ClassVar[type[BaseModel]]

    #: Whether the tool mutates state. Read-only tools are exempted from some scoping.
    side_effecting: ClassVar[bool] = True
    #: Rough cost weight used by the context manager's token budgeting heuristics.
    cost_hint: ClassVar[int] = 1
    #: Dependency class for rate limiting: "web", "terminal", "llm", or "" (none).
    dependency_class: ClassVar[str] = ""

    @property
    def qualified_name(self) -> str:
        """``namespace.name`` — the identifier the model sees in tool-use."""

        return f"{self.namespace}.{self.name}"

    @abstractmethod
    async def run(self, inp: BaseModel, ctx: ToolContext) -> BaseModel:
        """Execute the tool. ``inp`` is already validated against ``Input``."""
        raise NotImplementedError


def tool(
    *,
    namespace: str,
    name: str,
    description: str,
    Input: type[BaseModel],
    Output: type[BaseModel],
    side_effecting: bool = True,
    cost_hint: int = 1,
    dependency_class: str = "",
) -> Callable[[Callable[[Any, ToolContext], Awaitable[Any]]], type[Tool]]:
    """Decorator turning an ``async def(inp, ctx)`` into a :class:`Tool` subclass.

    The returned class is what gets registered, so function-based and class-based tools
    are indistinguishable to the registry and executor. ``fn``'s input is typed ``Any``
    so tools can annotate their concrete ``Input`` subclass without a contravariance
    complaint — the executor still validates against the declared ``Input`` model.
    """

    def decorator(
        fn: Callable[[Any, ToolContext], Awaitable[Any]],
    ) -> type[Tool]:
        ns, nm, desc = namespace, name, description
        in_model, out_model = Input, Output
        se, ch, dc = side_effecting, cost_hint, dependency_class

        class _FunctionTool(Tool):
            namespace = ns
            name = nm
            description = desc
            Input = in_model
            Output = out_model
            side_effecting = se
            cost_hint = ch
            dependency_class = dc

            async def run(self, inp: BaseModel, ctx: ToolContext) -> BaseModel:
                return await fn(inp, ctx)

        _FunctionTool.__name__ = f"{nm.title().replace('_', '')}Tool"
        _FunctionTool.__qualname__ = _FunctionTool.__name__
        _FunctionTool.__doc__ = desc
        return _FunctionTool

    return decorator


__all__ = ["ALLOWED_NAMESPACES", "Tool", "ToolContext", "ToolInput", "ToolOutput", "tool"]
