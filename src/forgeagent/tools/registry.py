"""The tool registry and its scoped views.

The registry is what keeps the catalog *coherent at fifty tools*: there is no central
dispatch table that grows with every tool. Instead,

* tools self-describe (namespace, name, typed I/O) and are **auto-discovered** by
  walking the ``forgeagent.tools`` package, so adding a tool file is the only step;
* :meth:`ToolRegistry.register` **validates at registration time** (unique qualified
  name, allowed namespace, Pydantic I/O, derivable schema), failing fast at import
  rather than at runtime mid-task;
* a CI self-test asserts the catalog invariants (>=50 tools, >=4 namespaces, unique
  names, every schema round-trips).

A :class:`ScopedRegistry` is an immutable filtered *view* used to give each subagent
exactly the tools its role permits — sharing no mutable state with the parent.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Iterable

from pydantic import BaseModel

from forgeagent.errors import ValidationError

from .base import ALLOWED_NAMESPACES, Tool
from .schema import ToolSpec, tool_to_toolspec


def _is_concrete_tool(obj: object) -> bool:
    return (
        inspect.isclass(obj)
        and issubclass(obj, Tool)
        and obj is not Tool
        and not inspect.isabstract(obj)
        and hasattr(obj, "namespace")
        and hasattr(obj, "name")
    )


class ToolRegistry:
    """A mutable collection of tool classes keyed by qualified name."""

    def __init__(self) -> None:
        self._tools: dict[str, type[Tool]] = {}

    # -- registration -------------------------------------------------------
    def register(self, tool_cls: type[Tool]) -> None:
        """Validate and register a tool class. Raises on any invariant violation."""

        self._validate(tool_cls)
        instance = tool_cls()
        qn = instance.qualified_name
        if qn in self._tools:
            raise ValidationError(
                f"duplicate tool qualified name: {qn}",
                code="registry.duplicate",
                context={"qualified_name": qn},
            )
        self._tools[qn] = tool_cls

    def _validate(self, tool_cls: type[Tool]) -> None:
        for attr in ("namespace", "name", "description", "Input", "Output"):
            if not getattr(tool_cls, attr, None):
                raise ValidationError(
                    f"tool {tool_cls.__name__} missing required attribute '{attr}'",
                    code="registry.missing_attr",
                    context={"tool": tool_cls.__name__, "attr": attr},
                )
        if tool_cls.namespace not in ALLOWED_NAMESPACES:
            raise ValidationError(
                f"tool {tool_cls.__name__} declares disallowed namespace "
                f"'{tool_cls.namespace}'",
                code="registry.bad_namespace",
                context={"tool": tool_cls.__name__, "namespace": tool_cls.namespace},
            )
        for io_attr in ("Input", "Output"):
            model = getattr(tool_cls, io_attr)
            if not (inspect.isclass(model) and issubclass(model, BaseModel)):
                raise ValidationError(
                    f"tool {tool_cls.__name__}.{io_attr} must be a Pydantic BaseModel",
                    code="registry.bad_io_model",
                    context={"tool": tool_cls.__name__, "io": io_attr},
                )
        # Schema must be derivable now, not at first use.
        try:
            tool_to_toolspec(tool_cls)
        except Exception as exc:  # noqa: BLE001 - surface as a typed error
            raise ValidationError(
                f"tool {tool_cls.__name__} has a non-derivable schema: {exc}",
                code="registry.bad_schema",
                context={"tool": tool_cls.__name__},
            ) from exc

    def discover(self, package: str = "forgeagent.tools") -> int:
        """Import every submodule under ``package`` and register decorated/declared tools.

        Returns the number of newly registered tools. Idempotent: re-discovering does
        not duplicate registrations.
        """

        pkg = importlib.import_module(package)
        before = len(self._tools)
        for module_info in pkgutil.walk_packages(pkg.__path__, prefix=f"{package}."):
            module = importlib.import_module(module_info.name)
            for _, obj in inspect.getmembers(module, _is_concrete_tool):
                qn = f"{obj.namespace}.{obj.name}"
                if qn not in self._tools:
                    self.register(obj)
        return len(self._tools) - before

    # -- lookup -------------------------------------------------------------
    def get(self, qualified_name: str) -> type[Tool]:
        try:
            return self._tools[qualified_name]
        except KeyError as exc:
            raise ValidationError(
                f"unknown tool: {qualified_name}",
                code="registry.unknown_tool",
                context={"qualified_name": qualified_name},
            ) from exc

    def __contains__(self, qualified_name: str) -> bool:
        return qualified_name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def namespaces(self) -> set[str]:
        return {t.namespace for t in self._tools.values()}

    def by_namespace(self, namespace: str) -> list[type[Tool]]:
        return [t for t in self._tools.values() if t.namespace == namespace]

    def specs(self, *, include: Iterable[str] | None = None) -> list[ToolSpec]:
        """Return tool-use specs, optionally restricted to ``include`` qualified names."""

        names = set(include) if include is not None else set(self._tools)
        return [tool_to_toolspec(t) for qn, t in self._tools.items() if qn in names]

    # -- scoping ------------------------------------------------------------
    def scoped(
        self,
        namespaces: Iterable[str],
        *,
        deny: Iterable[str] | None = None,
    ) -> ScopedRegistry:
        """Return an immutable view limited to ``namespaces`` minus ``deny`` names."""

        allowed_ns = frozenset(namespaces)
        deny_set = frozenset(deny or ())
        visible = {
            qn: t
            for qn, t in self._tools.items()
            if t.namespace in allowed_ns and qn not in deny_set
        }
        return ScopedRegistry(visible, allowed_ns, deny_set)


class ScopedRegistry:
    """An immutable, read-only view of a subset of a :class:`ToolRegistry`.

    Shares no mutable state with its parent: the dict is copied at construction, so a
    subagent cannot mutate the parent's catalog, and tools outside its scope are not
    merely hidden — they are absent from ``get`` and ``specs``.
    """

    def __init__(
        self,
        tools: dict[str, type[Tool]],
        namespaces: frozenset[str],
        deny: frozenset[str],
    ) -> None:
        self._tools = dict(tools)
        self.namespaces_allowed = namespaces
        self.deny = deny

    def get(self, qualified_name: str) -> type[Tool]:
        if qualified_name not in self._tools:
            raise ValidationError(
                f"tool {qualified_name} is not in scope for this agent",
                code="registry.out_of_scope",
                context={
                    "qualified_name": qualified_name,
                    "allowed_namespaces": sorted(self.namespaces_allowed),
                },
            )
        return self._tools[qualified_name]

    def __contains__(self, qualified_name: str) -> bool:
        return qualified_name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self, *, include: Iterable[str] | None = None) -> list[ToolSpec]:
        names = set(include) if include is not None else set(self._tools)
        return [tool_to_toolspec(t) for qn, t in self._tools.items() if qn in names]


__all__ = ["ScopedRegistry", "ToolRegistry"]
