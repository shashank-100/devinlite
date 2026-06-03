"""Derive Anthropic-compatible tool-use schemas from Pydantic models.

Pydantic v2 emits JSON schema with ``$defs`` / ``$ref`` indirection and ``title``
noise. Anthropic's native tool-use accepts ``$ref`` unevenly and is happiest with a
self-contained object schema, so :func:`inline_and_clean` dereferences all ``$defs``
into a single inlined tree, strips cosmetic ``title`` keys, and forces
``additionalProperties: false`` on every object. A malformed schema can fail an entire
LLM turn, so this function is unit-tested by round-tripping every tool in the registry.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

from .base import Tool


class ToolSpec(BaseModel):
    """The tool description sent to the LLM (Anthropic tool-use shape)."""

    name: str
    description: str
    input_schema: dict[str, Any]


def _deref(node: Any, defs: dict[str, Any], seen: frozenset[str]) -> Any:
    """Recursively replace ``$ref`` nodes with their definitions.

    ``seen`` guards against infinite recursion on self-referential models; a cycle is
    replaced with a permissive ``{"type": "object"}`` rather than recursing forever.
    """

    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"]
            key = ref.split("/")[-1]
            if key in seen:
                return {"type": "object"}
            target = defs.get(key, {})
            resolved = _deref(copy.deepcopy(target), defs, seen | {key})
            # Merge sibling keys (e.g. description) that sat alongside the $ref.
            siblings = {k: v for k, v in node.items() if k != "$ref"}
            if siblings:
                resolved = {**resolved, **_deref(siblings, defs, seen)}
            return resolved
        return {k: _deref(v, defs, seen) for k, v in node.items()}
    if isinstance(node, list):
        return [_deref(item, defs, seen) for item in node]
    return node


def _strip_and_tighten(node: Any) -> Any:
    """Remove ``title`` keys and set ``additionalProperties: false`` on objects."""

    if isinstance(node, dict):
        cleaned = {k: _strip_and_tighten(v) for k, v in node.items() if k != "title"}
        if cleaned.get("type") == "object" and "additionalProperties" not in cleaned:
            cleaned["additionalProperties"] = False
        return cleaned
    if isinstance(node, list):
        return [_strip_and_tighten(item) for item in node]
    return node


def inline_and_clean(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a self-contained, Anthropic-friendly copy of ``schema``."""

    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})
    inlined = _deref(schema, defs, frozenset())
    cleaned = _strip_and_tighten(inlined)
    cleaned.setdefault("type", "object")
    cleaned.setdefault("properties", {})
    return cleaned


def model_to_input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Produce a cleaned input schema for a Pydantic model."""

    return inline_and_clean(model.model_json_schema())


def tool_to_toolspec(tool_cls: type[Tool]) -> ToolSpec:
    """Build the :class:`ToolSpec` the LLM sees for ``tool_cls``."""

    instance = tool_cls()
    return ToolSpec(
        name=instance.qualified_name,
        description=tool_cls.description,
        input_schema=model_to_input_schema(tool_cls.Input),
    )


__all__ = [
    "ToolSpec",
    "inline_and_clean",
    "model_to_input_schema",
    "tool_to_toolspec",
]
