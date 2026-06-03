"""Tests for Pydantic -> Anthropic tool-use schema derivation."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from forgeagent.tools.base import ToolInput
from forgeagent.tools.schema import inline_and_clean, model_to_input_schema


class NestedModel(ToolInput):
    kind: Literal["a", "b"] = "a"
    count: int = 0


class OuterModel(ToolInput):
    name: str = Field(..., description="a name")
    nested: NestedModel
    tags: list[str] = Field(default_factory=list)


def test_defs_are_inlined() -> None:
    raw = OuterModel.model_json_schema()
    assert "$defs" in raw  # pydantic emits a $ref for NestedModel
    cleaned = inline_and_clean(raw)
    assert "$defs" not in cleaned
    # The nested object is now inlined, not a $ref.
    nested_schema = cleaned["properties"]["nested"]
    assert "$ref" not in nested_schema
    assert nested_schema["properties"]["kind"]["enum"] == ["a", "b"]


def test_additional_properties_forced_false() -> None:
    cleaned = model_to_input_schema(OuterModel)
    assert cleaned["additionalProperties"] is False
    assert cleaned["properties"]["nested"]["additionalProperties"] is False


def test_titles_stripped() -> None:
    cleaned = model_to_input_schema(OuterModel)

    def has_title(node: object) -> bool:
        if isinstance(node, dict):
            return "title" in node or any(has_title(v) for v in node.values())
        if isinstance(node, list):
            return any(has_title(v) for v in node)
        return False

    assert not has_title(cleaned)


def test_descriptions_preserved() -> None:
    cleaned = model_to_input_schema(OuterModel)
    assert cleaned["properties"]["name"]["description"] == "a name"
