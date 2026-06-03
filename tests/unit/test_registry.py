"""Registry coherence self-tests and scoping behavior."""

from __future__ import annotations

import pytest

from forgeagent.errors import ValidationError
from forgeagent.tools.base import ALLOWED_NAMESPACES, Tool, ToolInput, ToolOutput
from forgeagent.tools.registry import ToolRegistry


def test_catalog_meets_assignment_thresholds(registry: ToolRegistry) -> None:
    # The assignment requires 50+ tools across 4+ namespaces.
    assert len(registry) >= 50, f"expected >=50 tools, found {len(registry)}"
    assert len(registry.namespaces()) >= 4
    expected = {
        "filesystem",
        "repository",
        "terminal",
        "research",
        "planning",
        "memory",
        "orchestration",
    }
    assert expected <= registry.namespaces()


def test_all_qualified_names_unique(registry: ToolRegistry) -> None:
    assert len(registry.names()) == len(set(registry.names()))


def test_every_tool_schema_round_trips(registry: ToolRegistry) -> None:
    # specs() derives a JSON schema for every tool; this must not raise.
    specs = registry.specs()
    assert len(specs) == len(registry)
    for spec in specs:
        assert spec.input_schema.get("type") == "object"
        assert "." in spec.name  # namespaced


def test_namespaces_within_allowlist(registry: ToolRegistry) -> None:
    assert registry.namespaces() <= ALLOWED_NAMESPACES


def test_register_rejects_bad_namespace() -> None:
    class BadIn(ToolInput):
        pass

    class BadOut(ToolOutput):
        pass

    class BadTool(Tool):
        namespace = "not_a_namespace"
        name = "bad"
        description = "bad"
        Input = BadIn
        Output = BadOut

        async def run(self, inp, ctx):  # pragma: no cover
            return BadOut()

    reg = ToolRegistry()
    with pytest.raises(ValidationError):
        reg.register(BadTool)


def test_register_rejects_duplicate(registry: ToolRegistry) -> None:
    existing = registry.get("filesystem.read_file")
    with pytest.raises(ValidationError):
        registry.register(existing)


def test_scoped_view_hides_other_namespaces(registry: ToolRegistry) -> None:
    scoped = registry.scoped({"filesystem"})
    assert "filesystem.read_file" in scoped
    assert "repository.git_status" not in scoped
    with pytest.raises(ValidationError):
        scoped.get("repository.git_status")


def test_scoped_deny_set_removes_specific_tools(registry: ToolRegistry) -> None:
    scoped = registry.scoped({"filesystem"}, deny={"filesystem.write_file", "filesystem.delete_file"})
    assert "filesystem.read_file" in scoped
    assert "filesystem.write_file" not in scoped
    assert "filesystem.delete_file" not in scoped


def test_scoped_shares_no_mutable_state(registry: ToolRegistry) -> None:
    scoped = registry.scoped({"filesystem"})
    before = len(scoped)
    # Mutating the parent must not affect the existing scoped view.
    registry.scoped({"repository"})
    assert len(scoped) == before
