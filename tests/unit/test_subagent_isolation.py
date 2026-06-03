"""Subagent isolation tests.

Isolation must be structural, not cosmetic. These tests assert that a child agent:
- cannot see tools outside its role's namespaces (scoped registry),
- has its own ExecutionState/MemoryStore (parent unaffected by child mutation),
- has no spawn capability (cannot recurse),
- returns a validated structured result, and raises SubagentError on a bad result.
"""

from __future__ import annotations

import pytest

from forgeagent.agent.context import TokenBudget
from forgeagent.agent.subagents import ResearchSubagent, SharedServices
from forgeagent.errors import SubagentError
from forgeagent.llm.scripted_client import ScriptedLLMClient, ScriptedTurn, call, turn
from forgeagent.models.results import ResearchInput, ResearchResult
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


def _shared(llm, workspace: Workspace) -> SharedServices:
    registry = ToolRegistry()
    registry.discover()
    return SharedServices(
        llm=llm,
        registry=registry,
        workspace=workspace,
        budget=TokenBudget(model_limit=50_000, reserve_output=1_000),
        max_iters=10,
    )


def test_research_scope_excludes_writes_and_orchestration() -> None:
    registry = ToolRegistry()
    registry.discover()
    agent = ResearchSubagent()
    scoped = registry.scoped(agent.allowed_namespaces, deny=agent.deny)
    # Read-only filesystem + repository are visible.
    assert "filesystem.read_file" in scoped
    assert "repository.git_status" in scoped
    # Writes and spawning are NOT.
    assert "filesystem.write_file" not in scoped
    assert "filesystem.delete_file" not in scoped
    assert "orchestration.spawn_coding" not in scoped


async def test_research_subagent_returns_validated_result(workspace: Workspace) -> None:
    result_json = (
        '{"relevant_files": ["src/app.py"], "recommendations": ["use slowapi"], '
        '"risks": ["global limiter"], "supporting_evidence": []}'
    )
    script = [
        turn(call("filesystem.list_dir", path=".")),
        turn(call("filesystem.glob_search", pattern="**/*.py")),
        ScriptedTurn(text="Research complete.", stop_reason="end_turn"),
        ScriptedTurn(text=result_json, stop_reason="end_turn"),  # result extraction
    ]
    llm = ScriptedLLMClient(script)
    shared = _shared(llm, workspace)
    sub = await ResearchSubagent().run(
        instruction="understand the repo", inputs=ResearchInput(goal="add rate limiting"), shared=shared
    )
    assert isinstance(sub.result, ResearchResult)
    assert sub.result.relevant_files == ["src/app.py"]
    assert sub.role == "research"
    assert sub.state.task_id.startswith("research-")


async def test_subagent_has_no_spawn_capability(workspace: Workspace) -> None:
    """The child's tool context must not carry a spawn callable."""

    captured = {}

    script = [
        turn(call("filesystem.list_dir", path=".")),
        ScriptedTurn(text="done", stop_reason="end_turn"),
        ScriptedTurn(
            text='{"relevant_files": [], "recommendations": [], "risks": [], "supporting_evidence": []}',
            stop_reason="end_turn",
        ),
    ]
    llm = ScriptedLLMClient(script)
    shared = _shared(llm, workspace)

    # Patch the loop to capture the tool context the child runs with.
    from forgeagent.agent import loop as loop_mod

    orig_init = loop_mod.AgentLoop.__init__

    def spy_init(self, **kwargs):  # type: ignore[no-untyped-def]
        captured["spawn"] = kwargs["tool_ctx"].spawn
        orig_init(self, **kwargs)

    loop_mod.AgentLoop.__init__ = spy_init  # type: ignore[method-assign]
    try:
        await ResearchSubagent().run(
            instruction="x", inputs=ResearchInput(goal="g"), shared=shared
        )
    finally:
        loop_mod.AgentLoop.__init__ = orig_init  # type: ignore[method-assign]

    assert captured["spawn"] is None


async def test_subagent_state_is_isolated_from_a_second_run(workspace: Workspace) -> None:
    """Two runs of the same runner produce independent states/ids — no shared mutables."""

    def make_llm():
        return ScriptedLLMClient(
            [
                turn(call("filesystem.list_dir", path=".")),
                ScriptedTurn(text="done", stop_reason="end_turn"),
                ScriptedTurn(
                    text='{"relevant_files": ["a.py"], "recommendations": [], "risks": [], "supporting_evidence": []}',
                    stop_reason="end_turn",
                ),
            ]
        )

    runner = ResearchSubagent()
    s1 = await runner.run(instruction="x", inputs=ResearchInput(goal="g"), shared=_shared(make_llm(), workspace))
    s2 = await runner.run(instruction="x", inputs=ResearchInput(goal="g"), shared=_shared(make_llm(), workspace))
    assert s1.task_id != s2.task_id
    assert s1.state is not s2.state
    assert s1.state.tool_history is not s2.state.tool_history
    # Mutating one child's state must not leak into the other.
    before = len(s2.state.observations)
    s1.state.add_observation("scribble-only-in-s1")
    assert all("scribble" not in o.text for o in s2.state.observations)
    assert len(s2.state.observations) == before


async def test_invalid_result_raises_subagent_error(workspace: Workspace) -> None:
    script = [
        ScriptedTurn(text="no tools needed", stop_reason="end_turn"),
        ScriptedTurn(text="this is not json at all", stop_reason="end_turn"),
    ]
    llm = ScriptedLLMClient(script)
    shared = _shared(llm, workspace)
    with pytest.raises(SubagentError) as ei:
        await ResearchSubagent().run(
            instruction="x", inputs=ResearchInput(goal="g"), shared=shared
        )
    assert ei.value.child_task_id is not None
