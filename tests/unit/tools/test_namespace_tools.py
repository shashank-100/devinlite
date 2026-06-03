"""Behavioral tests for planning, memory, research, and terminal tools."""

from __future__ import annotations

import sys

import pytest

from forgeagent.agent.memory import MemoryStore
from forgeagent.agent.state import ExecutionState
from forgeagent.models.plan import Plan, PlanStep
from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


@pytest.fixture
def stateful_ctx(workspace: Workspace) -> ToolContext:
    from forgeagent.observability.logging import get_logger

    state = ExecutionState(
        task_id="tt",
        goal="g",
        plan=Plan(
            goal="g",
            steps=[PlanStep(id="step-1", description="a"), PlanStep(id="step-2", description="b", depends_on=["step-1"])],
            success_criteria=["done"],
        ),
    )
    ctx = ToolContext(
        task_id="tt", workspace=workspace, logger=get_logger("t"), memory=MemoryStore()
    )
    ctx.extras["state"] = state
    return ctx


@pytest.fixture
def executor(registry: ToolRegistry) -> ToolExecutor:
    return ToolExecutor(registry)


async def test_planning_mark_step_complete(executor, stateful_ctx) -> None:
    r = await executor.execute("planning.mark_step_complete", {"step_id": "step-1"}, stateful_ctx)
    assert r.ok
    assert stateful_ctx.extras["state"].plan.step("step-1").status == "completed"
    assert r.output["plan_complete"] is False


async def test_planning_update_plan_invalid_status(executor, stateful_ctx) -> None:
    r = await executor.execute(
        "planning.update_plan", {"step_id": "step-1", "status": "bogus"}, stateful_ctx
    )
    assert not r.ok
    assert r.error["code"] == "planning.bad_status"


async def test_planning_add_step_then_prioritize(executor, stateful_ctx) -> None:
    await executor.execute(
        "planning.add_step", {"id": "step-3", "description": "c"}, stateful_ctx
    )
    r = await executor.execute(
        "planning.prioritize_steps", {"order": ["step-3", "step-1", "step-2"]}, stateful_ctx
    )
    assert r.ok
    assert [s.id for s in stateful_ctx.extras["state"].plan.steps][0] == "step-3"


async def test_estimate_complexity_depth(executor, stateful_ctx) -> None:
    r = await executor.execute("planning.estimate_complexity", {}, stateful_ctx)
    assert r.ok
    assert r.output["max_depth"] == 2  # step-2 depends on step-1


async def test_memory_remember_recall_forget(executor, stateful_ctx) -> None:
    await executor.execute(
        "memory.remember", {"key": "k", "value": "v", "tags": ["t"]}, stateful_ctx
    )
    r = await executor.execute("memory.recall", {"key": "k"}, stateful_ctx)
    assert r.output["found"] and r.output["value"] == "v"
    s = await executor.execute("memory.search_memory", {"query": "t"}, stateful_ctx)
    assert s.output["matches"]
    f = await executor.execute("memory.forget", {"key": "k"}, stateful_ctx)
    assert f.output["existed"] is True


async def test_memory_artifacts(executor, stateful_ctx) -> None:
    await executor.execute(
        "memory.save_artifact", {"id": "a1", "kind": "report", "summary": "s"}, stateful_ctx
    )
    r = await executor.execute("memory.list_artifacts", {}, stateful_ctx)
    assert any("a1" in a for a in r.output["artifacts"])


async def test_research_grep_and_summarize(executor, stateful_ctx, workspace) -> None:
    (workspace.root / "m.py").write_text("def foo():\n    return 1\nclass Bar:\n    pass\n")
    g = await executor.execute(
        "research.grep_codebase", {"pattern": "def ", "glob": "**/*.py"}, stateful_ctx
    )
    assert g.ok and g.output["hits"]
    s = await executor.execute("research.summarize_file", {"path": "m.py"}, stateful_ctx)
    assert "def foo():" in s.output["definitions"]
    assert "class Bar:" in s.output["definitions"]


async def test_research_locate_entrypoints(executor, stateful_ctx, workspace) -> None:
    (workspace.root / "app.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n")
    r = await executor.execute("research.locate_entrypoints", {}, stateful_ctx)
    assert "app.py" in r.output["entrypoints"]


async def test_research_web_tools_offline_safe(executor, stateful_ctx) -> None:
    s = await executor.execute("research.web_search", {"query": "x"}, stateful_ctx)
    assert s.ok and s.output["available"] is False
    f = await executor.execute(
        "research.web_fetch", {"url": "http://127.0.0.1:0/nope"}, stateful_ctx
    )
    assert f.ok and f.output["available"] is False  # degrades, doesn't raise


async def test_terminal_run_python(executor, stateful_ctx) -> None:
    r = await executor.execute(
        "terminal.run_python", {"code": "print(2 + 2)"}, stateful_ctx
    )
    assert r.ok
    assert r.output["returncode"] == 0
    assert "4" in r.output["stdout"]


async def test_terminal_run_command(executor, stateful_ctx, workspace) -> None:
    (workspace.root / "f.txt").write_text("hi")
    r = await executor.execute(
        "terminal.run_command", {"command": [sys.executable, "-c", "print('ok')"]}, stateful_ctx
    )
    assert r.ok and "ok" in r.output["stdout"]
