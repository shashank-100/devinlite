"""Full long-horizon task: the rate-limit-middleware demo, end to end, offline.

Asserts the headline requirements in one run: a single session spans 20+ real tool
calls across orchestrator + three isolated subagents, structured outputs compose between
stages, the files are really written in the jailed workspace, the generated test really
runs and passes, and the run produces a successful ExecutionReport.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from evaluation.harness import run_scenario
from evaluation.scenarios import RateLimitMiddlewareScenario

from forgeagent.agent.context import ContextManager, HeuristicTokenCounter, TokenBudget
from forgeagent.agent.orchestrator import Orchestrator
from forgeagent.agent.state import ExecutionState
from forgeagent.llm.base import ToolCall
from forgeagent.llm.scripted_client import ConstantSummarizer, ScriptedLLMClient
from forgeagent.tools.executor import ToolResult
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


async def test_demo_scenario_exceeds_20_tool_calls(tmp_path: Path) -> None:
    score = await run_scenario(RateLimitMiddlewareScenario, workspaces_root=tmp_path)
    assert score.completed is True
    assert score.success is True
    assert score.tool_call_count >= 20
    assert score.met_min_tool_calls is True


async def test_demo_really_modifies_workspace(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.discover()
    ws = Workspace(tmp_path / "ws")
    RateLimitMiddlewareScenario.seed(ws.root)  # type: ignore[operator]
    llm = ScriptedLLMClient(RateLimitMiddlewareScenario.script_factory())  # type: ignore[operator]
    orch = Orchestrator(
        llm=llm,
        registry=registry,
        workspace=ws,
        budget=TokenBudget(model_limit=120_000, reserve_output=4_000),
        summarizer=ConstantSummarizer(),
        max_iters=40,
        subagent_max_iters=20,
    )
    report = await orch.run(task_id="full", goal=RateLimitMiddlewareScenario.goal)

    # Real artifacts exist in the jailed workspace.
    assert (ws.root / "middleware.py").exists()
    assert (ws.root / "test_middleware.py").exists()
    assert "RateLimiter" in (ws.root / "app.py").read_text()

    # Composability: research files flowed into coding's created files.
    assert report.research is not None and report.coding is not None and report.qa is not None
    assert "middleware.py" in report.coding.created_files
    assert report.qa.passed is True
    assert report.success is True


async def test_compaction_fires_on_a_long_run() -> None:
    """With a deliberately small budget, the orchestrator's context compacts mid-run."""

    # Build a context manager with a tiny budget and feed it a long synthetic history.
    cm = ContextManager(
        system_prompt="SYS",
        budget=TokenBudget(model_limit=1_500, reserve_output=0, soft_ratio=0.7),
        counter=HeuristicTokenCounter(),
        summarizer=ConstantSummarizer(),
        recent_window=4,
    )
    from forgeagent.models.plan import Plan, PlanStep

    state = ExecutionState(
        task_id="long",
        goal="g",
        plan=Plan(goal="g", steps=[PlanStep(id="step-1", description="d")]),
    )
    for i in range(1, 25):
        state.current_step = "step-1"
        state.append_tool_result(
            ToolCall(id=f"c{i}", name="filesystem.read_file", input={"path": f"f{i}"}),
            ToolResult(tool="filesystem.read_file", ok=True, output={"content": "y" * 300}),
        )
    fired = await cm.maybe_compact(state)
    assert fired is True
    assert cm.compactions >= 1
    # Plan survived verbatim despite compaction.
    assert "CURRENT PLAN" in cm.build_messages(state)[0].text


@pytest.mark.parametrize("_", range(2))
def test_scenario_is_deterministic(_: int, tmp_path: Path) -> None:
    """Running the scenario twice yields the same tool-call count (reproducible)."""

    import asyncio

    score = asyncio.run(run_scenario(RateLimitMiddlewareScenario, workspaces_root=tmp_path / str(_)))
    assert score.tool_call_count == 24
