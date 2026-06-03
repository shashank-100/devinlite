"""Evaluation harness.

Runs one or more deterministic scenarios through the *real* orchestrator using the
scripted LLM driver, scores each against its success criteria, and prints an aggregate
report (completion rate, task-success rate, average tool calls, execution time). Because
the driver is scripted, the harness is fully offline and reproducible — the same numbers
every run — which is what makes it usable in CI.

Run: ``uv run python -m evaluation.harness``
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from forgeagent.agent.context import TokenBudget
from forgeagent.agent.orchestrator import Orchestrator
from forgeagent.llm.scripted_client import ConstantSummarizer, ScriptedLLMClient
from forgeagent.observability.logging import configure_logging
from forgeagent.observability.metrics import METRICS
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace

from .metrics import EvalSummary, ScenarioScore, score_run, summarize
from .scenarios import RateLimitMiddlewareScenario, Scenario

SCENARIOS: list[Scenario] = [RateLimitMiddlewareScenario]


async def run_scenario(scenario: Scenario, *, workspaces_root: Path) -> ScenarioScore:
    """Execute a single scenario and return its score."""

    registry = ToolRegistry()
    registry.discover()

    task_id = f"eval-{scenario.name}"
    workspace = Workspace(workspaces_root / task_id)
    scenario.seed(workspace.root)  # type: ignore[operator]

    llm = ScriptedLLMClient(scenario.script_factory())  # type: ignore[operator]
    orchestrator = Orchestrator(
        llm=llm,
        registry=registry,
        workspace=workspace,
        budget=TokenBudget(model_limit=120_000, reserve_output=4_000),
        summarizer=ConstantSummarizer(),
        max_iters=40,
        subagent_max_iters=20,
    )
    report = await orchestrator.run(task_id=task_id, goal=scenario.goal)
    return score_run(scenario.name, report, scenario.min_tool_calls)


async def run_all(*, workspaces_root: Path | None = None) -> EvalSummary:
    if workspaces_root is None:
        workspaces_root = Path(tempfile.mkdtemp(prefix="forge-eval-"))
    scores = [await run_scenario(s, workspaces_root=workspaces_root) for s in SCENARIOS]
    return summarize(scores)


def _print_summary(summary: EvalSummary) -> None:
    print("=== ForgeAgent Evaluation ===")
    print(f"completion_rate     : {summary.completion_rate:.2f}")
    print(f"task_success_rate   : {summary.task_success_rate:.2f}")
    print(f"average_tool_calls  : {summary.average_tool_calls:.1f}")
    print(f"total_execution_s   : {summary.total_execution_time:.3f}")
    print()
    for s in summary.scores:
        flag = "PASS" if (s.success and s.met_min_tool_calls) else "CHECK"
        print(
            f"[{flag}] {s.name}: success={s.success} "
            f"tool_calls={s.tool_call_count} (>= {RateLimitMiddlewareScenario.min_tool_calls}: "
            f"{s.met_min_tool_calls})"
        )
    print()
    print("--- metric counters ---")
    for k, v in sorted(METRICS.snapshot().items()):
        print(f"  {k}: {v:g}")


def main() -> None:
    configure_logging(json_logs=False, level="WARNING")
    METRICS.reset()
    summary = asyncio.run(run_all())
    _print_summary(summary)


if __name__ == "__main__":
    main()
