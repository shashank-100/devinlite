"""Persistence round-trip and error-hierarchy tests."""

from __future__ import annotations

from forgeagent.agent.state import ExecutionState
from forgeagent.errors import (
    AgentError,
    ExecutionError,
    SandboxViolationError,
    ToolError,
    ValidationError,
)
from forgeagent.models.plan import Plan, PlanStep
from forgeagent.models.results import ExecutionReport
from forgeagent.persistence import RunStore


def test_error_hierarchy_and_retryability() -> None:
    assert issubclass(ValidationError, ToolError)
    assert issubclass(ExecutionError, ToolError)
    assert issubclass(SandboxViolationError, ExecutionError)
    assert issubclass(ToolError, AgentError)
    # Default retryability matches the design.
    assert ValidationError("x").retryable is False
    assert ExecutionError("x").retryable is True
    assert SandboxViolationError("x").retryable is False


def test_error_to_dict() -> None:
    err = ToolError("boom", code="t.boom", context={"k": "v"})
    d = err.to_dict()
    assert d["code"] == "t.boom"
    assert d["context"] == {"k": "v"}
    assert d["error_type"] == "ToolError"


def test_runstore_round_trip(tmp_path) -> None:
    plan = Plan(goal="g", steps=[PlanStep(id="step-1", description="d")])
    state = ExecutionState(task_id="t1", goal="g", plan=plan)
    state.add_observation("hello")
    store = RunStore(tmp_path, "t1")
    store.save_plan(plan)
    store.save_state(state)

    loaded = store.load_state()
    assert loaded is not None
    assert loaded.task_id == "t1"
    assert loaded.observations[0].text == "hello"

    report = ExecutionReport(task_id="t1", goal="g", success=True, plan=plan, tool_call_count=5)
    store.save_report(report)
    loaded_report = store.load_report()
    assert loaded_report is not None
    assert loaded_report.success is True
    assert loaded_report.tool_call_count == 5


def test_runstore_load_missing_returns_none(tmp_path) -> None:
    store = RunStore(tmp_path, "absent")
    assert store.load_state() is None
    assert store.load_report() is None
