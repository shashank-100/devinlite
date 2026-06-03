"""Scoring for evaluation runs."""

from __future__ import annotations

from pydantic import BaseModel

from forgeagent.models.results import ExecutionReport


class ScenarioScore(BaseModel):
    name: str
    completed: bool          # the run finished and produced a report
    success: bool            # QA passed
    tool_call_count: int
    met_min_tool_calls: bool
    criteria_total: int
    duration_s: float


class EvalSummary(BaseModel):
    completion_rate: float
    task_success_rate: float
    average_tool_calls: float
    total_execution_time: float
    scores: list[ScenarioScore]


def score_run(name: str, report: ExecutionReport, min_tool_calls: int) -> ScenarioScore:
    return ScenarioScore(
        name=name,
        completed=True,
        success=report.success,
        tool_call_count=report.tool_call_count,
        met_min_tool_calls=report.tool_call_count >= min_tool_calls,
        criteria_total=len(report.plan.success_criteria),
        duration_s=report.duration_s,
    )


def summarize(scores: list[ScenarioScore]) -> EvalSummary:
    n = len(scores) or 1
    return EvalSummary(
        completion_rate=sum(s.completed for s in scores) / n,
        task_success_rate=sum(s.success for s in scores) / n,
        average_tool_calls=sum(s.tool_call_count for s in scores) / n,
        total_execution_time=sum(s.duration_s for s in scores),
        scores=scores,
    )


__all__ = ["EvalSummary", "ScenarioScore", "score_run", "summarize"]
