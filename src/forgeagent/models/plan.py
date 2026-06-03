"""Plan models.

A :class:`Plan` is structured data — never free text — so it can be re-rendered into
the context verbatim on every turn (the context manager treats it as Tier-0, never
summarized). Steps carry explicit dependencies, enabling topological execution and
"is this step unblocked yet?" checks.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

StepStatus = Literal["pending", "in_progress", "completed", "failed", "skipped"]


class PlanStep(BaseModel):
    """A single unit of work in a plan."""

    id: str = Field(..., description="Stable identifier, e.g. 'step-1'.")
    description: str
    depends_on: list[str] = Field(
        default_factory=list, description="IDs of steps that must complete first."
    )
    expected_output: str = Field("", description="What completing this step should yield.")
    status: StepStatus = "pending"
    notes: str = ""


class Plan(BaseModel):
    """A structured plan produced by the planner and mutated as work proceeds."""

    goal: str
    steps: list[PlanStep] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)

    def step(self, step_id: str) -> PlanStep | None:
        return next((s for s in self.steps if s.id == step_id), None)

    def next_actionable(self) -> PlanStep | None:
        """Return the first pending step whose dependencies are all completed."""

        done = {s.id for s in self.steps if s.status == "completed"}
        for s in self.steps:
            if s.status == "pending" and all(dep in done for dep in s.depends_on):
                return s
        return None

    def is_complete(self) -> bool:
        return all(s.status in {"completed", "skipped"} for s in self.steps) and bool(self.steps)

    def render(self) -> str:
        """Human/LLM-readable rendering used as Tier-0 context."""

        lines = [f"GOAL: {self.goal}", "PLAN:"]
        for s in self.steps:
            mark = {
                "pending": "[ ]",
                "in_progress": "[~]",
                "completed": "[x]",
                "failed": "[!]",
                "skipped": "[-]",
            }[s.status]
            dep = f" (after {', '.join(s.depends_on)})" if s.depends_on else ""
            lines.append(f"  {mark} {s.id}: {s.description}{dep}")
        if self.success_criteria:
            lines.append("SUCCESS CRITERIA:")
            lines += [f"  - {c}" for c in self.success_criteria]
        return "\n".join(lines)


__all__ = ["Plan", "PlanStep", "StepStatus"]
