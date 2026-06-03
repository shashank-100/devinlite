"""Execution state — the durable, explicit record of a run.

``ExecutionState`` is the single source of truth threaded through the loop, the context
manager, and persistence. Everything the agent has done lives here as structured data:
the plan, the per-call tool history (with a ``summarized`` flag the context manager
flips during compaction), observations, and artifacts. Keeping this explicit — rather
than implicit in a growing message list — is what makes context management a property
of the *code* rather than an accident of prompt length.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from forgeagent.llm.base import ToolCall
from forgeagent.models.plan import Plan
from forgeagent.tools.executor import ToolResult

RunStatus = Literal["planning", "running", "blocked", "done", "failed"]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ToolHistoryEntry(BaseModel):
    """One recorded tool call and its structured result."""

    seq: int
    call_id: str
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    output: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    duration_ms: float = 0.0
    step_id: str | None = None
    tokens_estimate: int = 0

    #: Set by the context manager when this entry has been folded into a rolling
    #: summary and should no longer be rendered verbatim.
    summarized: bool = False

    def render_call(self) -> str:
        import json

        return f"{self.tool}({json.dumps(self.input, default=str)})"

    def render_result(self) -> str:
        if self.ok:
            import json

            return json.dumps(self.output, default=str)
        assert self.error is not None
        return f"ERROR[{self.error.get('code')}]: {self.error.get('message')}"


class Observation(BaseModel):
    """A free-text note emitted by the model (non-tool assistant text)."""

    seq: int
    step_id: str | None = None
    text: str
    tokens_estimate: int = 0


class Artifact(BaseModel):
    """A durable output produced during the run (a file, diff, report, test)."""

    id: str
    kind: Literal["file", "diff", "report", "test", "note"]
    path: str | None = None
    summary: str = ""


class ExecutionState(BaseModel):
    """The complete, persisted state of one agent run."""

    task_id: str
    goal: str
    plan: Plan
    current_step: str | None = None
    completed_steps: list[str] = Field(default_factory=list)
    tool_history: list[ToolHistoryEntry] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    running_summary: str = Field(
        default="", description="Rolling, monotonic summary of compacted history."
    )
    start_time: datetime = Field(default_factory=_utcnow)
    status: RunStatus = "planning"
    role: str = "orchestrator"

    # -- mutation helpers ----------------------------------------------------
    @property
    def tool_call_count(self) -> int:
        return len(self.tool_history)

    def next_seq(self) -> int:
        return len(self.tool_history) + len(self.observations) + 1

    def append_tool_result(
        self, call: ToolCall, result: ToolResult, *, tokens_estimate: int = 0
    ) -> ToolHistoryEntry:
        entry = ToolHistoryEntry(
            seq=self.next_seq(),
            call_id=call.id,
            tool=call.name,
            input=call.input,
            ok=result.ok,
            output=result.output,
            error=result.error,
            duration_ms=result.duration_ms,
            step_id=self.current_step,
            tokens_estimate=tokens_estimate,
        )
        self.tool_history.append(entry)
        return entry

    def add_observation(self, text: str, *, tokens_estimate: int = 0) -> Observation:
        obs = Observation(
            seq=self.next_seq(),
            step_id=self.current_step,
            text=text,
            tokens_estimate=tokens_estimate,
        )
        self.observations.append(obs)
        return obs

    def add_artifact(self, artifact: Artifact) -> None:
        # De-dupe by id so re-emitting the same artifact is idempotent.
        self.artifacts = [a for a in self.artifacts if a.id != artifact.id]
        self.artifacts.append(artifact)

    def mark_step_completed(self, step_id: str) -> None:
        step = self.plan.step(step_id)
        if step is not None:
            step.status = "completed"
        if step_id not in self.completed_steps:
            self.completed_steps.append(step_id)
        if self.current_step == step_id:
            self.current_step = None


__all__ = [
    "Artifact",
    "ExecutionState",
    "Observation",
    "RunStatus",
    "ToolHistoryEntry",
]
