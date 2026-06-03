"""Run persistence.

Each run gets a directory ``<runs_dir>/<task_id>/`` holding ``plan.json``,
``state.json`` (rewritten after every step via the loop's ``on_persist`` hook), and the
final ``report.json``. Persisting the *structured* ExecutionState — not a transcript —
means a run can be inspected, resumed-from, or audited after the fact, which is part of
what makes context management explicit rather than ephemeral.
"""

from __future__ import annotations

from pathlib import Path

from forgeagent.agent.state import ExecutionState
from forgeagent.models.plan import Plan
from forgeagent.models.results import ExecutionReport


class RunStore:
    """Filesystem-backed store for one run's plan, state, and report."""

    def __init__(self, runs_dir: str | Path, task_id: str) -> None:
        self.dir = Path(runs_dir) / task_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def save_plan(self, plan: Plan) -> None:
        (self.dir / "plan.json").write_text(plan.model_dump_json(indent=2))

    def save_state(self, state: ExecutionState) -> None:
        (self.dir / "state.json").write_text(state.model_dump_json(indent=2))

    def save_report(self, report: ExecutionReport) -> None:
        (self.dir / "report.json").write_text(report.model_dump_json(indent=2))

    def load_state(self) -> ExecutionState | None:
        path = self.dir / "state.json"
        if not path.exists():
            return None
        return ExecutionState.model_validate_json(path.read_text())

    def load_report(self) -> ExecutionReport | None:
        path = self.dir / "report.json"
        if not path.exists():
            return None
        return ExecutionReport.model_validate_json(path.read_text())


__all__ = ["RunStore"]
