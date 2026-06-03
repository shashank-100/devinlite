"""Planning tool catalog.

These tools let the model maintain the plan *as structured state* during a run — the
same ``Plan`` the context manager renders verbatim every turn. They operate on the live
``ExecutionState`` exposed via ``ctx.extras['state']`` (wired in by the agent loop), so a
``mark_step_complete`` call is immediately reflected in the next turn's context. This is
how the model keeps plan coherence over a long horizon rather than restating intentions
in prose.
"""

from __future__ import annotations

from pydantic import Field

from forgeagent.errors import PlanningError
from forgeagent.models.plan import Plan, PlanStep
from forgeagent.tools.base import ToolContext, ToolInput, ToolOutput, tool


def _state(ctx: ToolContext):
    state = ctx.extras.get("state")
    if state is None:
        raise PlanningError(
            "no execution state is bound to this context",
            code="planning.no_state",
        )
    return state


# --------------------------------------------------------------------------- get_plan


class GetPlanIn(ToolInput):
    pass


class GetPlanOut(ToolOutput):
    rendered: str
    step_count: int
    completed: int


@tool(
    namespace="planning",
    name="get_plan",
    description="Return the current plan rendered as text, with progress counts.",
    Input=GetPlanIn,
    Output=GetPlanOut,
    side_effecting=False,
)
async def get_plan(inp: GetPlanIn, ctx: ToolContext) -> GetPlanOut:
    plan: Plan = _state(ctx).plan
    completed = sum(1 for s in plan.steps if s.status == "completed")
    return GetPlanOut(rendered=plan.render(), step_count=len(plan.steps), completed=completed)


# --------------------------------------------------------------------------- create_plan


class CreatePlanStep(ToolInput):
    id: str
    description: str
    depends_on: list[str] = Field(default_factory=list)
    expected_output: str = ""


class CreatePlanIn(ToolInput):
    goal: str
    steps: list[CreatePlanStep]
    success_criteria: list[str] = Field(default_factory=list)


class CreatePlanOut(ToolOutput):
    rendered: str


@tool(
    namespace="planning",
    name="create_plan",
    description="Replace the current plan with a new structured plan.",
    Input=CreatePlanIn,
    Output=CreatePlanOut,
)
async def create_plan(inp: CreatePlanIn, ctx: ToolContext) -> CreatePlanOut:
    state = _state(ctx)
    state.plan = Plan(
        goal=inp.goal,
        steps=[PlanStep(**s.model_dump()) for s in inp.steps],
        success_criteria=inp.success_criteria,
    )
    return CreatePlanOut(rendered=state.plan.render())


# --------------------------------------------------------------------------- add_step


class AddStepIn(ToolInput):
    id: str
    description: str
    depends_on: list[str] = Field(default_factory=list)
    expected_output: str = ""


class AddStepOut(ToolOutput):
    rendered: str


@tool(
    namespace="planning",
    name="add_step",
    description="Append a new step to the current plan.",
    Input=AddStepIn,
    Output=AddStepOut,
)
async def add_step(inp: AddStepIn, ctx: ToolContext) -> AddStepOut:
    state = _state(ctx)
    if state.plan.step(inp.id) is not None:
        raise PlanningError(
            f"step id already exists: {inp.id}", code="planning.duplicate_step"
        )
    state.plan.steps.append(PlanStep(**inp.model_dump()))
    return AddStepOut(rendered=state.plan.render())


# --------------------------------------------------------------------------- update_plan


class UpdatePlanIn(ToolInput):
    step_id: str
    description: str | None = None
    status: str | None = Field(
        None, description="One of pending/in_progress/completed/failed/skipped."
    )
    notes: str | None = None


class UpdatePlanOut(ToolOutput):
    rendered: str


@tool(
    namespace="planning",
    name="update_plan",
    description="Update a step's description, status, or notes.",
    Input=UpdatePlanIn,
    Output=UpdatePlanOut,
)
async def update_plan(inp: UpdatePlanIn, ctx: ToolContext) -> UpdatePlanOut:
    state = _state(ctx)
    step = state.plan.step(inp.step_id)
    if step is None:
        raise PlanningError(f"unknown step: {inp.step_id}", code="planning.unknown_step")
    if inp.description is not None:
        step.description = inp.description
    if inp.status is not None:
        valid = {"pending", "in_progress", "completed", "failed", "skipped"}
        if inp.status not in valid:
            raise PlanningError(
                f"invalid status: {inp.status}", code="planning.bad_status"
            )
        step.status = inp.status  # type: ignore[assignment]
        if inp.status == "in_progress":
            state.current_step = inp.step_id
    if inp.notes is not None:
        step.notes = inp.notes
    return UpdatePlanOut(rendered=state.plan.render())


# --------------------------------------------------------------------------- mark_step_complete


class MarkStepCompleteIn(ToolInput):
    step_id: str


class MarkStepCompleteOut(ToolOutput):
    rendered: str
    plan_complete: bool


@tool(
    namespace="planning",
    name="mark_step_complete",
    description="Mark a plan step completed and advance progress.",
    Input=MarkStepCompleteIn,
    Output=MarkStepCompleteOut,
)
async def mark_step_complete(inp: MarkStepCompleteIn, ctx: ToolContext) -> MarkStepCompleteOut:
    state = _state(ctx)
    if state.plan.step(inp.step_id) is None:
        raise PlanningError(f"unknown step: {inp.step_id}", code="planning.unknown_step")
    state.mark_step_completed(inp.step_id)
    return MarkStepCompleteOut(
        rendered=state.plan.render(), plan_complete=state.plan.is_complete()
    )


# --------------------------------------------------------------------------- prioritize_steps


class PrioritizeStepsIn(ToolInput):
    order: list[str] = Field(..., description="Step ids in the desired new order.")


class PrioritizeStepsOut(ToolOutput):
    rendered: str


@tool(
    namespace="planning",
    name="prioritize_steps",
    description="Reorder the plan's steps to match the given id order.",
    Input=PrioritizeStepsIn,
    Output=PrioritizeStepsOut,
)
async def prioritize_steps(inp: PrioritizeStepsIn, ctx: ToolContext) -> PrioritizeStepsOut:
    state = _state(ctx)
    by_id = {s.id: s for s in state.plan.steps}
    missing = [sid for sid in inp.order if sid not in by_id]
    if missing:
        raise PlanningError(
            f"unknown step ids: {missing}", code="planning.unknown_step"
        )
    ordered = [by_id[sid] for sid in inp.order]
    remaining = [s for s in state.plan.steps if s.id not in set(inp.order)]
    state.plan.steps = ordered + remaining
    return PrioritizeStepsOut(rendered=state.plan.render())


# --------------------------------------------------------------------------- estimate_complexity


class EstimateComplexityIn(ToolInput):
    pass


class EstimateComplexityOut(ToolOutput):
    step_count: int
    max_depth: int
    complexity: str


@tool(
    namespace="planning",
    name="estimate_complexity",
    description="Estimate plan complexity from step count and dependency depth.",
    Input=EstimateComplexityIn,
    Output=EstimateComplexityOut,
    side_effecting=False,
)
async def estimate_complexity(inp: EstimateComplexityIn, ctx: ToolContext) -> EstimateComplexityOut:
    plan = _state(ctx).plan
    by_id = {s.id: s for s in plan.steps}

    def depth(step_id: str, seen: frozenset[str]) -> int:
        if step_id in seen or step_id not in by_id:
            return 0
        deps = by_id[step_id].depends_on
        return 1 + max((depth(d, seen | {step_id}) for d in deps), default=0)

    max_depth = max((depth(s.id, frozenset()) for s in plan.steps), default=0)
    n = len(plan.steps)
    level = "low" if n <= 3 else "medium" if n <= 6 else "high"
    return EstimateComplexityOut(step_count=n, max_depth=max_depth, complexity=level)


# --------------------------------------------------------------------------- record_decision


class RecordDecisionIn(ToolInput):
    decision: str
    rationale: str = ""


class RecordDecisionOut(ToolOutput):
    recorded: bool


@tool(
    namespace="planning",
    name="record_decision",
    description="Record an architectural/implementation decision as an observation.",
    Input=RecordDecisionIn,
    Output=RecordDecisionOut,
)
async def record_decision(inp: RecordDecisionIn, ctx: ToolContext) -> RecordDecisionOut:
    state = _state(ctx)
    state.add_observation(f"DECISION: {inp.decision} | RATIONALE: {inp.rationale}")
    return RecordDecisionOut(recorded=True)
