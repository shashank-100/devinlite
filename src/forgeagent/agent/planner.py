"""The planner.

Turns a goal into a structured :class:`Plan` and repairs plans when a step fails. The
planner asks the LLM to emit a plan as JSON (via a dedicated system prompt) and parses
it into the typed model; malformed output raises :class:`PlanningError`. For
deterministic runs, a plan can be supplied directly through ``seed_plan`` — the
scripted driver returns the same JSON the real model would, so the parse path is still
exercised in tests.
"""

from __future__ import annotations

import json

from forgeagent.errors import PlanningError
from forgeagent.llm.base import LLMClient, Message
from forgeagent.models.plan import Plan, PlanStep

PLANNER_SYSTEM = """You are the planning module of an autonomous software-engineering \
agent. Given a goal, produce a concise, ordered plan as a JSON object with this shape:

{
  "goal": "<restated goal>",
  "steps": [
    {"id": "step-1", "description": "...", "depends_on": [], "expected_output": "..."},
    ...
  ],
  "success_criteria": ["...", "..."]
}

Rules: 3-8 steps; ids are 'step-N'; depends_on references earlier step ids; output ONLY \
the JSON object, no prose."""


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model response."""

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise PlanningError(
            "planner response contained no JSON object",
            code="planner.no_json",
            context={"response_preview": text[:200]},
        )
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PlanningError(
            f"planner returned invalid JSON: {exc}",
            code="planner.bad_json",
            context={"response_preview": text[:200]},
        ) from exc


def _to_plan(data: dict, goal: str) -> Plan:
    try:
        steps = [PlanStep(**s) for s in data.get("steps", [])]
    except Exception as exc:  # noqa: BLE001
        raise PlanningError(
            f"planner produced invalid steps: {exc}",
            code="planner.bad_steps",
        ) from exc
    if not steps:
        raise PlanningError("planner produced an empty plan", code="planner.empty")
    return Plan(
        goal=data.get("goal", goal),
        steps=steps,
        success_criteria=data.get("success_criteria", []),
    )


class Planner:
    """Produces and repairs structured plans via an LLM."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def create(self, goal: str) -> Plan:
        messages = [
            Message.system(PLANNER_SYSTEM),
            Message.user(f"GOAL: {goal}"),
        ]
        resp = await self._llm.complete(messages, max_tokens=2048)
        if not resp.text:
            raise PlanningError("planner returned no text", code="planner.empty_response")
        return _to_plan(_extract_json(resp.text), goal)

    async def repair(self, plan: Plan, failure_summary: str) -> Plan:
        """Produce a revised plan given a description of what went wrong."""

        messages = [
            Message.system(PLANNER_SYSTEM),
            Message.user(
                f"GOAL: {plan.goal}\n\nThe previous plan hit a problem:\n{failure_summary}\n\n"
                f"Previous plan:\n{plan.render()}\n\nProduce a revised JSON plan."
            ),
        ]
        resp = await self._llm.complete(messages, max_tokens=2048)
        if not resp.text:
            raise PlanningError("planner repair returned no text", code="planner.empty_response")
        revised = _to_plan(_extract_json(resp.text), plan.goal)
        # Preserve completion status of steps that survive by id.
        prior = {s.id: s for s in plan.steps}
        for s in revised.steps:
            if s.id in prior and prior[s.id].status == "completed":
                s.status = "completed"
        return revised


__all__ = ["Planner"]
