"""Planner tests using the scripted LLM client."""

from __future__ import annotations

import pytest

from forgeagent.agent.planner import Planner
from forgeagent.errors import PlanningError
from forgeagent.llm.base import LLMResponse, Message
from forgeagent.tools.schema import ToolSpec


class _StubLLM:
    def __init__(self, text: str) -> None:
        self._text = text

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> LLMResponse:
        return LLMResponse(text=self._text, stop_reason="end_turn")


PLAN_JSON = """{
  "goal": "add a feature",
  "steps": [
    {"id": "step-1", "description": "research", "depends_on": [], "expected_output": "files"},
    {"id": "step-2", "description": "code", "depends_on": ["step-1"], "expected_output": "diff"}
  ],
  "success_criteria": ["tests pass"]
}"""


async def test_planner_parses_json_plan() -> None:
    planner = Planner(_StubLLM(PLAN_JSON))
    plan = await planner.create("add a feature")
    assert len(plan.steps) == 2
    assert plan.steps[1].depends_on == ["step-1"]
    assert plan.success_criteria == ["tests pass"]


async def test_planner_tolerates_prose_around_json() -> None:
    planner = Planner(_StubLLM("Here is the plan:\n" + PLAN_JSON + "\nDone."))
    plan = await planner.create("add a feature")
    assert plan.steps[0].id == "step-1"


async def test_planner_rejects_non_json() -> None:
    planner = Planner(_StubLLM("no json here"))
    with pytest.raises(PlanningError):
        await planner.create("x")


async def test_planner_rejects_empty_steps() -> None:
    planner = Planner(_StubLLM('{"goal": "x", "steps": []}'))
    with pytest.raises(PlanningError):
        await planner.create("x")


def test_plan_next_actionable_respects_dependencies() -> None:
    import asyncio

    planner = Planner(_StubLLM(PLAN_JSON))
    plan = asyncio.run(planner.create("add a feature"))
    nxt = plan.next_actionable()
    assert nxt is not None and nxt.id == "step-1"
    plan.step("step-1").status = "completed"
    assert plan.next_actionable().id == "step-2"
