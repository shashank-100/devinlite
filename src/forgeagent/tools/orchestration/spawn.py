"""Subagent-spawning tools.

These are the tools that satisfy the *real subagent orchestration* requirement: each
spawns a child agent that runs in an isolated context with a scoped tool set and returns
a structured result. They are scoped to the orchestrator only — a subagent's
``ToolContext`` has ``spawn=None``, so calling these from a child raises, preventing
recursion.

The actual isolation is implemented by the :class:`SubagentRunner` behind
``ctx.spawn``; these tools are the model-facing surface that lets the orchestrator
*choose* to delegate. Their outputs are the typed result models, which the orchestrator
then composes (research files -> coding input -> qa input).
"""

from __future__ import annotations

from forgeagent.errors import ToolError
from forgeagent.models.results import (
    CodingInput,
    CodingResult,
    QAInput,
    QAResult,
    ResearchInput,
    ResearchResult,
)
from forgeagent.tools.base import ToolContext, ToolInput, tool


async def _require_spawn(ctx: ToolContext, role: str):
    if ctx.spawn is None:
        raise ToolError(
            f"spawn_{role} is only available to the orchestrator",
            code="orchestration.no_spawn",
            context={"role": role},
        )
    return ctx.spawn


# --------------------------------------------------------------------------- research


class SpawnResearchIn(ToolInput):
    instruction: str
    goal: str


@tool(
    namespace="orchestration",
    name="spawn_research",
    description=(
        "Spawn an isolated RESEARCH subagent (read-only) to understand the repository "
        "and return relevant files, recommendations, risks, and evidence."
    ),
    Input=SpawnResearchIn,
    Output=ResearchResult,
    cost_hint=10,
)
async def spawn_research(inp: SpawnResearchIn, ctx: ToolContext) -> ResearchResult:
    spawn = await _require_spawn(ctx, "research")
    result = await spawn("research", inp.instruction, ResearchInput(goal=inp.goal))
    return result  # already a ResearchResult


# --------------------------------------------------------------------------- coding


class SpawnCodingIn(ToolInput):
    instruction: str
    coding_input: CodingInput


@tool(
    namespace="orchestration",
    name="spawn_coding",
    description=(
        "Spawn an isolated CODING subagent to implement the change and write tests. Pass "
        "a CodingInput built from the research stage's relevant_files."
    ),
    Input=SpawnCodingIn,
    Output=CodingResult,
    cost_hint=10,
)
async def spawn_coding(inp: SpawnCodingIn, ctx: ToolContext) -> CodingResult:
    spawn = await _require_spawn(ctx, "coding")
    result = await spawn("coding", inp.instruction, inp.coding_input)
    return result


# --------------------------------------------------------------------------- qa


class SpawnQAIn(ToolInput):
    instruction: str
    qa_input: QAInput


@tool(
    namespace="orchestration",
    name="spawn_qa",
    description=(
        "Spawn an isolated QA subagent to validate the coding stage's changes and return "
        "pass/fail with failures and recommendations. Pass a QAInput built from the "
        "CodingResult."
    ),
    Input=SpawnQAIn,
    Output=QAResult,
    cost_hint=10,
)
async def spawn_qa(inp: SpawnQAIn, ctx: ToolContext) -> QAResult:
    spawn = await _require_spawn(ctx, "qa")
    result = await spawn("qa", inp.instruction, inp.qa_input)
    return result


__all__ = ["spawn_coding", "spawn_qa", "spawn_research"]
