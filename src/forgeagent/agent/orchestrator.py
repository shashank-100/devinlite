"""The orchestrator — the parent agent.

It owns the run: it plans, drives its own loop (scoped to planning, memory, and the
``orchestration`` spawn tools), delegates substantive work to isolated subagents, and
assembles the final :class:`ExecutionReport`. The orchestrator is the *only* agent whose
``ToolContext`` carries a ``spawn`` capability; that capability is a dispatch over the
role-specialized :class:`SubagentRunner` instances, and it records each subagent result
so the report can be composed from structured outputs rather than text.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from pydantic import BaseModel

from forgeagent.agent.context import ContextManager, TokenBudget
from forgeagent.agent.loop import AgentLoop
from forgeagent.agent.memory import MemoryStore
from forgeagent.agent.planner import Planner
from forgeagent.agent.state import Artifact, ExecutionState
from forgeagent.agent.subagents import (
    CodingSubagent,
    QASubagent,
    ResearchSubagent,
    SharedServices,
)
from forgeagent.errors import SubagentError
from forgeagent.llm.base import LLMClient
from forgeagent.models.results import (
    CodingResult,
    ExecutionReport,
    QAResult,
    ResearchResult,
)
from forgeagent.observability.logging import bind_contextvars, get_logger, unbind_contextvars
from forgeagent.observability.metrics import METRICS
from forgeagent.resilience.ratelimit import LimiterRegistry
from forgeagent.resilience.retry import make_tool_retry_runner
from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace

ORCHESTRATOR_SYSTEM = (
    "You are the ORCHESTRATOR of an autonomous software-engineering system. You do not "
    "edit code directly. Instead you: (1) follow the plan; (2) spawn a RESEARCH subagent "
    "to understand the repo; (3) spawn a CODING subagent, passing the research's "
    "relevant_files; (4) spawn a QA subagent, passing the coding result; (5) finish. Use "
    "the orchestration.spawn_* tools and the planning/memory tools. Keep the plan current."
)

ORCHESTRATOR_NAMESPACES = ("orchestration", "planning", "memory")


class Orchestrator:
    """Coordinates planner + subagents into one long-horizon run."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        registry: ToolRegistry,
        workspace: Workspace,
        budget: TokenBudget | None = None,
        summarizer: LLMClient | None = None,
        max_iters: int = 60,
        subagent_max_iters: int = 40,
        on_persist: Callable[[ExecutionState], None] | None = None,
        limiters: LimiterRegistry | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.workspace = workspace
        self.budget = budget or TokenBudget()
        self.summarizer = summarizer
        self.max_iters = max_iters
        self.subagent_max_iters = subagent_max_iters
        self._on_persist = on_persist
        self._limiters = limiters
        self._limiter_provider = limiters.for_class if limiters else None
        self._tool_retry = make_tool_retry_runner()
        self._planner = Planner(llm)
        self._runners = {
            "research": ResearchSubagent(),
            "coding": CodingSubagent(),
            "qa": QASubagent(),
        }
        # Structured results captured as subagents complete (composability record).
        self.research_result: ResearchResult | None = None
        self.coding_result: CodingResult | None = None
        self.qa_result: QAResult | None = None
        #: Sum of tool calls made inside spawned subagents (their isolated histories).
        self._subagent_tool_calls = 0

    async def run(self, *, task_id: str, goal: str) -> ExecutionReport:
        bind_contextvars(role="orchestrator", task_id=task_id)
        log = get_logger("forgeagent.orchestrator")
        start = time.perf_counter()
        try:
            plan = await self._planner.create(goal)
            state = ExecutionState(
                task_id=task_id, goal=goal, plan=plan, status="running", role="orchestrator"
            )

            shared = SharedServices(
                llm=self.llm,
                registry=self.registry,
                workspace=self.workspace,
                budget=self.budget,
                summarizer=self.summarizer,
                max_iters=self.subagent_max_iters,
                retry_runner=self._tool_retry,
                limiter_provider=self._limiter_provider,
            )

            # The orchestrator's spawn capability: a dispatch over isolated runners that
            # records each structured result for composition into the report.
            async def spawn(role: str, instruction: str, inputs: BaseModel) -> BaseModel:
                runner = self._runners.get(role)
                if runner is None:
                    raise SubagentError(
                        f"unknown subagent role: {role}",
                        code="orchestration.unknown_role",
                        context={"role": role},
                    )
                METRICS.incr("subagents_spawned")
                sub = await runner.run(instruction=instruction, inputs=inputs, shared=shared)
                self._subagent_tool_calls += sub.state.tool_call_count
                self._record(role, sub.result, state)
                return sub.result

            scoped = self.registry.scoped(ORCHESTRATOR_NAMESPACES)
            executor = ToolExecutor(
                scoped,
                retry_runner=self._tool_retry,
                limiter_provider=self._limiter_provider,
            )
            context = ContextManager(
                system_prompt=ORCHESTRATOR_SYSTEM,
                budget=self.budget.clone(),
                summarizer=self.summarizer,
            )
            tool_ctx = ToolContext(
                task_id=task_id,
                workspace=self.workspace,
                logger=log,
                memory=MemoryStore(),
                spawn=spawn,  # only the orchestrator gets this
            )
            loop = AgentLoop(
                llm=self.llm,
                executor=executor,
                context=context,
                registry=scoped,
                state=state,
                tool_ctx=tool_ctx,
                max_iters=self.max_iters,
                on_persist=self._on_persist,
            )
            final = await loop.run()

            success = self.qa_result.passed if self.qa_result else False
            report = ExecutionReport(
                task_id=task_id,
                goal=goal,
                success=success,
                plan=final.plan,
                research=self.research_result,
                coding=self.coding_result,
                qa=self.qa_result,
                tool_call_count=self._total_tool_calls(final),
                duration_s=round(time.perf_counter() - start, 3),
            )
            log.info(
                "orchestrator.done",
                success=success,
                tool_calls=report.tool_call_count,
                duration_s=report.duration_s,
            )
            return report
        finally:
            unbind_contextvars("role", "task_id")

    def _record(self, role: str, result: BaseModel, state: ExecutionState) -> None:
        if isinstance(result, ResearchResult):
            self.research_result = result
            state.add_artifact(
                Artifact(
                    id="research",
                    kind="report",
                    summary=f"{len(result.relevant_files)} relevant files identified",
                )
            )
        elif isinstance(result, CodingResult):
            self.coding_result = result
            state.add_artifact(
                Artifact(
                    id="coding",
                    kind="diff",
                    summary=result.changes_summary[:120],
                )
            )
        elif isinstance(result, QAResult):
            self.qa_result = result
            state.add_artifact(
                Artifact(id="qa", kind="report", summary=f"passed={result.passed}")
            )

    def _total_tool_calls(self, state: ExecutionState) -> int:
        """Orchestrator calls plus every subagent's calls — the true long-horizon count."""

        return state.tool_call_count + self._subagent_tool_calls


__all__ = ["Orchestrator"]
