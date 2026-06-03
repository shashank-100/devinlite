"""Subagent runner — real isolation, not a relabelled function call.

A :class:`SubagentRunner` constructs a *child* agent that:

* has its **own** :class:`ExecutionState` (fresh tool history, observations, current
  step) — the parent's state is never passed in mutably;
* has its **own** :class:`ContextManager` with an independent cloned token budget, so
  the child's compaction never perturbs the parent's context;
* sees only a :class:`ScopedRegistry` **view** limited to its role's namespaces (minus a
  deny-set), so it literally cannot call tools outside its remit;
* has its **own** :class:`MemoryStore`, so child memory writes can't clobber the parent;
* receives **no spawn capability** in its ``ToolContext``, so it cannot recurse.

Only two things cross the isolation boundary, both structured: the typed ``inputs`` model
going in, and the validated ``result_model`` coming out. Everything else is constructed
fresh per child. This is what makes the isolation a property of construction rather than
of discipline.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from forgeagent.agent.context import ContextManager, TokenBudget
from forgeagent.agent.loop import AgentLoop
from forgeagent.agent.memory import MemoryStore
from forgeagent.agent.state import ExecutionState
from forgeagent.errors import SubagentError
from forgeagent.llm.base import LLMClient, Message
from forgeagent.models.plan import Plan, PlanStep
from forgeagent.observability.logging import bind_contextvars, get_logger, unbind_contextvars
from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


@dataclass
class SharedServices:
    """Services that subagents may legitimately share with the parent.

    Note what is *not* here: ExecutionState, ContextManager, and MemoryStore — those are
    constructed fresh per child to enforce isolation. The registry is shared but only as
    a source to derive *scoped views* from; the workspace is shared because the agents
    collaborate on one repo, but every access still goes through the jail.
    """

    llm: LLMClient
    registry: ToolRegistry
    workspace: Workspace
    budget: TokenBudget
    summarizer: LLMClient | None = None
    max_iters: int = 40
    #: Optional resilience injections shared with subagents' executors.
    retry_runner: Any | None = None
    limiter_provider: Any | None = None


@dataclass
class SubagentResult:
    """A subagent's structured return plus a handle to its (isolated) final state."""

    role: str
    task_id: str
    result: BaseModel
    state: ExecutionState


class SubagentRunner:
    """Base class for role-specialized subagents."""

    role: str = "subagent"
    allowed_namespaces: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    result_model: type[BaseModel] = BaseModel
    system_prompt: str = ""
    result_instruction: str = (
        "Now return ONLY a JSON object matching the required result schema."
    )

    async def run(
        self,
        *,
        instruction: str,
        inputs: BaseModel,
        shared: SharedServices,
    ) -> SubagentResult:
        """Build an isolated child agent, run it, and extract a structured result."""

        child_task_id = f"{self.role}-{uuid4().hex[:8]}"
        bind_contextvars(role=self.role, task_id=child_task_id)
        log = get_logger(f"forgeagent.subagent.{self.role}")
        try:
            # --- isolated state (fresh; parent state is NOT shared) ---
            state = ExecutionState(
                task_id=child_task_id,
                goal=instruction,
                plan=self._seed_plan(instruction),
                status="running",
                role=self.role,
            )

            # --- scoped registry view (cannot see out-of-role tools) ---
            scoped = shared.registry.scoped(self.allowed_namespaces, deny=self.deny)
            executor = ToolExecutor(
                scoped,
                retry_runner=shared.retry_runner,
                limiter_provider=shared.limiter_provider,
            )

            # --- isolated context manager with an independent budget ---
            context = ContextManager(
                system_prompt=self._render_system(inputs),
                budget=shared.budget.clone(),
                summarizer=shared.summarizer,
            )

            # --- isolated memory + a context WITHOUT spawn (no recursion) ---
            memory = MemoryStore()
            tool_ctx = ToolContext(
                task_id=child_task_id,
                workspace=shared.workspace,
                logger=log,
                memory=memory,
                spawn=None,  # subagents cannot spawn
            )

            loop = AgentLoop(
                llm=shared.llm,
                executor=executor,
                context=context,
                registry=scoped,
                state=state,
                tool_ctx=tool_ctx,
                max_iters=shared.max_iters,
            )
            final = await loop.run()
            result = await self._extract_result(shared.llm, final, context)
            log.info("subagent.done", calls=final.tool_call_count, role=self.role)
            return SubagentResult(
                role=self.role, task_id=child_task_id, result=result, state=final
            )
        finally:
            unbind_contextvars("role", "task_id")

    # -- overridable hooks --------------------------------------------------
    def _seed_plan(self, instruction: str) -> Plan:
        """A minimal default plan; roles may override for richer structure."""

        return Plan(
            goal=instruction,
            steps=[PlanStep(id="step-1", description=instruction)],
            success_criteria=[f"{self.role} produced a valid structured result"],
        )

    def _render_system(self, inputs: BaseModel) -> str:
        return (
            f"{self.system_prompt}\n\n--- INPUTS ---\n{inputs.model_dump_json(indent=2)}"
        )

    async def _extract_result(
        self, llm: LLMClient, state: ExecutionState, context: ContextManager
    ) -> BaseModel:
        """Ask the model for a final structured result and validate it.

        The full (compacted) execution context is provided so the result reflects what
        the subagent actually did. Validation failures raise :class:`SubagentError`,
        carrying the child's task id for debugging.
        """

        messages = context.build_messages(state)
        schema = json.dumps(self.result_model.model_json_schema())
        messages.append(
            Message.user(
                f"{self.result_instruction}\n\nThe JSON must validate against this schema:\n{schema}"
            )
        )
        resp = await llm.complete(messages, max_tokens=2048)
        text = resp.text or ""
        data = _extract_json(text, role=self.role, task_id=state.task_id)
        try:
            return self.result_model.model_validate(data)
        except PydanticValidationError as exc:
            raise SubagentError(
                f"{self.role} subagent returned an invalid result",
                child_task_id=state.task_id,
                code="subagent.invalid_result",
                context={"errors": exc.errors(include_url=False)},
            ) from exc


def _extract_json(text: str, *, role: str, task_id: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise SubagentError(
            f"{role} subagent did not return a JSON result",
            child_task_id=task_id,
            code="subagent.no_json",
            context={"preview": text[:200]},
        )
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise SubagentError(
            f"{role} subagent returned invalid JSON: {exc}",
            child_task_id=task_id,
            code="subagent.bad_json",
            context={"preview": text[:200]},
        ) from exc


def _ns(*names: str) -> tuple[str, ...]:
    return tuple(names)


def _deny_writes() -> Iterable[str]:
    return ("filesystem.write_file", "filesystem.delete_file", "filesystem.append_file", "filesystem.patch_file", "filesystem.move_path")


__all__ = ["SharedServices", "SubagentResult", "SubagentRunner"]
