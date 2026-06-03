"""The agent loop.

One loop body, used by both the orchestrator and every subagent — and identical whether
the LLM client is real or scripted. Each iteration:

1. the :class:`ContextManager` compiles the bounded message list from state;
2. the loop sends it to the LLM with the (scoped) tool specs;
3. for each tool call the model makes, the :class:`ToolExecutor` runs it and the result
   is appended to state's tool history;
4. the loop persists, then asks the context manager whether to compact.

Crucially, the loop contains **no per-tool dispatch**: it forwards whatever tool name the
model chose to the executor. Tool *selection* is the model's; routing is the registry's.
The loop ends when the model returns a terminal turn, the step budget is hit, or the plan
is complete.
"""

from __future__ import annotations

from collections.abc import Callable

from forgeagent.agent.context import ContextManager
from forgeagent.agent.state import ExecutionState
from forgeagent.llm.base import LLMClient
from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ScopedRegistry, ToolRegistry


class AgentLoop:
    """Drives an :class:`ExecutionState` to completion via an LLM and tools."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        executor: ToolExecutor,
        context: ContextManager,
        registry: ToolRegistry | ScopedRegistry,
        state: ExecutionState,
        tool_ctx: ToolContext,
        max_iters: int = 60,
        on_persist: Callable[[ExecutionState], None] | None = None,
    ) -> None:
        self.llm = llm
        self.executor = executor
        self.context = context
        self.registry = registry
        self.state = state
        self.tool_ctx = tool_ctx
        self.max_iters = max_iters
        self._on_persist = on_persist or (lambda _s: None)
        self.log = tool_ctx.logger.bind(role=state.role, task_id=state.task_id)
        # Expose live state to planning/memory tools that operate on it.
        self.tool_ctx.extras["state"] = state

    async def run(self) -> ExecutionState:
        """Run until the model finishes, the plan completes, or the budget is hit."""

        self.state.status = "running"
        specs = self.registry.specs()
        for i in range(self.max_iters):
            messages = self.context.build_messages(self.state)
            resp = await self.llm.complete(messages, tools=specs, max_tokens=4096)

            if resp.tool_calls:
                for call in resp.tool_calls:
                    result = await self.executor.execute(call.name, call.input, self.tool_ctx)
                    tokens = self.context.counter.count_text(result.render())
                    self.state.append_tool_result(call, result, tokens_estimate=tokens)
                    self.log.info(
                        "loop.tool",
                        iter=i,
                        tool=call.name,
                        ok=result.ok,
                        calls=self.state.tool_call_count,
                    )
                self._on_persist(self.state)
                if await self.context.maybe_compact(self.state):
                    self.log.info("loop.compacted", calls=self.state.tool_call_count)
            else:
                if resp.text:
                    self.state.add_observation(
                        resp.text, tokens_estimate=self.context.counter.count_text(resp.text)
                    )
                if resp.is_terminal():
                    self.log.info("loop.terminal", iter=i, calls=self.state.tool_call_count)
                    break

            if self.state.plan.is_complete():
                self.log.info("loop.plan_complete", calls=self.state.tool_call_count)
                break
        else:
            self.log.warning("loop.max_iters", max_iters=self.max_iters)

        if self.state.status == "running":
            self.state.status = "done"
        self._on_persist(self.state)
        return self.state


__all__ = ["AgentLoop"]
