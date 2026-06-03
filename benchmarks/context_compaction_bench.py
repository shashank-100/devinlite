"""Context-compaction benchmark.

Simulates a long-horizon run by appending many tool exchanges to an ExecutionState and
measuring (a) how many tokens the context would occupy *without* compaction versus
*with* it, and (b) a coherence check: after compaction, is the plan still rendered
verbatim and is every live tool exchange still paired?

Run: ``uv run python benchmarks/context_compaction_bench.py``
"""

from __future__ import annotations

import asyncio

from forgeagent.agent.context import ContextManager, HeuristicTokenCounter, TokenBudget
from forgeagent.agent.state import ExecutionState
from forgeagent.llm.base import ToolCall
from forgeagent.llm.scripted_client import ConstantSummarizer
from forgeagent.models.plan import Plan, PlanStep
from forgeagent.tools.executor import ToolResult


def _build_state(n: int) -> ExecutionState:
    plan = Plan(
        goal="Add rate limiting middleware to a FastAPI service",
        steps=[
            PlanStep(id=f"step-{i}", description=desc)
            for i, desc in enumerate(
                [
                    "inspect repository layout",
                    "locate the app factory",
                    "add the limiter dependency",
                    "implement middleware",
                    "write tests",
                    "run tests and fix failures",
                ],
                start=1,
            )
        ],
        success_criteria=["pytest passes", "middleware applied to all routes"],
    )
    state = ExecutionState(task_id="bench", goal=plan.goal, plan=plan)
    for i in range(1, n + 1):
        state.current_step = f"step-{((i - 1) % 6) + 1}"
        state.append_tool_result(
            ToolCall(
                id=f"c{i}",
                name="filesystem.read_file",
                input={"path": f"src/module_{i}.py"},
            ),
            ToolResult(
                tool="filesystem.read_file",
                ok=True,
                output={"content": "def handler():\n    " + ("pass  # body\n    " * 40)},
            ),
        )
    return state


def _pairing_ok(messages) -> bool:
    for i, m in enumerate(messages):
        if m.role == "assistant" and m.tool_calls:
            nxt = messages[i + 1]
            if not (nxt.role == "user" and nxt.tool_results):
                return False
    return True


async def main() -> None:
    n_calls = 80
    counter = HeuristicTokenCounter()

    # Without compaction: a manager whose budget is effectively infinite.
    no_compact = ContextManager(
        system_prompt="You are an autonomous coding agent.",
        budget=TokenBudget(model_limit=10_000_000, reserve_output=0),
        counter=counter,
    )
    state_raw = _build_state(n_calls)
    raw_tokens = no_compact.estimate_tokens(state_raw)

    # With compaction: a realistic budget and a (constant) summarizer.
    cm = ContextManager(
        system_prompt="You are an autonomous coding agent.",
        budget=TokenBudget(model_limit=8_000, reserve_output=1_000, soft_ratio=0.7, target_ratio=0.4),
        counter=counter,
        summarizer=ConstantSummarizer(
            summary="Inspected repo and located the FastAPI app factory; began adding the "
            "rate-limit dependency and middleware across the prior steps."
        ),
        recent_window=6,
    )
    state = _build_state(n_calls)
    before = cm.estimate_tokens(state)
    # Compact repeatedly until the context is stable under the budget.
    compactions = 0
    while await cm.maybe_compact(state):
        compactions += 1
        if compactions > 50:
            break
    after = cm.estimate_tokens(state)

    messages = cm.build_messages(state)
    system_text = messages[0].text or ""
    live = [e for e in state.tool_history if not e.summarized]

    print("=== Context Compaction Benchmark ===")
    print(f"tool calls simulated        : {n_calls}")
    print(f"tokens WITHOUT compaction   : {raw_tokens:,}")
    print(f"tokens BEFORE compaction    : {before:,}")
    print(f"tokens AFTER compaction     : {after:,}")
    print(f"reduction                   : {100 * (1 - after / before):.1f}%")
    print(f"compactions performed       : {compactions}")
    print(f"live exchanges retained     : {len(live)} (recent_window={cm.recent_window})")
    print()
    print("--- coherence checks ---")
    print(f"plan rendered verbatim      : {'CURRENT PLAN' in system_text}")
    print(f"all 6 steps present         : {all(f'step-{i}' in system_text for i in range(1, 7))}")
    print(f"success criteria present    : {'pytest passes' in system_text}")
    print(f"tool_use/result pairing ok  : {_pairing_ok(messages)}")
    print(f"running summary non-empty   : {bool(state.running_summary)}")


if __name__ == "__main__":
    asyncio.run(main())
