"""End-to-end single-agent loop driven by the scripted LLM client.

Proves the Phase-2 loop runs a multi-call task to completion without subagents: build
messages -> model picks tools -> executor runs them -> history accumulates -> terminal.
"""

from __future__ import annotations

from forgeagent.agent.context import ContextManager
from forgeagent.agent.loop import AgentLoop
from forgeagent.agent.state import ExecutionState
from forgeagent.llm.scripted_client import ScriptedLLMClient, ScriptedTurn, call, turn
from forgeagent.models.plan import Plan, PlanStep
from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ToolRegistry


def _plan() -> Plan:
    return Plan(
        goal="write and verify a file",
        steps=[
            PlanStep(id="step-1", description="write the file"),
            PlanStep(id="step-2", description="read it back", depends_on=["step-1"]),
        ],
        success_criteria=["file exists with expected content"],
    )


async def test_loop_runs_to_completion(tmp_path, tool_ctx: ToolContext) -> None:
    registry = ToolRegistry()
    registry.discover()
    executor = ToolExecutor(registry)

    script = [
        turn(call("filesystem.write_file", path="a.txt", content="hello world")),
        turn(call("filesystem.read_file", path="a.txt")),
        turn(call("filesystem.stat_path", path="a.txt")),
        ScriptedTurn(text="Done: file written and verified.", stop_reason="end_turn"),
    ]
    llm = ScriptedLLMClient(script)

    state = ExecutionState(task_id="t1", goal="write and verify a file", plan=_plan())
    ctx = ContextManager(system_prompt="You are a coding agent.")
    loop = AgentLoop(
        llm=llm,
        executor=executor,
        context=ctx,
        registry=registry,
        state=state,
        tool_ctx=tool_ctx,
    )
    final = await loop.run()

    assert final.status == "done"
    assert final.tool_call_count == 3
    assert all(e.ok for e in final.tool_history)
    # The file really exists in the workspace.
    assert (tool_ctx.workspace.root / "a.txt").read_text() == "hello world"


async def test_loop_records_failures_without_aborting(tool_ctx: ToolContext) -> None:
    registry = ToolRegistry()
    registry.discover()
    executor = ToolExecutor(registry)

    script = [
        turn(call("filesystem.read_file", path="missing.txt")),  # will fail
        turn(call("filesystem.write_file", path="missing.txt", content="now here")),
        turn(call("filesystem.read_file", path="missing.txt")),  # now succeeds
        ScriptedTurn(text="Recovered.", stop_reason="end_turn"),
    ]
    llm = ScriptedLLMClient(script)
    state = ExecutionState(task_id="t2", goal="recover from a failure", plan=_plan())
    ctx = ContextManager(system_prompt="agent")
    loop = AgentLoop(
        llm=llm, executor=executor, context=ctx, registry=registry, state=state, tool_ctx=tool_ctx
    )
    final = await loop.run()

    assert final.tool_call_count == 3
    assert final.tool_history[0].ok is False  # the failure is recorded, not raised
    assert final.tool_history[2].ok is True
    assert final.status == "done"


def test_build_messages_pairs_tool_use_and_result(tool_ctx: ToolContext) -> None:
    state = ExecutionState(task_id="t3", goal="g", plan=_plan())
    from forgeagent.llm.base import ToolCall
    from forgeagent.tools.executor import ToolResult

    state.append_tool_result(
        ToolCall(id="c1", name="filesystem.read_file", input={"path": "a"}),
        ToolResult(tool="filesystem.read_file", ok=True, output={"content": "x"}),
    )
    ctx = ContextManager(system_prompt="agent")
    messages = ctx.build_messages(state)
    # Every assistant tool_use must be immediately followed by a user tool_result.
    for i, m in enumerate(messages):
        if m.role == "assistant" and m.tool_calls:
            nxt = messages[i + 1]
            assert nxt.role == "user" and nxt.tool_results
            assert nxt.tool_results[0].tool_call_id == m.tool_calls[0].id
