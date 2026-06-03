"""Context-manager compaction tests — the deepest unit suite.

All deterministic: a heuristic token counter plus a constant/echo summarizer reproduce
the exact compaction trigger and outcome with no model or network.
"""

from __future__ import annotations

import pytest

from forgeagent.agent.context import ContextManager, HeuristicTokenCounter, TokenBudget
from forgeagent.agent.state import ExecutionState
from forgeagent.errors import ContextOverflowError
from forgeagent.llm.base import ToolCall
from forgeagent.llm.scripted_client import ConstantSummarizer
from forgeagent.models.plan import Plan, PlanStep
from forgeagent.tools.executor import ToolResult


def _state(n_steps: int = 3) -> ExecutionState:
    plan = Plan(
        goal="long-horizon task",
        steps=[PlanStep(id=f"step-{i}", description=f"do {i}") for i in range(1, n_steps + 1)],
        success_criteria=["everything works"],
    )
    return ExecutionState(task_id="ctx-test", goal="long-horizon task", plan=plan)


def _append(state: ExecutionState, i: int, *, step_id: str, big: bool = True) -> None:
    payload = ("x" * 400) if big else "ok"
    state.current_step = step_id
    state.append_tool_result(
        ToolCall(id=f"c{i}", name="filesystem.read_file", input={"path": f"f{i}.py"}),
        ToolResult(tool="filesystem.read_file", ok=True, output={"content": payload}),
    )


def _cm(*, summarizer=None, window=6, soft=0.7, limit=2000) -> ContextManager:
    return ContextManager(
        system_prompt="SYSTEM",
        budget=TokenBudget(model_limit=limit, reserve_output=0, soft_ratio=soft, target_ratio=0.4),
        counter=HeuristicTokenCounter(),
        summarizer=summarizer,
        recent_window=window,
    )


async def test_no_compaction_under_soft_limit() -> None:
    state = _state()
    _append(state, 1, step_id="step-1", big=False)
    cm = _cm()
    assert await cm.maybe_compact(state) is False
    assert cm.compactions == 0
    assert not any(e.summarized for e in state.tool_history)


async def test_compaction_triggers_over_soft_limit() -> None:
    state = _state()
    for i in range(1, 13):  # 12 large exchanges -> over a small budget
        _append(state, i, step_id=f"step-{((i - 1) % 3) + 1}")
    cm = _cm(summarizer=ConstantSummarizer(), window=4)
    assert cm.over_soft_limit(state) is True
    compacted = await cm.maybe_compact(state)
    assert compacted is True
    assert cm.compactions >= 1


async def test_recent_window_preserved_verbatim() -> None:
    state = _state()
    for i in range(1, 13):
        _append(state, i, step_id="step-1")
    cm = _cm(summarizer=ConstantSummarizer(), window=4)
    await cm.maybe_compact(state)
    live = [e for e in state.tool_history if not e.summarized]
    # The 4 most recent exchanges remain verbatim.
    assert [e.call_id for e in live[-4:]] == ["c9", "c10", "c11", "c12"]
    assert all(e.summarized for e in state.tool_history[:-4]) or len(live) <= 4


async def test_plan_never_summarized_and_always_rendered() -> None:
    state = _state()
    for i in range(1, 13):
        _append(state, i, step_id="step-2")
    cm = _cm(summarizer=ConstantSummarizer(), window=2)
    await cm.maybe_compact(state)
    system_msg = cm.build_messages(state)[0]
    assert "CURRENT PLAN" in system_msg.text
    assert "step-1" in system_msg.text and "step-2" in system_msg.text
    assert "success_criteria" not in system_msg.text  # rendered, not raw json
    assert "everything works" in system_msg.text


async def test_rolling_summary_is_monotonic() -> None:
    """A second compaction feeds the prior summary back in — history isn't re-summarized."""

    seen_prior: list[str] = []

    class RecordingSummarizer(ConstantSummarizer):
        async def complete(self, messages, *, tools=None, max_tokens=4096, temperature=0.0):
            user = next(m for m in messages if m.role == "user").text or ""
            seen_prior.append(user)
            self.calls += 1
            return await super().complete(
                messages, tools=tools, max_tokens=max_tokens, temperature=temperature
            )

    state = _state()
    cm = _cm(summarizer=RecordingSummarizer(summary="SUMMARY_V"), window=2)
    for i in range(1, 13):
        _append(state, i, step_id="step-1")
    assert await cm.maybe_compact(state) is True  # first compaction fires
    for i in range(13, 25):
        _append(state, i, step_id="step-2")
    assert await cm.maybe_compact(state) is True  # second compaction fires

    # The second summarization must have received the prior summary as input.
    assert any("PRIOR SUMMARY" in p for p in seen_prior)
    assert state.running_summary == "SUMMARY_V"


async def test_pairing_invariant_holds_after_compaction() -> None:
    state = _state()
    for i in range(1, 13):
        _append(state, i, step_id="step-1")
    cm = _cm(summarizer=ConstantSummarizer(), window=3)
    await cm.maybe_compact(state)
    messages = cm.build_messages(state)
    for i, m in enumerate(messages):
        if m.role == "assistant" and m.tool_calls:
            nxt = messages[i + 1]
            assert nxt.role == "user" and nxt.tool_results
        if m.role == "user" and m.tool_results:
            prev = messages[i - 1]
            assert prev.role == "assistant" and prev.tool_calls
            assert prev.tool_calls[0].id == m.tool_results[0].tool_call_id


async def test_summary_appears_in_built_messages() -> None:
    state = _state()
    for i in range(1, 13):
        _append(state, i, step_id="step-1")
    cm = _cm(summarizer=ConstantSummarizer(summary="THE_SUMMARY"), window=3)
    await cm.maybe_compact(state)
    texts = [m.text for m in cm.build_messages(state) if m.text]
    assert any("THE_SUMMARY" in t for t in texts)


async def test_step_anchored_grouping() -> None:
    """The batch handed to the summarizer is grouped by plan step id."""

    captured: dict[str, str] = {}

    class CapturingSummarizer(ConstantSummarizer):
        async def complete(self, messages, *, tools=None, max_tokens=4096, temperature=0.0):
            captured["user"] = next(m for m in messages if m.role == "user").text or ""
            self.calls += 1
            return await super().complete(messages, tools=tools, max_tokens=max_tokens)

    state = _state()
    for i in range(1, 13):
        _append(state, i, step_id=f"step-{((i - 1) % 3) + 1}")
    cm = _cm(summarizer=CapturingSummarizer(), window=2)
    await cm.maybe_compact(state)
    assert "## step-1" in captured["user"]
    assert "## step-2" in captured["user"]


async def test_overflow_raises_when_plan_alone_too_big() -> None:
    # A tiny usable budget that even the plan/system block cannot fit under.
    cm = ContextManager(
        system_prompt="S" * 4000,
        budget=TokenBudget(model_limit=50, reserve_output=0, soft_ratio=0.5),
        counter=HeuristicTokenCounter(),
        summarizer=ConstantSummarizer(),
        recent_window=0,
    )
    state = _state()
    for i in range(1, 5):
        _append(state, i, step_id="step-1")
    with pytest.raises(ContextOverflowError):
        await cm.maybe_compact(state)


async def test_fallback_summarizer_preserves_information() -> None:
    """With no summarizer, compaction still folds history structurally (no data loss)."""

    state = _state()
    for i in range(1, 13):
        _append(state, i, step_id="step-1")
    cm = _cm(summarizer=None, window=3)
    await cm.maybe_compact(state)
    assert state.running_summary  # non-empty structural summary
    assert "filesystem.read_file" in state.running_summary
