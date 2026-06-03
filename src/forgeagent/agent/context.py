"""Context management — the explicit token-budgeted message compiler.

This is the heart of long-horizon coherence. Rather than letting a message list grow
unbounded, the :class:`ContextManager` rebuilds the LLM context from structured
:class:`~forgeagent.agent.state.ExecutionState` on every turn, applying **tiered
retention**:

* **Tier 0 (always verbatim):** the system prompt, the current ``Plan`` (re-rendered
  from structured state), the running summary, and the last ``recent_window`` tool
  exchanges. These are never compacted, which is what preserves plan coherence.
* **Tier 1 (summarizable):** older tool exchanges. When the rendered context exceeds a
  soft fraction of the usable budget, the not-yet-summarized exchanges older than the
  recent window are folded — **grouped by the plan step they served** — into a
  *monotonic rolling summary* (the prior summary is fed back so history is never
  re-summarized), then marked ``summarized`` and dropped from verbatim rendering.
* **Tier 2 (offloaded):** artifacts and observations are kept as compact references in
  the system block; full content remains fetchable via tools (``memory.recall`` /
  ``filesystem.read_file``).

Two invariants make this safe against real providers:

1. **Pairing** — compaction only ever drops *whole* tool exchanges, so a ``tool_result``
   is never left without its ``tool_use`` (which would 400 on Anthropic).
2. **Coherence** — the plan and current step are structured data re-rendered every turn,
   never summarized, so the model always sees an authoritative, current plan even after
   the raw history that produced it has been compacted away.

Compaction is deterministically testable: the token counter and the summarizer are both
injectable, so a heuristic counter + a constant summarizer reproduce the exact trigger
and outcome with no model or network.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Protocol

from pydantic import BaseModel

from forgeagent.agent.state import ExecutionState, ToolHistoryEntry
from forgeagent.errors import ContextOverflowError
from forgeagent.llm.base import LLMClient, Message, ToolCall, ToolResultBlock
from forgeagent.observability.metrics import METRICS


class TokenCounter(Protocol):
    """Counts tokens for a list of messages. Injectable for deterministic tests."""

    def count_messages(self, messages: list[Message]) -> int: ...

    def count_text(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """A deterministic, model-free counter (~4 chars/token).

    Used in tests and as a safe default so context behavior is reproducible without a
    tokenizer. The real path can swap in :class:`LiteLLMTokenCounter`.
    """

    def __init__(self, chars_per_token: int = 4) -> None:
        self._cpt = max(1, chars_per_token)

    def count_text(self, text: str) -> int:
        return (len(text) + self._cpt - 1) // self._cpt

    def count_messages(self, messages: list[Message]) -> int:
        total = 0
        for m in messages:
            if m.text:
                total += self.count_text(m.text)
            for tc in m.tool_calls:
                total += self.count_text(tc.name) + self.count_text(str(tc.input))
            for tr in m.tool_results:
                total += self.count_text(tr.content)
            total += 4  # per-message overhead
        return total


class LiteLLMTokenCounter:
    """Token counter backed by litellm's tokenizer for a given model."""

    def __init__(self, model: str) -> None:
        self.model = model

    def count_text(self, text: str) -> int:
        import litellm

        return int(litellm.token_counter(model=self.model, text=text))

    def count_messages(self, messages: list[Message]) -> int:
        import litellm

        from forgeagent.llm.messages import to_litellm_messages

        return int(
            litellm.token_counter(model=self.model, messages=to_litellm_messages(messages))
        )


class TokenBudget(BaseModel):
    """The token budget governing compaction decisions."""

    model_limit: int = 200_000
    reserve_output: int = 8_000
    soft_ratio: float = 0.70
    #: After compaction, aim to be at or below this fraction of usable budget.
    target_ratio: float = 0.50

    @property
    def usable(self) -> int:
        return max(1, self.model_limit - self.reserve_output)

    @property
    def soft_limit(self) -> int:
        return int(self.usable * self.soft_ratio)

    @property
    def target_limit(self) -> int:
        return int(self.usable * self.target_ratio)

    def clone(self) -> TokenBudget:
        """A fresh copy — used to give each subagent its own independent budget."""

        return TokenBudget(**self.model_dump())


_SUMMARIZER_SYSTEM = """You compress an autonomous agent's earlier execution history into \
a compact progress log. You receive (a) the prior running summary, if any, and (b) a \
batch of tool calls grouped by plan step. Produce a terse, factual summary that preserves:
- which plan steps were worked and their outcome,
- files created/modified and key paths,
- important findings, decisions, and errors (with how they were handled).
Write 1-2 sentences per plan step. Do not invent detail. Output only the summary text."""


class ContextManager:
    """Compiles ``ExecutionState`` into a bounded message list each turn.

    ``summarizer`` is an :class:`LLMClient` used only for compaction (typically a cheap
    model). If omitted, compaction falls back to a deterministic structural summary so
    the manager never hard-depends on a network call.
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        budget: TokenBudget | None = None,
        counter: TokenCounter | None = None,
        summarizer: LLMClient | None = None,
        recent_window: int = 6,
    ) -> None:
        self.system_prompt = system_prompt
        self.budget = budget or TokenBudget()
        self.counter = counter or HeuristicTokenCounter()
        self.summarizer = summarizer
        self.recent_window = recent_window
        #: Number of compactions performed (surfaced as a metric / for assertions).
        self.compactions = 0

    # -- message building ---------------------------------------------------
    def build_messages(self, state: ExecutionState) -> list[Message]:
        """Render the current context as a provider-neutral message list.

        Summarized entries are represented only by ``state.running_summary``. Live tool
        exchanges are emitted as paired assistant(tool_use) + user(tool_result) messages.
        """

        messages: list[Message] = [Message.system(self._system_block(state))]
        messages.append(Message.user(f"TASK: {state.goal}"))

        if state.running_summary:
            messages.append(
                Message.user(f"[SUMMARY OF EARLIER WORK]\n{state.running_summary}")
            )

        for entry in state.tool_history:
            if entry.summarized:
                continue
            call = ToolCall(id=entry.call_id, name=entry.tool, input=entry.input)
            messages.append(Message(role="assistant", tool_calls=[call]))
            messages.append(
                Message(
                    role="user",
                    tool_results=[
                        ToolResultBlock(
                            tool_call_id=entry.call_id,
                            content=entry.render_result(),
                            is_error=not entry.ok,
                        )
                    ],
                )
            )

        return messages

    def _system_block(self, state: ExecutionState) -> str:
        """System prompt + always-verbatim plan + compact artifact references (Tier 0/2)."""

        parts = [
            self.system_prompt,
            "",
            "--- CURRENT PLAN (authoritative; always up to date) ---",
            state.plan.render(),
            f"--- CURRENT STEP: {state.current_step or '(selecting)'} ---",
        ]
        if state.artifacts:
            parts.append("--- ARTIFACTS (fetch full content with tools if needed) ---")
            parts += [
                f"  [{a.kind}] {a.id}"
                + (f" @ {a.path}" if a.path else "")
                + (f" — {a.summary}" if a.summary else "")
                for a in state.artifacts[-20:]
            ]
        return "\n".join(parts)

    # -- budgeting ----------------------------------------------------------
    def estimate_tokens(self, state: ExecutionState) -> int:
        return self.counter.count_messages(self.build_messages(state))

    def over_soft_limit(self, state: ExecutionState) -> bool:
        return self.estimate_tokens(state) > self.budget.soft_limit

    def _live_entries(self, state: ExecutionState) -> list[ToolHistoryEntry]:
        return [e for e in state.tool_history if not e.summarized]

    # -- compaction ---------------------------------------------------------
    async def maybe_compact(self, state: ExecutionState) -> bool:
        """Compact if over the soft limit. Returns whether compaction occurred.

        Strategy: keep the last ``recent_window`` live exchanges verbatim; fold every
        older live exchange into the rolling summary; recompute and, if still over the
        usable budget, shrink the recent window further; if even an empty window cannot
        fit, raise :class:`ContextOverflowError`.
        """

        if not self.over_soft_limit(state):
            return False

        live = self._live_entries(state)
        # Nothing compactible (everything is within the protected recent window): we
        # still try shrinking the window before giving up.
        compactible = live[: max(0, len(live) - self.recent_window)]
        if not compactible:
            return await self._compact_emergency(state)

        await self._fold_into_summary(state, compactible)
        self.compactions += 1
        METRICS.incr("context_compactions")

        # If we are still above the *usable* (hard) ceiling, escalate.
        if self.estimate_tokens(state) > self.budget.usable:
            return await self._compact_emergency(state) or True
        return True

    async def _fold_into_summary(
        self, state: ExecutionState, entries: list[ToolHistoryEntry]
    ) -> None:
        """Summarize ``entries`` (grouped by plan step) into the rolling summary."""

        grouped = self._group_by_step(entries)
        batch_text = self._render_batch(grouped)
        summary = await self._summarize(state.running_summary, batch_text)
        state.running_summary = summary
        for e in entries:
            e.summarized = True

    def _group_by_step(
        self, entries: list[ToolHistoryEntry]
    ) -> OrderedDict[str, list[ToolHistoryEntry]]:
        grouped: OrderedDict[str, list[ToolHistoryEntry]] = OrderedDict()
        for e in entries:
            grouped.setdefault(e.step_id or "(no step)", []).append(e)
        return grouped

    def _render_batch(self, grouped: OrderedDict[str, list[ToolHistoryEntry]]) -> str:
        lines: list[str] = []
        for step_id, items in grouped.items():
            lines.append(f"## {step_id}")
            for e in items:
                status = "ok" if e.ok else "ERROR"
                result = e.render_result()
                if len(result) > 300:
                    result = result[:300] + "…"
                lines.append(f"- {e.render_call()} -> [{status}] {result}")
        return "\n".join(lines)

    async def _summarize(self, prior_summary: str, batch_text: str) -> str:
        """Produce the new monotonic summary from prior + new batch."""

        if self.summarizer is None:
            # Deterministic structural fallback: append the batch verbatim-ish.
            head = f"{prior_summary}\n" if prior_summary else ""
            return f"{head}{batch_text}".strip()

        user = (
            (f"PRIOR SUMMARY:\n{prior_summary}\n\n" if prior_summary else "")
            + f"NEW HISTORY TO FOLD IN:\n{batch_text}"
        )
        resp = await self.summarizer.complete(
            [Message.system(_SUMMARIZER_SYSTEM), Message.user(user)],
            max_tokens=1024,
        )
        new = (resp.text or "").strip()
        if not new:
            # Never lose information silently; fall back to prior + structural batch.
            return (f"{prior_summary}\n{batch_text}").strip()
        return new

    async def _compact_emergency(self, state: ExecutionState) -> bool:
        """Last resort: fold *all* live history, shrinking the protected window to zero.

        Raises :class:`ContextOverflowError` if even a summary-only context with no live
        exchanges exceeds the usable budget (i.e. the plan/summary alone don't fit).
        """

        live = self._live_entries(state)
        if live:
            await self._fold_into_summary(state, live)
            self.compactions += 1

        if self.estimate_tokens(state) > self.budget.usable:
            raise ContextOverflowError(
                "context cannot be compacted within the token budget",
                code="context.overflow",
                context={
                    "tokens": self.estimate_tokens(state),
                    "usable": self.budget.usable,
                    "task_id": state.task_id,
                },
            )
        return bool(live)


__all__ = [
    "ContextManager",
    "HeuristicTokenCounter",
    "LiteLLMTokenCounter",
    "TokenBudget",
    "TokenCounter",
]
