"""Context management — the explicit token-budgeted message compiler.

This is the heart of long-horizon coherence. Rather than letting a message list grow
unbounded, the :class:`ContextManager` rebuilds the LLM context from structured
:class:`~forgeagent.agent.state.ExecutionState` on every turn, applying **tiered
retention**:

* **Tier 0 (always verbatim):** the system prompt, the current ``Plan`` (re-rendered
  from structured state), the running summary, and the last ``recent_window`` tool
  exchanges. These are never compacted, which is what preserves plan coherence.
* **Tier 1 (summarizable):** older tool exchanges. When the rendered context exceeds a
  soft fraction of the usable budget, contiguous old exchanges are folded into a
  **monotonic rolling summary** (the prior summary is fed back in so history is never
  re-summarized) and dropped from verbatim rendering.
* **Tier 2 (offloaded):** artifacts and observations are kept as compact references;
  full content remains fetchable via tools (``memory.recall`` / ``read_file``).

The compaction logic itself lands in Phase 3; this Phase-2 version implements the
budget, the token counter abstraction, and verbatim message building with correct
tool_use/tool_result pairing (an orphaned ``tool_result`` makes real providers 400).
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from forgeagent.agent.state import ExecutionState
from forgeagent.llm.base import Message, ToolCall, ToolResultBlock


class TokenCounter(Protocol):
    """Counts tokens for a list of messages. Injectable for deterministic tests."""

    def count_messages(self, messages: list[Message]) -> int: ...

    def count_text(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """A deterministic, model-free counter (~4 chars/token).

    Used in tests and as a safe default so context behavior is reproducible without a
    tokenizer. The real path can swap in a litellm-backed counter.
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


class TokenBudget(BaseModel):
    """The token budget governing compaction decisions."""

    model_limit: int = 200_000
    reserve_output: int = 8_000
    soft_ratio: float = 0.70

    @property
    def usable(self) -> int:
        return max(1, self.model_limit - self.reserve_output)

    @property
    def soft_limit(self) -> int:
        return int(self.usable * self.soft_ratio)


class ContextManager:
    """Compiles ``ExecutionState`` into a bounded message list each turn."""

    def __init__(
        self,
        *,
        system_prompt: str,
        budget: TokenBudget | None = None,
        counter: TokenCounter | None = None,
        recent_window: int = 6,
    ) -> None:
        self.system_prompt = system_prompt
        self.budget = budget or TokenBudget()
        self.counter = counter or HeuristicTokenCounter()
        self.recent_window = recent_window
        #: Number of compactions performed (surfaced as a metric / for assertions).
        self.compactions = 0

    # -- message building ---------------------------------------------------
    def build_messages(self, state: ExecutionState) -> list[Message]:
        """Render the current context as a provider-neutral message list.

        Only non-summarized tool history is rendered verbatim; summarized entries are
        represented by ``state.running_summary``. Tool exchanges are emitted as paired
        assistant(tool_use) + user(tool_result) messages so the pairing invariant holds.
        """

        messages: list[Message] = [Message.system(self._system_block(state))]

        if state.running_summary:
            messages.append(
                Message.user(f"[CONTEXT SUMMARY OF EARLIER WORK]\n{state.running_summary}")
            )

        # The initial task framing.
        messages.append(Message.user(f"TASK: {state.goal}"))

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
        """System prompt + the always-verbatim plan (Tier 0)."""

        return (
            f"{self.system_prompt}\n\n"
            f"--- CURRENT PLAN (authoritative; always up to date) ---\n"
            f"{state.plan.render()}\n"
            f"--- CURRENT STEP: {state.current_step or '(selecting)'} ---"
        )

    # -- budgeting ----------------------------------------------------------
    def estimate_tokens(self, state: ExecutionState) -> int:
        return self.counter.count_messages(self.build_messages(state))

    def over_soft_limit(self, state: ExecutionState) -> bool:
        return self.estimate_tokens(state) > self.budget.soft_limit

    def maybe_compact(self, state: ExecutionState) -> bool:
        """Phase-2 placeholder. Real compaction is implemented in Phase 3."""

        return False


__all__ = [
    "ContextManager",
    "HeuristicTokenCounter",
    "TokenBudget",
    "TokenCounter",
]
