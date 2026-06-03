# Context management

This is the deepest part of ForgeAgent and the mechanism behind long-horizon coherence.
It lives in `agent/context.py`.

## The problem

A naïve agent appends every tool call and result to a growing message list. Past ~tens
of calls that list blows the model's context window, and truncating it from the front
destroys plan coherence (the model forgets what it was doing) and can orphan a
`tool_result` block (which makes Anthropic 400).

## The strategy: tiered retention, rebuilt every turn

The `ContextManager` does **not** keep a mutable message list. It rebuilds the context
from the structured `ExecutionState` on every turn (`build_messages`), applying three
tiers:

| Tier | Content | Treatment |
|------|---------|-----------|
| **0** | system prompt, current `Plan` (rendered from structure), current step, artifact refs | **always verbatim**, never summarized |
| **1** | older tool exchanges | folded into a rolling summary when over budget |
| **2** | artifact / observation detail | kept as one-line references; full content fetchable via tools |

Because Tier 0 re-renders the plan from `state.plan` every turn, the model always sees an
**authoritative, current** plan — even after the raw history that produced it has been
compacted away. That is what preserves coherence.

## Compaction (`maybe_compact`)

1. Estimate tokens of the rendered context (injectable `TokenCounter`).
2. If under `soft_limit` (default 70% of usable), do nothing.
3. Otherwise, take every live exchange **older than the recent window** (default 6),
   group them **by the plan step they served**, and fold them into the rolling summary
   via an injectable summarizer LLM. Mark them `summarized` so they drop from rendering.
4. The summary is **monotonic**: the prior summary is fed back in, so history is never
   re-summarized — compaction cost stays bounded.
5. If still over the *usable* (hard) ceiling, shrink the window to zero; if even a
   summary-only context won't fit, raise `ContextOverflowError`.

## Two invariants

- **Pairing**: compaction only ever drops *whole* `tool_use`/`tool_result` exchanges, so
  a result is never orphaned.
- **Coherence**: the plan and current step are structured data, re-rendered each turn —
  never summarized.

## Why it's testable

The token counter and the summarizer are both injected. Tests use a deterministic
char/4 counter and a constant summarizer, so the exact compaction trigger and outcome
reproduce with no model or network (`tests/unit/test_context_manager.py`).

## Measured

`benchmarks/context_compaction_bench.py` simulates an 80-call run:

```
tokens WITHOUT compaction : 16,861
tokens AFTER compaction   :  1,438   (91.5% reduction)
coherence: plan verbatim ✓  all steps ✓  success criteria ✓  pairing ✓
```
