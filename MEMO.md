# MEMO — ForgeAgent

## What I built

A production-shaped autonomous software-engineering agent ("Devin lite"). Given a goal
and a repository, an **orchestrator** plans, then delegates to three **isolated
subagents** — Research → Coding → QA — each running the same loop with its own scoped
tool set, and assembles a structured `ExecutionReport`. The five required properties:

1. **56 tools across 7 namespaces** (`filesystem`, `repository`, `terminal`, `research`,
   `planning`, `memory`, `orchestration`). The model selects tools via native tool-use;
   the loop has **no per-tool dispatch**. Coherence at scale comes from auto-discovery +
   registration-time validation + a CI self-test, not a 56-way `if/elif`.
2. **Real subagent orchestration**. `orchestration.spawn_*` tools spawn children built by
   `SubagentRunner` with a *fresh* `ExecutionState`, an independent `ContextManager`, a
   `ScopedRegistry` view, a private `MemoryStore`, and **no spawn capability**. Only typed
   models cross the boundary in and out. Isolation is enforced by construction and tested
   by mutating child state and asserting the parent is untouched.
3. **Long-horizon execution**. The demo run spans **24 real tool calls** in one session.
   The context-management strategy is explicit in `agent/context.py`: tiered retention
   (plan always verbatim; old tool exchanges folded into a monotonic, step-anchored
   rolling summary when over a token budget) with the tool_use/tool_result pairing
   invariant preserved. Benchmarked at **91.5% token reduction** with the plan, steps,
   criteria, and pairing intact.
4. **Production scaffolding**. structlog (JSON, contextvar-correlated), OpenTelemetry
   spans, a metrics store, Tenacity retries (retryable-only, exp backoff + jitter),
   aiolimiter rate limiting per dependency class, a typed error hierarchy, an evaluation
   harness, and **101 tests at 88% coverage** (unit + integration), all offline.
5. **Composable tools**. `ResearchResult.relevant_files` → `CodingInput.target_files` →
   `CodingResult` → `QAInput` → `QAResult` → `ExecutionReport`. Every hop is a validated
   Pydantic model; nothing chains via free text.

The whole agent loop is driven by an `LLMClient` protocol with two interchangeable
implementations: `LiteLLMClient` (real, native tool-use) and `ScriptedLLMClient`
(deterministic replay). The loop can't tell them apart, so the full pipeline runs live
*or* fully offline in CI.

## What I cut

- **Live web search/fetch.** `research.web_search`/`web_fetch` are present, rate-limited,
  and offline-safe (they degrade to a structured "unavailable" rather than a real
  backend). Wiring a real search API was out of scope for a deterministic build.
- **Docker-per-task isolation.** Tasks run in a per-task *workspace directory* jail, not
  a fresh container. Docker ships for the service, not per-task. The jail prevents path
  traversal; it does not contain a malicious `run_command`.
- **Plan-repair/replan loop in the orchestrator.** `Planner.repair` exists and is unit
  covered, but the orchestrator doesn't yet auto-invoke it on a failed step.
- **A richer eval suite.** One canonical scenario (rate-limit middleware) is implemented
  end-to-end; the harness is built to take many.

## What more time would address

- **More scenarios + a true success oracle.** Right now success = QA's self-reported
  pass; I'd add scenarios whose criteria are checked by *running real assertions* against
  the mutated workspace, and a small benchmark matrix (add endpoint / fix bug / refactor).
- **Resume-from-state.** `RunStore` already persists structured `ExecutionState`; I'd add
  an endpoint to resume a crashed run from its last persisted step.
- **Container-per-task sandbox** for untrusted `run_command`, behind the same `Workspace`
  interface so nothing else changes.
- **Live end-to-end hardening** against a real model (the scripted path proves the
  architecture; a real run would surface tool-schema edge cases the CI self-test can't).

## One design decision I'd defend

**Context is rebuilt from structured `ExecutionState` every turn, not maintained as a
growing message list.** A reasonable engineer would keep an append-only message list and
truncate from the front when it gets long — it's simpler and it's what most tutorials do.

I rejected that because it fails the exact thing this brief grades: long-horizon
coherence. Front-truncation (a) loses the plan as soon as it scrolls off, so the model
forgets its own intentions, and (b) can orphan a `tool_result` whose `tool_use` was
truncated, which makes Anthropic 400 mid-run. Rebuilding from structure each turn lets me
keep the plan as **Tier-0, always-verbatim** data (re-rendered from `state.plan`, so it's
authoritative even after the history that produced it is gone), fold only *whole* old
tool exchanges into a step-anchored rolling summary, and guarantee pairing by
construction. The cost is that `build_messages` runs every turn and compaction calls a
cheap summarizer — both cheap, both bounded (the summary is monotonic, so history is
never re-summarized). The benchmark (91.5% reduction with coherence intact) is the
payoff, and the injectable counter/summarizer make the whole thing deterministically
testable, which the append-and-truncate approach never is.
