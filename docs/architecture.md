# Architecture

ForgeAgent is a hand-written orchestration layer over an LLM that selects tools. No
agent framework (CrewAI/AutoGen/LangChain) is used; the loop, context management, and
subagent isolation are all explicit in the codebase.

## Components

```
                         ┌──────────────────────────────────────────┐
   POST /tasks  ───────▶ │              Orchestrator                 │
                         │  plan → loop (planning/memory/spawn) →    │
                         │  compose ExecutionReport                  │
                         └───────┬───────────┬──────────────┬────────┘
                          spawn  │           │              │
                                 ▼           ▼              ▼
                          ┌──────────┐ ┌──────────┐  ┌──────────┐
                          │ Research │ │  Coding  │  │    QA    │   ← isolated subagents
                          │ (ro fs,  │ │ (fs rw,  │  │ (ro fs,  │
                          │  repo,   │ │  repo,   │  │  repo,   │
                          │ research)│ │ terminal)│  │ terminal)│
                          └────┬─────┘ └────┬─────┘  └────┬─────┘
                  ResearchResult     CodingResult      QAResult
```

Each box runs the **same** `AgentLoop`. They differ only in their *scoped tool
registry*, their *system prompt*, and their *result model*.

## The loop (`agent/loop.py`)

Per iteration: `ContextManager.build_messages(state)` → `LLMClient.complete(messages,
tools=registry.specs())` → for each returned tool call, `ToolExecutor.execute(...)` and
append a structured `ToolHistoryEntry` → persist → `ContextManager.maybe_compact(state)`.
Terminates on a terminal model turn, plan completion, or the iteration budget.

There is **no per-tool dispatch** in the loop. It forwards the model's chosen tool name
to the executor, which looks it up in the registry. Tool *selection* is the model's job;
the loop only enforces the contract. This is what keeps the system coherent at 56 tools.

## Tool framework (`tools/`)

- `Tool` declares typed Pydantic `Input`/`Output`; `schema.py` derives an
  Anthropic-compatible JSON schema (inlines `$defs`, strips titles, forces
  `additionalProperties:false`).
- `ToolRegistry` auto-discovers tools by walking the package and validates each at
  registration time; `ScopedRegistry` is an immutable namespace-filtered view.
- `ToolExecutor` validates I/O, applies retries + rate limiting, opens an OTel span, and
  returns a structured `ToolResult` — never a raw string, never a bare exception.
- `Workspace` jails every path and subprocess to `workspaces/<task_id>/`.

## Subagent isolation (`agent/subagents/`)

`SubagentRunner` builds a child with a fresh `ExecutionState`, its own `ContextManager`
(cloned budget), a `ScopedRegistry` view, its own `MemoryStore`, and **no spawn
capability**. Only the typed `inputs` model crosses in and the validated result model
crosses out. See `docs/tools.md` for the per-role scope table.

## State & persistence

`ExecutionState` is the explicit, serializable record of a run (plan, tool history,
observations, artifacts, running summary). The loop persists it after every step via the
`on_persist` hook; `RunStore` writes `plan.json` / `state.json` / `report.json` under
`runs/<task_id>/`.

## Observability & resilience

structlog (JSON, contextvar-correlated), OpenTelemetry spans per tool/agent, a metrics
counter store, Tenacity retries (retryable errors only; exponential backoff + jitter),
and aiolimiter rate limiters per external-dependency class (web/terminal/llm).
