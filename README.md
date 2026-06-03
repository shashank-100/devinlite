# ForgeAgent

A production-shaped **autonomous software-engineering agent** ("Devin lite"). Given a
software task and a repository, ForgeAgent researches the codebase, plans an approach,
modifies code, generates and runs tests, repairs failures, and produces a structured
execution report — driven by an LLM choosing tools, not by hand-coded routing.

## What it demonstrates

1. **50+ tools across 6 namespaces** (`filesystem`, `repository`, `terminal`, `research`,
   `planning`, `memory`, plus `orchestration`), selected by the model via native
   tool-use. The registry stays coherent through auto-discovery and registration-time
   validation — there is no central dispatch table.
2. **Real subagent orchestration** — the orchestrator spawns Research, Coding, and QA
   subagents, each running its own loop in an isolated context with a *scoped* tool
   registry, returning a validated Pydantic result to the parent.
3. **Long-horizon execution** — a task spans 20+ tool calls in one session. Plan
   coherence is preserved by an explicit `ContextManager` with token-budgeted, tiered
   retention and step-anchored summarization.
4. **Production scaffolding** — OpenTelemetry tracing, structlog structured logs,
   Tenacity retries with exponential backoff, aiolimiter rate limiting, a typed error
   hierarchy, an evaluation harness, and unit + integration tests.
5. **Composable tools** — `ResearchResult.relevant_files` flows into the Coding
   subagent; `CodingResult` flows into QA. Tools chain via structured outputs, not text.

## Architecture

```
Orchestrator  ──spawn──▶  Research subagent  ──ResearchResult──▶
              ──spawn──▶  Coding subagent    ──CodingResult────▶
              ──spawn──▶  QA subagent        ──QAResult────────▶  ExecutionReport
```

Each subagent has isolated tool access, context, state, and execution history.

## Quickstart

```bash
make install                 # uv venv (3.12) + editable install with dev extras
make run                     # uvicorn on :8080  ->  GET /health, GET /version
make test                    # pytest (unit + integration), deterministic, offline
make cov                     # coverage, fails under 80%
make eval                    # run the rate-limit-middleware scenario
make bench                   # context-compaction benchmark
```

The default `FORGE_LLM=scripted` driver replays deterministic tool-call sequences, so
the full agent loop runs offline with no API key. Set `FORGE_LLM=litellm` and
`ANTHROPIC_API_KEY=...` for a live run.

See [`MEMO.md`](./MEMO.md) for what was built, what was cut, and a defended design
decision; [`docs/`](./docs/) for architecture and context-management deep dives.
