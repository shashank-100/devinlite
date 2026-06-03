# Tool catalog

56 tools across 7 namespaces. The model selects tools via native tool-use; there is no
hand-coded routing. Adding a tool is one file — the registry auto-discovers it and
validates it at startup.

## Counts

| Namespace | Count | Examples |
|-----------|-------|----------|
| `filesystem` | 12 | read_file, write_file, append_file, delete_file, list_dir, make_dir, move_path, copy_path, stat_path, glob_search, read_lines, patch_file |
| `repository` | 10 | git_status, git_diff, git_log, git_add, git_commit, git_branch, git_checkout, list_tracked_files, list_changed_files, find_symbol |
| `terminal` | 6 | run_command, run_tests, run_linter, run_build, install_deps, run_python |
| `research` | 8 | grep_codebase, find_references, summarize_file, locate_entrypoints, build_dependency_graph, read_docs, web_search, web_fetch |
| `planning` | 8 | get_plan, create_plan, add_step, update_plan, mark_step_complete, prioritize_steps, estimate_complexity, record_decision |
| `memory` | 9 | remember, recall, search_memory, forget, list_memories, write_scratchpad, read_scratchpad, save_artifact, list_artifacts |
| `orchestration` | 3 | spawn_research, spawn_coding, spawn_qa |

## Subagent scope table

Each subagent sees only a `ScopedRegistry` view of these namespaces, minus a deny-set.

| Role | Namespaces | Notably denied |
|------|-----------|----------------|
| **Research** | filesystem (read-only), repository, research, memory | filesystem writes, terminal, orchestration |
| **Coding** | filesystem (read+write), repository, terminal, planning, memory | orchestration |
| **QA** | filesystem (read-only), repository, terminal, memory | filesystem writes, orchestration |
| **Orchestrator** | orchestration, planning, memory | direct file edits (it delegates) |

Read-only is enforced with a deny-set (`filesystem.write_file`, `delete_file`, etc.) on
the scoped registry — a denied tool is *absent* from the subagent's tool list, not merely
discouraged.

## Dependency classes & rate limiting

Tools declare a `dependency_class`. The executor selects an aiolimiter by class:

- `web` — `research.web_search` / `web_fetch`
- `terminal` — all `terminal.*`
- `llm` — used by the LLM client
- (none) — pure in-process tools (filesystem, planning, memory) pass through unthrottled

## Composability

`ResearchResult.relevant_files` → `CodingInput.target_files` → coding acts on those files
→ `CodingResult` → `QAInput` → `QAResult` → `ExecutionReport`. All transitions are typed
Pydantic models; nothing chains via free text.
