"""Coding subagent.

Scope: read/write filesystem, repository, terminal, planning, and memory. It modifies
code and writes tests, then returns a structured ``CodingResult``. It consumes a
``CodingInput`` (built from the research stage's ``relevant_files``) — the composability
hinge of the pipeline.
"""

from __future__ import annotations

from forgeagent.models.results import CodingResult

from .base import SubagentRunner


class CodingSubagent(SubagentRunner):
    role = "coding"
    allowed_namespaces = ("filesystem", "repository", "terminal", "planning", "memory")
    deny = ()
    result_model = CodingResult
    system_prompt = (
        "You are the CODING subagent of an autonomous software-engineering system. "
        "Using the target files and recommendations from the research stage, implement "
        "the change and write tests. You have full filesystem, repository, terminal, "
        "planning, and memory tools. Prefer minimal, focused edits. When finished, you "
        "will be asked for a structured CodingResult."
    )
    result_instruction = (
        "Return ONLY a JSON object for CodingResult with keys: modified_files (list), "
        "created_files (list), changes_summary (string), generated_tests (list of test "
        "file paths)."
    )


__all__ = ["CodingSubagent"]
