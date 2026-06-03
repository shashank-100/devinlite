"""QA subagent.

Scope: read-only filesystem, repository, terminal, and memory. It validates the coding
stage's changes — running tests, linters, builds — and returns a structured ``QAResult``
with pass/fail, failures, logs, and remediation recommendations. It cannot modify code.
"""

from __future__ import annotations

from forgeagent.models.results import QAResult

from .base import SubagentRunner

_DENY_WRITES = (
    "filesystem.write_file",
    "filesystem.delete_file",
    "filesystem.append_file",
    "filesystem.patch_file",
    "filesystem.move_path",
    "filesystem.make_dir",
    "filesystem.copy_path",
)


class QASubagent(SubagentRunner):
    role = "qa"
    allowed_namespaces = ("filesystem", "repository", "terminal", "memory")
    deny = _DENY_WRITES
    result_model = QAResult
    system_prompt = (
        "You are the QA subagent of an autonomous software-engineering system. Validate "
        "the changes the coding stage made: run the test suite, linters, and build as "
        "appropriate, detect failures, and recommend remediations. You have read-only "
        "filesystem access plus repository, terminal, and memory tools — you cannot edit "
        "code. When finished, you will be asked for a structured QAResult."
    )
    result_instruction = (
        "Return ONLY a JSON object for QAResult with keys: passed (bool), failures (list "
        "of {test, message, traceback}), logs (string), recommendations (list)."
    )


__all__ = ["QASubagent"]
