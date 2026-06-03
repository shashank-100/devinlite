"""Research subagent.

Scope: read-only filesystem, repository, research, and memory. It explicitly *cannot*
write files, run terminal commands, or spawn — its job is to understand the codebase and
return a structured ``ResearchResult``.
"""

from __future__ import annotations

from forgeagent.models.results import ResearchResult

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


class ResearchSubagent(SubagentRunner):
    role = "research"
    allowed_namespaces = ("filesystem", "repository", "research", "memory")
    deny = _DENY_WRITES
    result_model = ResearchResult
    system_prompt = (
        "You are the RESEARCH subagent of an autonomous software-engineering system. "
        "Explore the repository to understand its structure, identify the files relevant "
        "to the goal, surface implementation strategies and risks, and gather supporting "
        "evidence. You have read-only filesystem access plus repository, research, and "
        "memory tools. When finished, you will be asked for a structured ResearchResult."
    )
    result_instruction = (
        "Return ONLY a JSON object for ResearchResult with keys: relevant_files (list of "
        "paths you identified), recommendations (list), risks (list), supporting_evidence "
        "(list of {file, snippet, reason})."
    )


__all__ = ["ResearchSubagent"]
