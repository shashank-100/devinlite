"""Subagents: isolated child agents with scoped tools and structured results."""

from .base import SharedServices, SubagentResult, SubagentRunner
from .coding import CodingSubagent
from .qa import QASubagent
from .research import ResearchSubagent

__all__ = [
    "CodingSubagent",
    "QASubagent",
    "ResearchSubagent",
    "SharedServices",
    "SubagentResult",
    "SubagentRunner",
]
