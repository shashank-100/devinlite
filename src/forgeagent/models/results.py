"""Structured results that flow between agents.

These models are the *composability contract*: a subagent's output is a validated
Pydantic object, and the next subagent consumes specific fields of it as typed input —
never free text. ``ResearchResult.relevant_files`` becomes ``CodingInput.target_files``;
``CodingResult`` becomes ``QAInput``. The orchestrator assembles the final
``ExecutionReport`` from all three.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from forgeagent.models.plan import Plan

# --------------------------------------------------------------------------- research


class Evidence(BaseModel):
    file: str
    snippet: str = ""
    reason: str = ""


class ResearchInput(BaseModel):
    goal: str


class ResearchResult(BaseModel):
    relevant_files: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    supporting_evidence: list[Evidence] = Field(default_factory=list)


# --------------------------------------------------------------------------- coding


class CodingInput(BaseModel):
    goal: str
    target_files: list[str] = Field(
        default_factory=list, description="Files the research stage flagged as relevant."
    )
    recommendations: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)

    @classmethod
    def from_research(cls, goal: str, research: ResearchResult) -> CodingInput:
        """Construct coding input by consuming a ResearchResult (composability)."""

        return cls(
            goal=goal,
            target_files=list(research.relevant_files),
            recommendations=list(research.recommendations),
            risks=list(research.risks),
        )


class CodingResult(BaseModel):
    modified_files: list[str] = Field(default_factory=list)
    created_files: list[str] = Field(default_factory=list)
    changes_summary: str = ""
    generated_tests: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- qa


class QAInput(BaseModel):
    goal: str
    modified_files: list[str] = Field(default_factory=list)
    created_files: list[str] = Field(default_factory=list)
    generated_tests: list[str] = Field(default_factory=list)

    @classmethod
    def from_coding(cls, goal: str, coding: CodingResult) -> QAInput:
        """Construct QA input by consuming a CodingResult (composability)."""

        return cls(
            goal=goal,
            modified_files=list(coding.modified_files),
            created_files=list(coding.created_files),
            generated_tests=list(coding.generated_tests),
        )


class Failure(BaseModel):
    test: str = ""
    message: str = ""
    traceback: str = ""


class QAResult(BaseModel):
    passed: bool = False
    failures: list[Failure] = Field(default_factory=list)
    logs: str = ""
    recommendations: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- report


class ExecutionReport(BaseModel):
    """The final structured output of an orchestrated run."""

    task_id: str
    goal: str
    success: bool
    plan: Plan
    research: ResearchResult | None = None
    coding: CodingResult | None = None
    qa: QAResult | None = None
    tool_call_count: int = 0
    duration_s: float = 0.0
    notes: list[str] = Field(default_factory=list)


__all__ = [
    "CodingInput",
    "CodingResult",
    "Evidence",
    "ExecutionReport",
    "Failure",
    "QAInput",
    "QAResult",
    "ResearchInput",
    "ResearchResult",
]
