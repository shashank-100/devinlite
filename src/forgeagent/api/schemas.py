"""Request/response DTOs for the HTTP API.

These are deliberately separate from the internal domain models (``models/``) so the
wire contract can evolve independently of the execution-state representation.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class VersionResponse(BaseModel):
    version: str
    model: str
    llm: str


class CreateTaskRequest(BaseModel):
    goal: str = Field(..., description="The software-engineering objective to accomplish.")
    repo_path: str | None = Field(
        default=None,
        description="Path to a repository to copy into the task workspace. If omitted, an "
        "empty workspace is created.",
    )


class CreateTaskResponse(BaseModel):
    task_id: str
    status: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    goal: str
    current_step: str | None = None
    completed_steps: list[str] = Field(default_factory=list)
    tool_call_count: int = 0
    report: dict[str, Any] | None = None
