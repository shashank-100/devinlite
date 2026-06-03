"""HTTP routes.

``/health`` and ``/version`` are metadata endpoints. ``POST /tasks`` launches an
orchestrated run as a background asyncio task (copying the target repo into a jailed
workspace first) and returns a task id; ``GET /tasks/{id}`` reports status and, when
finished, the structured execution report. Run state is tracked in an in-process
registry on ``app.state`` and persisted to disk by the orchestrator's persist hook.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request

from forgeagent import __version__
from forgeagent.agent.service import (
    build_orchestrator,
    build_real_llm,
    build_run_store,
    prepare_workspace,
)
from forgeagent.agent.state import ExecutionState
from forgeagent.config import Settings, get_settings
from forgeagent.observability.logging import get_logger

from .schemas import (
    CreateTaskRequest,
    CreateTaskResponse,
    HealthResponse,
    TaskStatusResponse,
    VersionResponse,
)


def build_router(settings: Settings | None = None) -> APIRouter:
    settings = settings or get_settings()
    router = APIRouter()
    log = get_logger("forgeagent.api")

    @router.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @router.get("/version", response_model=VersionResponse, tags=["meta"])
    async def version() -> VersionResponse:
        return VersionResponse(version=__version__, model=settings.model, llm=settings.llm)

    @router.post("/tasks", response_model=CreateTaskResponse, tags=["tasks"])
    async def create_task(req: CreateTaskRequest, request: Request) -> CreateTaskResponse:
        if settings.llm != "litellm":
            # The HTTP path runs a live model; scripted runs go through the eval harness.
            raise HTTPException(
                status_code=409,
                detail="POST /tasks requires FORGE_LLM=litellm; use the eval harness for "
                "deterministic scripted runs.",
            )
        task_id = f"task-{uuid4().hex[:8]}"
        registry = request.app.state.registry
        tasks: dict = request.app.state.tasks

        workspace = prepare_workspace(settings, task_id, req.repo_path)
        store = build_run_store(settings, task_id)
        llm = build_real_llm(settings)
        orch = build_orchestrator(
            settings=settings,
            registry=registry,
            workspace=workspace,
            llm=llm,
            summarizer=llm,
            on_persist=store.save_state,
        )
        tasks[task_id] = {"status": "running", "goal": req.goal, "report": None}

        async def _run() -> None:
            try:
                report = await orch.run(task_id=task_id, goal=req.goal)
                store.save_report(report)
                tasks[task_id] = {
                    "status": "done" if report.success else "failed",
                    "goal": req.goal,
                    "report": report.model_dump(mode="json"),
                }
            except Exception as exc:  # noqa: BLE001 - record failure for status endpoint
                log.error("task.failed", task_id=task_id, error=str(exc))
                tasks[task_id] = {"status": "failed", "goal": req.goal, "report": None}

        asyncio.create_task(_run())
        return CreateTaskResponse(task_id=task_id, status="running")

    @router.get("/tasks/{task_id}", response_model=TaskStatusResponse, tags=["tasks"])
    async def get_task(task_id: str, request: Request) -> TaskStatusResponse:
        tasks: dict = request.app.state.tasks
        info = tasks.get(task_id)
        if info is None:
            raise HTTPException(status_code=404, detail="unknown task")
        report = info.get("report")
        return TaskStatusResponse(
            task_id=task_id,
            status=info["status"],
            goal=info["goal"],
            tool_call_count=(report or {}).get("tool_call_count", 0),
            report=report,
        )

    return router


# Re-exported for type completeness; used by some tests.
__all__ = ["ExecutionState", "build_router"]
