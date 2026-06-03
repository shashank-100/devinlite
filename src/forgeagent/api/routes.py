"""HTTP routes.

Phase 0 ships ``/health`` and ``/version``. The task-execution routes
(``POST /tasks``, ``GET /tasks/{id}``) are added once the orchestrator exists; they
are registered here from :func:`build_router` so the wiring stays in one place.
"""

from __future__ import annotations

from fastapi import APIRouter

from forgeagent import __version__
from forgeagent.config import Settings, get_settings

from .schemas import HealthResponse, VersionResponse


def build_router(settings: Settings | None = None) -> APIRouter:
    """Build the API router. ``settings`` is injected for testability."""

    settings = settings or get_settings()
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @router.get("/version", response_model=VersionResponse, tags=["meta"])
    async def version() -> VersionResponse:
        return VersionResponse(version=__version__, model=settings.model, llm=settings.llm)

    return router
