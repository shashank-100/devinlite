"""FastAPI application factory.

The app wires startup/shutdown hooks (logging, tracing, tool-registry discovery)
via the lifespan context manager and mounts the API router. ``create_app`` is a
factory so tests can construct isolated instances with overridden settings.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from forgeagent import __version__
from forgeagent.config import Settings, get_settings
from forgeagent.observability.logging import configure_logging, get_logger
from forgeagent.observability.tracing import configure_tracing
from forgeagent.tools.registry import ToolRegistry

from .routes import build_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize cross-cutting services on startup, tear down on shutdown."""

    settings: Settings = app.state.settings
    configure_logging(json_logs=settings.log_json, level=settings.log_level)
    configure_tracing(enabled=settings.otel_enabled, endpoint=settings.otel_endpoint)
    log = get_logger("forgeagent.api")

    registry = ToolRegistry()
    count = registry.discover()
    app.state.registry = registry
    app.state.tasks = {}
    log.info(
        "startup",
        version=__version__,
        llm=settings.llm,
        model=settings.model,
        tools=count,
        namespaces=sorted(registry.namespaces()),
    )

    yield

    log.info("shutdown")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct a configured FastAPI application."""

    settings = settings or get_settings()
    app = FastAPI(
        title="ForgeAgent",
        version=__version__,
        description="Autonomous software-engineering agent.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.include_router(build_router(settings))
    return app


app = create_app()
