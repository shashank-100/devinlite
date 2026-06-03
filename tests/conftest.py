"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeagent.observability.logging import configure_logging, get_logger
from forgeagent.tools.base import ToolContext
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


@pytest.fixture(scope="session", autouse=True)
def _logging() -> None:
    configure_logging(json_logs=True, level="WARNING")


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path / "ws")


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.discover()
    return reg


@pytest.fixture
def tool_ctx(workspace: Workspace) -> ToolContext:
    return ToolContext(
        task_id="test-task",
        workspace=workspace,
        logger=get_logger("test"),
    )
