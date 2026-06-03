"""Executor + sandbox-jailing tests.

These are security-critical: a path-traversal escape must always raise
SandboxViolationError and surface as a typed, non-retryable tool failure.
"""

from __future__ import annotations

import pytest

from forgeagent.errors import SandboxViolationError
from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


@pytest.mark.parametrize(
    "bad_path",
    ["../escape.txt", "../../etc/passwd", "/etc/passwd", "a/../../b/escape.txt"],
)
def test_resolve_blocks_traversal(workspace: Workspace, bad_path: str) -> None:
    with pytest.raises(SandboxViolationError):
        workspace.resolve(bad_path)


def test_resolve_blocks_symlink_escape(workspace: Workspace, tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    link = workspace.root / "link"
    link.symlink_to(outside)
    with pytest.raises(SandboxViolationError):
        workspace.resolve("link/secret.txt")


def test_resolve_allows_in_jail(workspace: Workspace) -> None:
    p = workspace.resolve("sub/dir/file.txt")
    assert str(p).startswith(str(workspace.root))


async def test_executor_returns_typed_error_on_escape(
    registry: ToolRegistry, tool_ctx: ToolContext
) -> None:
    executor = ToolExecutor(registry)
    result = await executor.execute(
        "filesystem.read_file", {"path": "../../etc/passwd"}, tool_ctx
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error["code"].startswith("sandbox")
    assert result.error["retryable"] is False


async def test_executor_validates_input(registry: ToolRegistry, tool_ctx: ToolContext) -> None:
    executor = ToolExecutor(registry)
    # missing required 'path'
    result = await executor.execute("filesystem.read_file", {}, tool_ctx)
    assert result.ok is False
    assert result.error["code"] == "tool.bad_input"


async def test_executor_unknown_tool(registry: ToolRegistry, tool_ctx: ToolContext) -> None:
    executor = ToolExecutor(registry)
    result = await executor.execute("filesystem.does_not_exist", {}, tool_ctx)
    assert result.ok is False
    assert result.error["code"] == "registry.unknown_tool"


async def test_executor_happy_path_read_write(
    registry: ToolRegistry, tool_ctx: ToolContext
) -> None:
    executor = ToolExecutor(registry)
    w = await executor.execute(
        "filesystem.write_file", {"path": "hello.txt", "content": "hi"}, tool_ctx
    )
    assert w.ok is True
    assert w.output["bytes_written"] == 2
    r = await executor.execute("filesystem.read_file", {"path": "hello.txt"}, tool_ctx)
    assert r.ok is True
    assert r.output["content"] == "hi"
