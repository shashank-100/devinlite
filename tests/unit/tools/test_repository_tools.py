"""Repository (git) tool tests against a real git repo in the jailed workspace."""

from __future__ import annotations

import pytest

from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


@pytest.fixture
def git_ctx(workspace: Workspace) -> ToolContext:
    from forgeagent.observability.logging import get_logger

    # Initialize a real git repo inside the jail with one commit.
    workspace.run(["git", "init", "-q"])
    workspace.run(["git", "config", "user.email", "t@t"])
    workspace.run(["git", "config", "user.name", "t"])
    (workspace.root / "a.py").write_text("x = 1\n")
    workspace.run(["git", "add", "."])
    workspace.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init"])
    return ToolContext(task_id="g", workspace=workspace, logger=get_logger("t"))


@pytest.fixture
def executor(registry: ToolRegistry) -> ToolExecutor:
    return ToolExecutor(registry)


async def test_git_status_clean(executor, git_ctx) -> None:
    r = await executor.execute("repository.git_status", {}, git_ctx)
    assert r.ok and r.output["clean"] is True


async def test_git_status_dirty_then_diff(executor, git_ctx) -> None:
    (git_ctx.workspace.root / "a.py").write_text("x = 2\n")
    r = await executor.execute("repository.git_status", {}, git_ctx)
    assert r.output["clean"] is False
    d = await executor.execute("repository.git_diff", {}, git_ctx)
    assert "x = 2" in d.output["diff"]


async def test_git_log(executor, git_ctx) -> None:
    r = await executor.execute("repository.git_log", {"limit": 5}, git_ctx)
    assert r.ok and any("init" in e for e in r.output["entries"])


async def test_git_add_and_commit(executor, git_ctx) -> None:
    (git_ctx.workspace.root / "b.py").write_text("y = 1\n")
    await executor.execute("repository.git_add", {"paths": ["."]}, git_ctx)
    c = await executor.execute("repository.git_commit", {"message": "add b"}, git_ctx)
    assert c.ok and c.output["committed"] is True


async def test_git_branch_create_and_list(executor, git_ctx) -> None:
    r = await executor.execute("repository.git_branch", {"name": "feature"}, git_ctx)
    assert r.ok and "feature" in r.output["branches"]


async def test_git_checkout_new_branch(executor, git_ctx) -> None:
    r = await executor.execute(
        "repository.git_checkout", {"ref": "wip", "create": True}, git_ctx
    )
    assert r.ok


async def test_list_tracked_and_changed(executor, git_ctx) -> None:
    t = await executor.execute("repository.list_tracked_files", {}, git_ctx)
    assert "a.py" in t.output["files"]
    (git_ctx.workspace.root / "a.py").write_text("x = 9\n")
    ch = await executor.execute("repository.list_changed_files", {}, git_ctx)
    assert "a.py" in ch.output["files"]


async def test_find_symbol(executor, git_ctx) -> None:
    r = await executor.execute("repository.find_symbol", {"symbol": "x"}, git_ctx)
    assert r.ok
    assert any(h["file"] == "a.py" for h in r.output["hits"])
