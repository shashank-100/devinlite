"""Extra filesystem-tool coverage: the less-trodden paths."""

from __future__ import annotations

import pytest

from forgeagent.tools.base import ToolContext
from forgeagent.tools.executor import ToolExecutor
from forgeagent.tools.registry import ToolRegistry


@pytest.fixture
def executor(registry: ToolRegistry) -> ToolExecutor:
    return ToolExecutor(registry)


async def test_append_then_read_lines(executor, tool_ctx: ToolContext) -> None:
    await executor.execute("filesystem.write_file", {"path": "f.txt", "content": "l1\nl2\n"}, tool_ctx)
    await executor.execute("filesystem.append_file", {"path": "f.txt", "content": "l3\n"}, tool_ctx)
    r = await executor.execute("filesystem.read_lines", {"path": "f.txt", "start": 2, "end": 3}, tool_ctx)
    assert r.output["content"] == "l2\nl3"


async def test_make_dir_list_dir_move_copy(executor, tool_ctx: ToolContext) -> None:
    await executor.execute("filesystem.make_dir", {"path": "d"}, tool_ctx)
    await executor.execute("filesystem.write_file", {"path": "d/x.txt", "content": "hi"}, tool_ctx)
    ls = await executor.execute("filesystem.list_dir", {"path": "d"}, tool_ctx)
    assert any(e["name"] == "x.txt" for e in ls.output["entries"])
    await executor.execute("filesystem.copy_path", {"src": "d/x.txt", "dst": "d/y.txt"}, tool_ctx)
    await executor.execute("filesystem.move_path", {"src": "d/y.txt", "dst": "d/z.txt"}, tool_ctx)
    st = await executor.execute("filesystem.stat_path", {"path": "d/z.txt"}, tool_ctx)
    assert st.output["is_file"] is True


async def test_delete_file_reports_existence(executor, tool_ctx: ToolContext) -> None:
    r1 = await executor.execute("filesystem.delete_file", {"path": "absent.txt"}, tool_ctx)
    assert r1.output["existed"] is False
    await executor.execute("filesystem.write_file", {"path": "p.txt", "content": "x"}, tool_ctx)
    r2 = await executor.execute("filesystem.delete_file", {"path": "p.txt"}, tool_ctx)
    assert r2.output["existed"] is True


async def test_glob_search_and_patch(executor, tool_ctx: ToolContext) -> None:
    await executor.execute("filesystem.write_file", {"path": "a.py", "content": "foo bar foo"}, tool_ctx)
    g = await executor.execute("filesystem.glob_search", {"pattern": "**/*.py"}, tool_ctx)
    assert "a.py" in g.output["matches"]
    p = await executor.execute(
        "filesystem.patch_file", {"path": "a.py", "find": "foo", "replace": "baz"}, tool_ctx
    )
    assert p.output["replacements"] == 2


async def test_patch_file_missing_substring_errors(executor, tool_ctx: ToolContext) -> None:
    await executor.execute("filesystem.write_file", {"path": "a.py", "content": "abc"}, tool_ctx)
    r = await executor.execute(
        "filesystem.patch_file", {"path": "a.py", "find": "zzz", "replace": "y"}, tool_ctx
    )
    assert not r.ok and r.error["code"] == "fs.patch_not_found"


async def test_read_file_truncation(executor, tool_ctx: ToolContext) -> None:
    await executor.execute("filesystem.write_file", {"path": "big.txt", "content": "x" * 100}, tool_ctx)
    r = await executor.execute("filesystem.read_file", {"path": "big.txt", "max_bytes": 10}, tool_ctx)
    assert r.output["truncated"] is True
    assert len(r.output["content"]) == 10
