"""Filesystem tool catalog.

Twelve tools covering reads, writes, structure, search, and patching. Every path is
resolved through ``ctx.workspace.resolve`` so a tool cannot touch anything outside the
per-task jail. Tools are function-based via the ``@tool`` decorator since they are thin.
"""

from __future__ import annotations

import fnmatch
import shutil

from pydantic import Field

from forgeagent.errors import ExecutionError
from forgeagent.tools.base import ToolContext, ToolInput, ToolOutput, tool

# --------------------------------------------------------------------------- read_file


class ReadFileIn(ToolInput):
    path: str = Field(..., description="Workspace-relative path to read.")
    max_bytes: int = Field(200_000, description="Maximum number of bytes to return.")


class ReadFileOut(ToolOutput):
    path: str
    content: str
    truncated: bool


@tool(
    namespace="filesystem",
    name="read_file",
    description="Read the UTF-8 text contents of a file in the workspace.",
    Input=ReadFileIn,
    Output=ReadFileOut,
    side_effecting=False,
)
async def read_file(inp: ReadFileIn, ctx: ToolContext) -> ReadFileOut:
    path = ctx.workspace.resolve(inp.path)
    if not path.is_file():
        raise ExecutionError(
            f"not a file: {inp.path}", code="fs.not_a_file", context={"path": inp.path}
        )
    data = path.read_bytes()
    truncated = len(data) > inp.max_bytes
    text = data[: inp.max_bytes].decode("utf-8", errors="replace")
    return ReadFileOut(path=inp.path, content=text, truncated=truncated)


# --------------------------------------------------------------------------- read_lines


class ReadLinesIn(ToolInput):
    path: str
    start: int = Field(1, ge=1, description="1-based first line (inclusive).")
    end: int = Field(200, ge=1, description="1-based last line (inclusive).")


class ReadLinesOut(ToolOutput):
    path: str
    start: int
    end: int
    content: str


@tool(
    namespace="filesystem",
    name="read_lines",
    description="Read a 1-based inclusive line range from a file.",
    Input=ReadLinesIn,
    Output=ReadLinesOut,
    side_effecting=False,
)
async def read_lines(inp: ReadLinesIn, ctx: ToolContext) -> ReadLinesOut:
    path = ctx.workspace.resolve(inp.path)
    if not path.is_file():
        raise ExecutionError(
            f"not a file: {inp.path}", code="fs.not_a_file", context={"path": inp.path}
        )
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    chunk = lines[inp.start - 1 : inp.end]
    return ReadLinesOut(
        path=inp.path, start=inp.start, end=inp.end, content="\n".join(chunk)
    )


# --------------------------------------------------------------------------- write_file


class WriteFileIn(ToolInput):
    path: str
    content: str
    create_parents: bool = Field(True, description="Create parent directories if missing.")


class WriteFileOut(ToolOutput):
    path: str
    bytes_written: int


@tool(
    namespace="filesystem",
    name="write_file",
    description="Write (overwrite) UTF-8 text to a file, creating parents if needed.",
    Input=WriteFileIn,
    Output=WriteFileOut,
)
async def write_file(inp: WriteFileIn, ctx: ToolContext) -> WriteFileOut:
    path = ctx.workspace.resolve(inp.path)
    if inp.create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    data = inp.content.encode("utf-8")
    path.write_bytes(data)
    return WriteFileOut(path=inp.path, bytes_written=len(data))


# --------------------------------------------------------------------------- append_file


class AppendFileIn(ToolInput):
    path: str
    content: str


class AppendFileOut(ToolOutput):
    path: str
    bytes_appended: int


@tool(
    namespace="filesystem",
    name="append_file",
    description="Append UTF-8 text to a file, creating it if absent.",
    Input=AppendFileIn,
    Output=AppendFileOut,
)
async def append_file(inp: AppendFileIn, ctx: ToolContext) -> AppendFileOut:
    path = ctx.workspace.resolve(inp.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = inp.content.encode("utf-8")
    with path.open("ab") as fh:
        fh.write(data)
    return AppendFileOut(path=inp.path, bytes_appended=len(data))


# --------------------------------------------------------------------------- delete_file


class DeleteFileIn(ToolInput):
    path: str


class DeleteFileOut(ToolOutput):
    path: str
    existed: bool


@tool(
    namespace="filesystem",
    name="delete_file",
    description="Delete a file. Reports whether it existed.",
    Input=DeleteFileIn,
    Output=DeleteFileOut,
)
async def delete_file(inp: DeleteFileIn, ctx: ToolContext) -> DeleteFileOut:
    path = ctx.workspace.resolve(inp.path)
    existed = path.is_file()
    if existed:
        path.unlink()
    return DeleteFileOut(path=inp.path, existed=existed)


# --------------------------------------------------------------------------- list_dir


class ListDirIn(ToolInput):
    path: str = Field(".", description="Workspace-relative directory.")


class DirEntry(ToolOutput):
    name: str
    is_dir: bool
    size: int


class ListDirOut(ToolOutput):
    path: str
    entries: list[DirEntry]


@tool(
    namespace="filesystem",
    name="list_dir",
    description="List the immediate entries of a directory.",
    Input=ListDirIn,
    Output=ListDirOut,
    side_effecting=False,
)
async def list_dir(inp: ListDirIn, ctx: ToolContext) -> ListDirOut:
    path = ctx.workspace.resolve(inp.path)
    if not path.is_dir():
        raise ExecutionError(
            f"not a directory: {inp.path}", code="fs.not_a_dir", context={"path": inp.path}
        )
    entries = [
        DirEntry(
            name=child.name,
            is_dir=child.is_dir(),
            size=child.stat().st_size if child.is_file() else 0,
        )
        for child in sorted(path.iterdir())
    ]
    return ListDirOut(path=inp.path, entries=entries)


# --------------------------------------------------------------------------- make_dir


class MakeDirIn(ToolInput):
    path: str


class MakeDirOut(ToolOutput):
    path: str
    created: bool


@tool(
    namespace="filesystem",
    name="make_dir",
    description="Create a directory (and parents). Idempotent.",
    Input=MakeDirIn,
    Output=MakeDirOut,
)
async def make_dir(inp: MakeDirIn, ctx: ToolContext) -> MakeDirOut:
    path = ctx.workspace.resolve(inp.path)
    created = not path.exists()
    path.mkdir(parents=True, exist_ok=True)
    return MakeDirOut(path=inp.path, created=created)


# --------------------------------------------------------------------------- move_path


class MovePathIn(ToolInput):
    src: str
    dst: str


class MovePathOut(ToolOutput):
    src: str
    dst: str


@tool(
    namespace="filesystem",
    name="move_path",
    description="Move/rename a file or directory within the workspace.",
    Input=MovePathIn,
    Output=MovePathOut,
)
async def move_path(inp: MovePathIn, ctx: ToolContext) -> MovePathOut:
    src = ctx.workspace.resolve(inp.src)
    dst = ctx.workspace.resolve(inp.dst)
    if not src.exists():
        raise ExecutionError(
            f"source does not exist: {inp.src}", code="fs.missing", context={"path": inp.src}
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return MovePathOut(src=inp.src, dst=inp.dst)


# --------------------------------------------------------------------------- copy_path


class CopyPathIn(ToolInput):
    src: str
    dst: str


class CopyPathOut(ToolOutput):
    src: str
    dst: str


@tool(
    namespace="filesystem",
    name="copy_path",
    description="Copy a file or directory tree within the workspace.",
    Input=CopyPathIn,
    Output=CopyPathOut,
)
async def copy_path(inp: CopyPathIn, ctx: ToolContext) -> CopyPathOut:
    src = ctx.workspace.resolve(inp.src)
    dst = ctx.workspace.resolve(inp.dst)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    else:
        raise ExecutionError(
            f"source does not exist: {inp.src}", code="fs.missing", context={"path": inp.src}
        )
    return CopyPathOut(src=inp.src, dst=inp.dst)


# --------------------------------------------------------------------------- stat_path


class StatPathIn(ToolInput):
    path: str


class StatPathOut(ToolOutput):
    path: str
    exists: bool
    is_dir: bool
    is_file: bool
    size: int


@tool(
    namespace="filesystem",
    name="stat_path",
    description="Return existence and basic metadata for a path.",
    Input=StatPathIn,
    Output=StatPathOut,
    side_effecting=False,
)
async def stat_path(inp: StatPathIn, ctx: ToolContext) -> StatPathOut:
    path = ctx.workspace.resolve(inp.path)
    exists = path.exists()
    return StatPathOut(
        path=inp.path,
        exists=exists,
        is_dir=path.is_dir(),
        is_file=path.is_file(),
        size=path.stat().st_size if exists and path.is_file() else 0,
    )


# --------------------------------------------------------------------------- glob_search


class GlobSearchIn(ToolInput):
    pattern: str = Field(..., description="Glob pattern, e.g. '**/*.py'.")
    limit: int = Field(500, description="Maximum number of matches to return.")


class GlobSearchOut(ToolOutput):
    pattern: str
    matches: list[str]
    truncated: bool


@tool(
    namespace="filesystem",
    name="glob_search",
    description="Find files matching a glob pattern, relative to the workspace root.",
    Input=GlobSearchIn,
    Output=GlobSearchOut,
    side_effecting=False,
)
async def glob_search(inp: GlobSearchIn, ctx: ToolContext) -> GlobSearchOut:
    root = ctx.workspace.root
    matches: list[str] = []
    for p in sorted(root.glob(inp.pattern)):
        if p.is_file():
            matches.append(ctx.workspace.relpath(p))
    truncated = len(matches) > inp.limit
    return GlobSearchOut(pattern=inp.pattern, matches=matches[: inp.limit], truncated=truncated)


# --------------------------------------------------------------------------- patch_file


class PatchFileIn(ToolInput):
    path: str
    find: str = Field(..., description="Exact substring to replace.")
    replace: str = Field(..., description="Replacement text.")
    count: int = Field(0, description="Max replacements (0 = all).")


class PatchFileOut(ToolOutput):
    path: str
    replacements: int


@tool(
    namespace="filesystem",
    name="patch_file",
    description="Replace an exact substring in a file. Fails if the substring is absent.",
    Input=PatchFileIn,
    Output=PatchFileOut,
)
async def patch_file(inp: PatchFileIn, ctx: ToolContext) -> PatchFileOut:
    path = ctx.workspace.resolve(inp.path)
    if not path.is_file():
        raise ExecutionError(
            f"not a file: {inp.path}", code="fs.not_a_file", context={"path": inp.path}
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    occurrences = text.count(inp.find)
    if occurrences == 0:
        raise ExecutionError(
            f"substring not found in {inp.path}",
            code="fs.patch_not_found",
            context={"path": inp.path},
        )
    n = occurrences if inp.count == 0 else min(inp.count, occurrences)
    new_text = text.replace(inp.find, inp.replace, n)
    path.write_text(new_text, encoding="utf-8")
    return PatchFileOut(path=inp.path, replacements=n)


# Helper kept module-private; used by find_files-style tools elsewhere.
def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)
