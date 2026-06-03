"""Repository tool catalog (git-backed).

Ten tools wrapping common git operations plus a ripgrep/grep-style symbol search. All
run through ``ctx.workspace.run`` so they execute with ``cwd`` pinned to the jail and a
scrubbed environment. Each tool returns structured output (exit code + parsed/!raw
stdout) rather than dumping shell text, so results stay composable.
"""

from __future__ import annotations

import shlex

from pydantic import Field

from forgeagent.tools.base import ToolContext, ToolInput, ToolOutput, tool
from forgeagent.tools.sandbox import CommandResult


def _git(ctx: ToolContext, *args: str, timeout: float = 60.0) -> CommandResult:
    return ctx.workspace.run(["git", *args], timeout=timeout)


# --------------------------------------------------------------------------- git_status


class GitStatusIn(ToolInput):
    pass


class GitStatusOut(ToolOutput):
    clean: bool
    porcelain: str


@tool(
    namespace="repository",
    name="git_status",
    description="Show working-tree status in porcelain form.",
    Input=GitStatusIn,
    Output=GitStatusOut,
    side_effecting=False,
)
async def git_status(inp: GitStatusIn, ctx: ToolContext) -> GitStatusOut:
    res = _git(ctx, "status", "--porcelain")
    return GitStatusOut(clean=res.stdout.strip() == "", porcelain=res.stdout)


# --------------------------------------------------------------------------- git_diff


class GitDiffIn(ToolInput):
    staged: bool = Field(False, description="Diff the staged index instead of the worktree.")
    path: str | None = Field(None, description="Optional path to restrict the diff.")


class GitDiffOut(ToolOutput):
    diff: str


@tool(
    namespace="repository",
    name="git_diff",
    description="Show a unified diff of working-tree or staged changes.",
    Input=GitDiffIn,
    Output=GitDiffOut,
    side_effecting=False,
)
async def git_diff(inp: GitDiffIn, ctx: ToolContext) -> GitDiffOut:
    args = ["diff"]
    if inp.staged:
        args.append("--cached")
    if inp.path:
        args += ["--", inp.path]
    return GitDiffOut(diff=_git(ctx, *args).stdout)


# --------------------------------------------------------------------------- git_log


class GitLogIn(ToolInput):
    limit: int = Field(10, ge=1, le=100)


class GitLogOut(ToolOutput):
    entries: list[str]


@tool(
    namespace="repository",
    name="git_log",
    description="List recent commit subjects (oneline).",
    Input=GitLogIn,
    Output=GitLogOut,
    side_effecting=False,
)
async def git_log(inp: GitLogIn, ctx: ToolContext) -> GitLogOut:
    res = _git(ctx, "log", f"-{inp.limit}", "--oneline", "--no-color")
    entries = [line for line in res.stdout.splitlines() if line.strip()]
    return GitLogOut(entries=entries)


# --------------------------------------------------------------------------- git_add


class GitAddIn(ToolInput):
    paths: list[str] = Field(default_factory=lambda: ["."])


class GitAddOut(ToolOutput):
    added: list[str]


@tool(
    namespace="repository",
    name="git_add",
    description="Stage the given paths (default: all changes).",
    Input=GitAddIn,
    Output=GitAddOut,
)
async def git_add(inp: GitAddIn, ctx: ToolContext) -> GitAddOut:
    _git(ctx, "add", *inp.paths)
    return GitAddOut(added=inp.paths)


# --------------------------------------------------------------------------- git_commit


class GitCommitIn(ToolInput):
    message: str


class GitCommitOut(ToolOutput):
    committed: bool
    output: str


@tool(
    namespace="repository",
    name="git_commit",
    description="Commit staged changes with a message.",
    Input=GitCommitIn,
    Output=GitCommitOut,
)
async def git_commit(inp: GitCommitIn, ctx: ToolContext) -> GitCommitOut:
    res = ctx.workspace.run(
        ["git", "-c", "user.name=ForgeAgent", "-c", "user.email=forge@local", "commit", "-m", inp.message]
    )
    return GitCommitOut(committed=res.returncode == 0, output=res.stdout + res.stderr)


# --------------------------------------------------------------------------- git_branch


class GitBranchIn(ToolInput):
    name: str | None = Field(None, description="Create this branch; omit to list branches.")


class GitBranchOut(ToolOutput):
    branches: list[str]
    created: str | None = None


@tool(
    namespace="repository",
    name="git_branch",
    description="List branches, or create one if 'name' is given.",
    Input=GitBranchIn,
    Output=GitBranchOut,
)
async def git_branch(inp: GitBranchIn, ctx: ToolContext) -> GitBranchOut:
    created = None
    if inp.name:
        _git(ctx, "branch", inp.name)
        created = inp.name
    res = _git(ctx, "branch", "--no-color")
    branches = [b.lstrip("* ").strip() for b in res.stdout.splitlines() if b.strip()]
    return GitBranchOut(branches=branches, created=created)


# --------------------------------------------------------------------------- git_checkout


class GitCheckoutIn(ToolInput):
    ref: str
    create: bool = Field(False, description="Create the branch before checking it out.")


class GitCheckoutOut(ToolOutput):
    ref: str
    output: str


@tool(
    namespace="repository",
    name="git_checkout",
    description="Check out a branch or ref, optionally creating it.",
    Input=GitCheckoutIn,
    Output=GitCheckoutOut,
)
async def git_checkout(inp: GitCheckoutIn, ctx: ToolContext) -> GitCheckoutOut:
    args = ["checkout"]
    if inp.create:
        args.append("-b")
    args.append(inp.ref)
    res = _git(ctx, *args)
    return GitCheckoutOut(ref=inp.ref, output=res.stdout + res.stderr)


# --------------------------------------------------------------------------- list_tracked_files


class ListTrackedIn(ToolInput):
    pass


class ListTrackedOut(ToolOutput):
    files: list[str]


@tool(
    namespace="repository",
    name="list_tracked_files",
    description="List files tracked by git.",
    Input=ListTrackedIn,
    Output=ListTrackedOut,
    side_effecting=False,
)
async def list_tracked_files(inp: ListTrackedIn, ctx: ToolContext) -> ListTrackedOut:
    res = _git(ctx, "ls-files")
    return ListTrackedOut(files=[f for f in res.stdout.splitlines() if f.strip()])


# --------------------------------------------------------------------------- list_changed_files


class ListChangedIn(ToolInput):
    pass


class ListChangedOut(ToolOutput):
    files: list[str]


@tool(
    namespace="repository",
    name="list_changed_files",
    description="List files changed in the working tree relative to HEAD.",
    Input=ListChangedIn,
    Output=ListChangedOut,
    side_effecting=False,
)
async def list_changed_files(inp: ListChangedIn, ctx: ToolContext) -> ListChangedOut:
    res = _git(ctx, "status", "--porcelain")
    files = [line[3:].strip() for line in res.stdout.splitlines() if line.strip()]
    return ListChangedOut(files=files)


# --------------------------------------------------------------------------- find_symbol


class FindSymbolIn(ToolInput):
    symbol: str = Field(..., description="Identifier or text to search for.")
    glob: str = Field("", description="Optional pathspec glob, e.g. '*.py'.")
    limit: int = Field(100, ge=1, le=1000)


class SymbolHit(ToolOutput):
    file: str
    line: int
    text: str


class FindSymbolOut(ToolOutput):
    symbol: str
    hits: list[SymbolHit]


@tool(
    namespace="repository",
    name="find_symbol",
    description="Search tracked files for a symbol/text using git grep, returning hits.",
    Input=FindSymbolIn,
    Output=FindSymbolOut,
    side_effecting=False,
)
async def find_symbol(inp: FindSymbolIn, ctx: ToolContext) -> FindSymbolOut:
    args = ["grep", "-n", "--no-color", inp.symbol]
    if inp.glob:
        args += ["--", inp.glob]
    res = _git(ctx, *args)
    hits: list[SymbolHit] = []
    for line in res.stdout.splitlines()[: inp.limit]:
        # format: path:line:text
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            hits.append(SymbolHit(file=parts[0], line=int(parts[1]), text=parts[2]))
    return FindSymbolOut(symbol=inp.symbol, hits=hits)


# helper retained for potential shell-quoting needs by callers
def _q(s: str) -> str:
    return shlex.quote(s)
