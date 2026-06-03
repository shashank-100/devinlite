"""Terminal tool catalog.

All commands run through ``ctx.workspace.run`` (cwd pinned to the jail, scrubbed env,
captured output, hard timeout). These are the ``terminal`` dependency class, so the
executor rate-limits them. Output is truncated to keep tool results bounded for context.
"""

from __future__ import annotations

from pydantic import Field

from forgeagent.tools.base import ToolContext, ToolInput, ToolOutput, tool

_MAX_OUTPUT = 12_000


def _clip(text: str) -> str:
    return text if len(text) <= _MAX_OUTPUT else text[:_MAX_OUTPUT] + "\n…[truncated]"


# --------------------------------------------------------------------------- run_command


class RunCommandIn(ToolInput):
    command: list[str] = Field(..., description="Argv list, e.g. ['ls', '-la'].")
    timeout: float = Field(120.0, ge=1, le=600)


class RunCommandOut(ToolOutput):
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


@tool(
    namespace="terminal",
    name="run_command",
    description="Run an arbitrary command (argv list) in the workspace and capture output.",
    Input=RunCommandIn,
    Output=RunCommandOut,
    dependency_class="terminal",
)
async def run_command(inp: RunCommandIn, ctx: ToolContext) -> RunCommandOut:
    res = ctx.workspace.run(inp.command, timeout=inp.timeout)
    return RunCommandOut(
        returncode=res.returncode,
        stdout=_clip(res.stdout),
        stderr=_clip(res.stderr),
        timed_out=res.timed_out,
    )


# --------------------------------------------------------------------------- run_tests


class RunTestsIn(ToolInput):
    path: str = Field("", description="Optional test path/expression to pass to pytest.")
    timeout: float = Field(300.0, ge=1, le=600)


class RunTestsOut(ToolOutput):
    passed: bool
    returncode: int
    output: str


@tool(
    namespace="terminal",
    name="run_tests",
    description="Run pytest in the workspace and report pass/fail with output.",
    Input=RunTestsIn,
    Output=RunTestsOut,
    dependency_class="terminal",
)
async def run_tests(inp: RunTestsIn, ctx: ToolContext) -> RunTestsOut:
    cmd = ["python", "-m", "pytest", "-q"]
    if inp.path:
        cmd.append(inp.path)
    res = ctx.workspace.run(cmd, timeout=inp.timeout)
    return RunTestsOut(
        passed=res.returncode == 0,
        returncode=res.returncode,
        output=_clip(res.stdout + res.stderr),
    )


# --------------------------------------------------------------------------- run_linter


class RunLinterIn(ToolInput):
    path: str = Field(".", description="Path to lint.")
    timeout: float = Field(120.0, ge=1, le=600)


class RunLinterOut(ToolOutput):
    clean: bool
    returncode: int
    output: str


@tool(
    namespace="terminal",
    name="run_linter",
    description="Run ruff (if available) over the workspace and report findings.",
    Input=RunLinterIn,
    Output=RunLinterOut,
    dependency_class="terminal",
)
async def run_linter(inp: RunLinterIn, ctx: ToolContext) -> RunLinterOut:
    res = ctx.workspace.run(["ruff", "check", inp.path], timeout=inp.timeout)
    return RunLinterOut(
        clean=res.returncode == 0, returncode=res.returncode, output=_clip(res.stdout + res.stderr)
    )


# --------------------------------------------------------------------------- run_build


class RunBuildIn(ToolInput):
    command: list[str] = Field(
        default_factory=lambda: ["python", "-m", "build"],
        description="Build command argv.",
    )
    timeout: float = Field(300.0, ge=1, le=600)


class RunBuildOut(ToolOutput):
    succeeded: bool
    returncode: int
    output: str


@tool(
    namespace="terminal",
    name="run_build",
    description="Run a build command in the workspace and report success.",
    Input=RunBuildIn,
    Output=RunBuildOut,
    dependency_class="terminal",
)
async def run_build(inp: RunBuildIn, ctx: ToolContext) -> RunBuildOut:
    res = ctx.workspace.run(inp.command, timeout=inp.timeout)
    return RunBuildOut(
        succeeded=res.returncode == 0,
        returncode=res.returncode,
        output=_clip(res.stdout + res.stderr),
    )


# --------------------------------------------------------------------------- install_deps


class InstallDepsIn(ToolInput):
    packages: list[str] = Field(..., description="Packages to install with pip.")
    timeout: float = Field(300.0, ge=1, le=600)


class InstallDepsOut(ToolOutput):
    succeeded: bool
    output: str


@tool(
    namespace="terminal",
    name="install_deps",
    description="Install Python packages with pip inside the workspace.",
    Input=InstallDepsIn,
    Output=InstallDepsOut,
    dependency_class="terminal",
)
async def install_deps(inp: InstallDepsIn, ctx: ToolContext) -> InstallDepsOut:
    res = ctx.workspace.run(
        ["python", "-m", "pip", "install", *inp.packages], timeout=inp.timeout
    )
    return InstallDepsOut(succeeded=res.returncode == 0, output=_clip(res.stdout + res.stderr))


# --------------------------------------------------------------------------- run_python


class RunPythonIn(ToolInput):
    code: str = Field(..., description="Python source to execute with `python -c`.")
    timeout: float = Field(60.0, ge=1, le=600)


class RunPythonOut(ToolOutput):
    returncode: int
    stdout: str
    stderr: str


@tool(
    namespace="terminal",
    name="run_python",
    description="Execute a snippet of Python via `python -c` in the workspace.",
    Input=RunPythonIn,
    Output=RunPythonOut,
    dependency_class="terminal",
)
async def run_python(inp: RunPythonIn, ctx: ToolContext) -> RunPythonOut:
    res = ctx.workspace.run(["python", "-c", inp.code], timeout=inp.timeout)
    return RunPythonOut(
        returncode=res.returncode, stdout=_clip(res.stdout), stderr=_clip(res.stderr)
    )
