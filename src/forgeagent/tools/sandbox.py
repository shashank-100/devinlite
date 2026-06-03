"""Workspace sandboxing.

Every filesystem, repository, and terminal tool operates through a :class:`Workspace`
jailed to a single per-task directory. :meth:`Workspace.resolve` is the choke point
that prevents path-traversal escapes (``..``, absolute paths, and symlinks that point
outside the jail). Terminal commands run with ``cwd`` set to the jail root and a
scrubbed environment.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from forgeagent.errors import SandboxViolationError


@dataclass(frozen=True)
class CommandResult:
    """Result of a sandboxed subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class Workspace:
    """A filesystem jail rooted at ``root``.

    All relative paths handed to tools are resolved against ``root`` and validated to
    live inside it. The real (symlink-resolved) root is computed once at construction.
    """

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, rel: str) -> Path:
        """Resolve ``rel`` inside the jail, raising on any escape attempt.

        Absolute inputs, ``..`` traversal, and symlinks pointing outside the jail are
        all rejected with :class:`SandboxViolationError`.
        """

        if os.path.isabs(rel):
            raise SandboxViolationError(
                "absolute paths are not permitted inside the workspace",
                code="sandbox.absolute_path",
                context={"path": rel},
            )

        # Resolve symlinks so a symlink that escapes the jail is caught.
        candidate = (self._root / rel).resolve()
        if candidate != self._root and self._root not in candidate.parents:
            raise SandboxViolationError(
                "path escapes the workspace jail",
                code="sandbox.escape",
                context={"path": rel, "resolved": str(candidate), "root": str(self._root)},
            )
        return candidate

    def relpath(self, path: Path) -> str:
        """Return ``path`` relative to the jail root (for display in results)."""

        return os.path.relpath(path, self._root)

    def run(
        self,
        command: list[str] | str,
        *,
        timeout: float = 120.0,
        shell: bool = False,
    ) -> CommandResult:
        """Run a subprocess with ``cwd`` pinned to the jail root.

        The environment is scrubbed to a minimal allowlist so commands cannot read the
        host's secrets. Output is captured and truncated by the caller as needed.
        """

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self._root),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "PYTHONUNBUFFERED": "1",
        }
        try:
            proc = subprocess.run(
                command,
                cwd=self._root,
                env=env,
                shell=shell,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                returncode=124,
                stdout=exc.stdout or "" if isinstance(exc.stdout, str) else "",
                stderr=f"command timed out after {timeout}s",
                timed_out=True,
            )
        return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

    def copy_in(self, source: Path | str) -> None:
        """Copy the contents of ``source`` into the (empty) workspace root."""

        src = Path(source).resolve()
        if not src.exists():
            raise SandboxViolationError(
                "source repository does not exist",
                code="sandbox.missing_source",
                context={"source": str(src)},
            )
        shutil.copytree(src, self._root, dirs_exist_ok=True)
