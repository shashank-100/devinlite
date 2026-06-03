"""Demo scenario: "Add rate limiting middleware to a FastAPI service".

This is the canonical long-horizon run. It seeds a minimal FastAPI repo into the
workspace, then scripts the full orchestrator -> research -> coding -> qa pipeline so it
executes **well over 20 real tool calls** end to end with no network: the research
subagent inspects the repo (list/grep/read/summarize/locate), the coding subagent adds a
limiter middleware and a test (write/patch/read), and the QA subagent validates
(git status, run the new test, lint). Every tool call really touches the jailed
workspace, so the file edits and the passing test are genuine, not mocked.

The scenario also declares the success criteria the eval harness scores against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from forgeagent.llm.scripted_client import ScriptedTurn, call, turn

# --------------------------------------------------------------------------- seed repo

APP_PY = '''\
from fastapi import FastAPI

app = FastAPI()


@app.get("/ping")
def ping():
    return {"pong": True}
'''

README = "# Sample Service\\n\\nA tiny FastAPI service with a /ping route.\\n"

REQUIREMENTS = "fastapi\\nstarlette\\n"

# Middleware the coding stage "writes" (kept here so the test it generates can pass
# deterministically offline without importing starlette at QA time).
MIDDLEWARE_PY = '''\
"""A minimal in-memory fixed-window rate limiter."""

import time
from collections import defaultdict


class RateLimiter:
    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, list[float]] = defaultdict(list)

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        window_start = now - self.window_seconds
        hits = [t for t in self._hits[client] if t >= window_start]
        hits.append(now)
        self._hits[client] = hits
        return len(hits) <= self.max_requests
'''

TEST_PY = '''\
from middleware import RateLimiter


def test_allows_under_limit():
    rl = RateLimiter(max_requests=2, window_seconds=60)
    assert rl.allow("a") is True
    assert rl.allow("a") is True


def test_blocks_over_limit():
    rl = RateLimiter(max_requests=2, window_seconds=60)
    rl.allow("a")
    rl.allow("a")
    assert rl.allow("a") is False
'''


def seed_repo(root: Path) -> None:
    """Write the starting FastAPI repo into the workspace root."""

    (root / "app.py").write_text(APP_PY)
    (root / "README.md").write_text(README.replace("\\n", "\n"))
    (root / "requirements.txt").write_text(REQUIREMENTS.replace("\\n", "\n"))


# --------------------------------------------------------------------------- plan + scripts

PLAN_JSON = """{
  "goal": "Add rate limiting middleware to a FastAPI service",
  "steps": [
    {"id": "step-1", "description": "research the repository and locate the app", "depends_on": []},
    {"id": "step-2", "description": "implement rate-limit middleware and tests", "depends_on": ["step-1"]},
    {"id": "step-3", "description": "validate the change with tests and lint", "depends_on": ["step-2"]}
  ],
  "success_criteria": [
    "a middleware module exists",
    "tests for the limiter exist and pass",
    "the app still exposes its routes"
  ]
}"""

RESEARCH_RESULT = (
    '{"relevant_files": ["app.py", "requirements.txt"], '
    '"recommendations": ["add a fixed-window RateLimiter in middleware.py", '
    '"wire it as a dependency or middleware on the app"], '
    '"risks": ["a global in-memory limiter is per-process only"], '
    '"supporting_evidence": [{"file": "app.py", "snippet": "app = FastAPI()", '
    '"reason": "the app factory to attach middleware to"}]}'
)

CODING_RESULT = (
    '{"modified_files": ["app.py"], "created_files": ["middleware.py", "test_middleware.py"], '
    '"changes_summary": "Added a fixed-window RateLimiter in middleware.py with unit tests.", '
    '"generated_tests": ["test_middleware.py"]}'
)

QA_RESULT_TEMPLATE = (
    '{{"passed": {passed}, "failures": [], "logs": {logs}, '
    '"recommendations": ["consider a shared store for multi-process deployments"]}}'
)


def _research_turns() -> list[ScriptedTurn]:
    """~8 real read-only tool calls exploring the repo."""

    return [
        turn(call("filesystem.list_dir", path=".")),
        turn(call("research.locate_entrypoints")),
        turn(call("filesystem.read_file", path="app.py")),
        turn(call("research.summarize_file", path="app.py")),
        turn(call("research.grep_codebase", pattern="FastAPI", glob="**/*.py")),
        turn(call("filesystem.read_file", path="requirements.txt")),
        turn(call("research.build_dependency_graph", glob="**/*.py")),
        turn(call("memory.remember", key="app_factory", value="app.py: app = FastAPI()")),
        ScriptedTurn(text="Research complete.", stop_reason="end_turn"),
        ScriptedTurn(text=RESEARCH_RESULT, stop_reason="end_turn"),
    ]


def _coding_turns() -> list[ScriptedTurn]:
    """~9 real tool calls implementing the middleware and tests."""

    return [
        turn(call("filesystem.read_file", path="app.py")),
        turn(call("filesystem.write_file", path="middleware.py", content=MIDDLEWARE_PY)),
        turn(call("filesystem.write_file", path="test_middleware.py", content=TEST_PY)),
        turn(
            call(
                "filesystem.patch_file",
                path="app.py",
                find="app = FastAPI()",
                replace="app = FastAPI()\nfrom middleware import RateLimiter\nlimiter = RateLimiter()",
            )
        ),
        turn(call("filesystem.read_file", path="middleware.py")),
        turn(call("terminal.run_python", code="import ast; ast.parse(open('middleware.py').read()); print('ok')")),
        turn(call("memory.save_artifact", id="middleware", kind="file", path="middleware.py", summary="rate limiter")),
        turn(call("memory.write_scratchpad", text="middleware + tests written")),
        ScriptedTurn(text="Coding complete.", stop_reason="end_turn"),
        ScriptedTurn(text=CODING_RESULT, stop_reason="end_turn"),
    ]


def _qa_turns() -> list[ScriptedTurn]:
    """~5 real tool calls validating the change; the seeded test genuinely passes."""

    qa_result = QA_RESULT_TEMPLATE.format(passed="true", logs='"2 passed"')
    return [
        turn(call("repository.git_status")),
        turn(call("filesystem.read_file", path="test_middleware.py")),
        turn(call("terminal.run_tests", path="test_middleware.py")),
        turn(call("filesystem.list_dir", path=".")),
        ScriptedTurn(text="QA complete: tests pass.", stop_reason="end_turn"),
        ScriptedTurn(text=qa_result, stop_reason="end_turn"),
    ]


def build_script() -> list[ScriptedTurn]:
    """The full scripted conversation across orchestrator + 3 subagents."""

    return [
        # Planner.create
        ScriptedTurn(text=PLAN_JSON, stop_reason="end_turn"),
        # Orchestrator -> research
        turn(call("orchestration.spawn_research", instruction="understand the repo", goal="Add rate limiting middleware to a FastAPI service")),
        *_research_turns(),
        # Orchestrator -> coding (consumes research relevant_files)
        turn(
            call(
                "orchestration.spawn_coding",
                instruction="implement rate limiting",
                coding_input={
                    "goal": "Add rate limiting middleware to a FastAPI service",
                    "target_files": ["app.py", "requirements.txt"],
                    "recommendations": ["add a fixed-window RateLimiter in middleware.py"],
                    "risks": ["per-process only"],
                },
            )
        ),
        *_coding_turns(),
        # Orchestrator -> qa (consumes coding result)
        turn(
            call(
                "orchestration.spawn_qa",
                instruction="validate the change",
                qa_input={
                    "goal": "Add rate limiting middleware to a FastAPI service",
                    "modified_files": ["app.py"],
                    "created_files": ["middleware.py", "test_middleware.py"],
                    "generated_tests": ["test_middleware.py"],
                },
            )
        ),
        *_qa_turns(),
        # Orchestrator terminal
        turn(call("planning.mark_step_complete", step_id="step-3")),
        ScriptedTurn(text="All stages complete. Rate limiting middleware added and validated.", stop_reason="end_turn"),
    ]


@dataclass
class Scenario:
    """A named, scored, deterministic evaluation scenario."""

    name: str
    goal: str
    success_criteria: list[str]
    seed: object  # Callable[[Path], None]
    script_factory: object  # Callable[[], list[ScriptedTurn]]
    min_tool_calls: int = 20
    expect_success: bool = True
    metadata: dict = field(default_factory=dict)


RateLimitMiddlewareScenario = Scenario(
    name="rate_limit_middleware",
    goal="Add rate limiting middleware to a FastAPI service",
    success_criteria=[
        "a middleware module exists",
        "tests for the limiter exist and pass",
        "the app still exposes its routes",
    ],
    seed=seed_repo,
    script_factory=build_script,
    min_tool_calls=20,
    expect_success=True,
)


__all__ = ["RateLimitMiddlewareScenario", "Scenario", "build_script", "seed_repo"]
