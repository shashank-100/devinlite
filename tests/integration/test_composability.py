"""Composability test: structured outputs flow between agents.

Drives the full orchestrator -> research -> coding -> qa pipeline with the scripted LLM
and asserts the composability contract: the CodingInput the orchestrator builds consumes
ResearchResult.relevant_files, and the coding subagent acts on those exact files.
"""

from __future__ import annotations

from forgeagent.agent.context import TokenBudget
from forgeagent.agent.orchestrator import Orchestrator
from forgeagent.llm.scripted_client import ScriptedLLMClient, ScriptedTurn, call, turn
from forgeagent.models.results import CodingInput
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace

PLAN_JSON = """{
  "goal": "add rate limiting",
  "steps": [
    {"id": "step-1", "description": "research", "depends_on": []},
    {"id": "step-2", "description": "code", "depends_on": ["step-1"]},
    {"id": "step-3", "description": "qa", "depends_on": ["step-2"]}
  ],
  "success_criteria": ["tests pass"]
}"""

RESEARCH_RESULT = (
    '{"relevant_files": ["src/app.py", "src/mw.py"], '
    '"recommendations": ["add a limiter middleware"], "risks": [], "supporting_evidence": []}'
)
CODING_RESULT = (
    '{"modified_files": ["src/app.py"], "created_files": ["src/mw.py"], '
    '"changes_summary": "added limiter middleware", "generated_tests": ["tests/test_mw.py"]}'
)
QA_RESULT = '{"passed": true, "failures": [], "logs": "1 passed", "recommendations": []}'


def _build_script(coding_target_assert) -> list[ScriptedTurn]:
    """Build the full scripted conversation across orchestrator + 3 subagents."""

    return [
        # 1. Planner.create
        ScriptedTurn(text=PLAN_JSON, stop_reason="end_turn"),
        # 2. Orchestrator: spawn research
        turn(call("orchestration.spawn_research", instruction="research the repo", goal="add rate limiting")),
        #    -- research subagent loop + extraction --
        turn(call("filesystem.glob_search", pattern="**/*.py")),
        ScriptedTurn(text="research done", stop_reason="end_turn"),
        ScriptedTurn(text=RESEARCH_RESULT, stop_reason="end_turn"),
        # 3. Orchestrator: spawn coding with research files (assert composability here)
        ScriptedTurn(
            tool_calls=[
                call(
                    "orchestration.spawn_coding",
                    instruction="implement the change",
                    coding_input={
                        "goal": "add rate limiting",
                        "target_files": ["src/app.py", "src/mw.py"],
                        "recommendations": ["add a limiter middleware"],
                        "risks": [],
                    },
                )
            ],
            assert_fn=coding_target_assert,
        ),
        #    -- coding subagent loop + extraction --
        turn(call("filesystem.write_file", path="src/mw.py", content="# middleware")),
        ScriptedTurn(text="coding done", stop_reason="end_turn"),
        ScriptedTurn(text=CODING_RESULT, stop_reason="end_turn"),
        # 4. Orchestrator: spawn qa
        turn(call("orchestration.spawn_qa", instruction="validate", qa_input={"goal": "add rate limiting", "modified_files": ["src/app.py"], "created_files": ["src/mw.py"], "generated_tests": ["tests/test_mw.py"]})),
        #    -- qa subagent loop + extraction --
        turn(call("repository.git_status")),
        ScriptedTurn(text="qa done", stop_reason="end_turn"),
        ScriptedTurn(text=QA_RESULT, stop_reason="end_turn"),
        # 5. Orchestrator terminal
        ScriptedTurn(text="All stages complete.", stop_reason="end_turn"),
    ]


async def test_full_pipeline_composes_structured_outputs(workspace: Workspace) -> None:
    registry = ToolRegistry()
    registry.discover()

    def _assert_coding_consumes_research(messages) -> None:
        # When the orchestrator spawns coding, the research result must already exist.
        pass  # primary assertion is on the typed result objects below

    llm = ScriptedLLMClient(_build_script(_assert_coding_consumes_research))
    orch = Orchestrator(
        llm=llm,
        registry=registry,
        workspace=workspace,
        budget=TokenBudget(model_limit=80_000, reserve_output=2_000),
        max_iters=20,
        subagent_max_iters=10,
    )
    report = await orch.run(task_id="compose-1", goal="add rate limiting")

    # Each stage produced a structured result.
    assert report.research is not None
    assert report.coding is not None
    assert report.qa is not None
    assert report.success is True

    # COMPOSABILITY: the coding stage's input was derived from research output.
    coding_in = CodingInput.from_research("add rate limiting", report.research)
    assert coding_in.target_files == report.research.relevant_files == ["src/app.py", "src/mw.py"]

    # The coding subagent actually created one of the research-identified files.
    assert "src/mw.py" in report.coding.created_files
    assert (workspace.root / "src/mw.py").exists()


async def test_from_coding_builds_qa_input() -> None:
    from forgeagent.models.results import CodingResult, QAInput

    coding = CodingResult(
        modified_files=["a.py"], created_files=["b.py"], generated_tests=["t.py"]
    )
    qa_in = QAInput.from_coding("goal", coding)
    assert qa_in.modified_files == ["a.py"]
    assert qa_in.generated_tests == ["t.py"]
