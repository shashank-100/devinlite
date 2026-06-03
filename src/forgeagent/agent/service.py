"""Run-service assembly.

The single place that wires the production pieces together — LLM client selection,
retry runners, rate limiters, token budget, persistence — into a ready-to-run
:class:`Orchestrator`. The API and the evaluation harness both go through here so the
wiring is identical in production and in eval.
"""

from __future__ import annotations

from pathlib import Path

from forgeagent.agent.context import HeuristicTokenCounter, LiteLLMTokenCounter, TokenBudget
from forgeagent.agent.orchestrator import Orchestrator
from forgeagent.agent.state import ExecutionState
from forgeagent.config import Settings
from forgeagent.llm.base import LLMClient
from forgeagent.llm.litellm_client import LiteLLMClient
from forgeagent.persistence import RunStore
from forgeagent.resilience import make_llm_retry_runner
from forgeagent.resilience.ratelimit import build_limiter_registry
from forgeagent.tools.registry import ToolRegistry
from forgeagent.tools.sandbox import Workspace


def build_token_budget(settings: Settings) -> TokenBudget:
    return TokenBudget(
        model_limit=settings.model_token_limit,
        reserve_output=settings.reserve_output_tokens,
        soft_ratio=settings.soft_ratio,
    )


def build_real_llm(settings: Settings) -> LLMClient:
    """Construct a LiteLLM client with retries + an LLM rate limiter wired in."""

    limiters = build_limiter_registry(
        web_per_sec=settings.rl_web_per_sec,
        terminal_per_sec=settings.rl_terminal_per_sec,
        llm_per_sec=settings.rl_llm_per_sec,
    )
    return LiteLLMClient(
        model=settings.model,
        api_key=settings.anthropic_api_key or None,
        retry_runner=make_llm_retry_runner(),
        limiter=limiters.for_class("llm"),
    )


def build_orchestrator(
    *,
    settings: Settings,
    registry: ToolRegistry,
    workspace: Workspace,
    llm: LLMClient,
    summarizer: LLMClient | None = None,
    on_persist=None,
) -> Orchestrator:
    """Assemble an Orchestrator from explicit dependencies (testable seam)."""

    return Orchestrator(
        llm=llm,
        registry=registry,
        workspace=workspace,
        budget=build_token_budget(settings),
        summarizer=summarizer,
        max_iters=settings.max_iters,
        on_persist=on_persist,
    )


def prepare_workspace(settings: Settings, task_id: str, repo_path: str | None) -> Workspace:
    """Create the per-task jailed workspace, optionally seeding it from a repo."""

    ws = Workspace(Path(settings.workspaces_dir) / task_id)
    if repo_path:
        ws.copy_in(repo_path)
    return ws


def build_run_store(settings: Settings, task_id: str) -> RunStore:
    return RunStore(settings.runs_dir, task_id)


def build_counter(settings: Settings):
    """A real token counter for litellm runs; the heuristic one otherwise."""

    if settings.llm == "litellm":
        try:
            return LiteLLMTokenCounter(settings.model)
        except Exception:  # noqa: BLE001 - fall back if litellm tokenizer unavailable
            return HeuristicTokenCounter()
    return HeuristicTokenCounter()


__all__ = [
    "build_counter",
    "build_orchestrator",
    "build_real_llm",
    "build_run_store",
    "build_token_budget",
    "prepare_workspace",
]


def _noop_persist(_state: ExecutionState) -> None:  # pragma: no cover - convenience
    return None
