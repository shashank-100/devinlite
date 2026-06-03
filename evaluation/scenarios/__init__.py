"""Deterministic evaluation scenarios.

A scenario seeds a workspace, supplies a scripted LLM conversation that drives the full
orchestrator -> research -> coding -> qa pipeline, and declares the success criteria the
harness scores against. Scenarios double as integration-test fixtures.
"""

from .rate_limit_middleware import RateLimitMiddlewareScenario, Scenario

__all__ = ["RateLimitMiddlewareScenario", "Scenario"]
