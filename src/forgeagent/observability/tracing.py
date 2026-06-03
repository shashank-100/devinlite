"""OpenTelemetry tracing setup.

``configure_tracing`` is idempotent and a no-op unless enabled, so tests and offline runs
don't require a collector. When enabled it installs an OTLP/HTTP exporter (pointed at the
collector in docker-compose). The :func:`tool_span` / :func:`agent_span` helpers wrap
tool and agent execution so latency and errors are visible per tool, namespace, and role
— the spans the assignment asks to track (tool latency, agent latency, errors, traces).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, Tracer

_CONFIGURED = False
_TRACER: Tracer | None = None


def configure_tracing(*, enabled: bool, endpoint: str, service_name: str = "forgeagent") -> None:
    """Install a tracer provider once. No-op when ``enabled`` is False."""

    global _CONFIGURED, _TRACER
    if _CONFIGURED:
        return
    if not enabled:
        _TRACER = trace.get_tracer(service_name)  # default no-op provider
        _CONFIGURED = True
        return

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
    )
    trace.set_tracer_provider(provider)
    _TRACER = trace.get_tracer(service_name)
    _CONFIGURED = True


def get_tracer() -> Tracer:
    if _TRACER is None:
        configure_tracing(enabled=False, endpoint="")
    assert _TRACER is not None
    return _TRACER


@contextmanager
def tool_span(*, tool: str, namespace: str, task_id: str) -> Iterator[Span]:
    with get_tracer().start_as_current_span("tool.execute") as span:
        span.set_attribute("forge.tool", tool)
        span.set_attribute("forge.namespace", namespace)
        span.set_attribute("forge.task_id", task_id)
        yield span


@contextmanager
def agent_span(*, role: str, task_id: str) -> Iterator[Span]:
    with get_tracer().start_as_current_span("agent.run") as span:
        span.set_attribute("forge.role", role)
        span.set_attribute("forge.task_id", task_id)
        yield span


__all__ = ["agent_span", "configure_tracing", "get_tracer", "tool_span"]
