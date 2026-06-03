"""Lightweight in-process metrics.

A process-global counter/gauge registry for the signals the assignment calls out: tool
calls, token usage, compactions, subagents spawned, and retries. Kept dependency-free
(a plain dict behind a small API) so it works in tests and offline; the values are also
mirrored onto OpenTelemetry spans where tracing is enabled.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class Metrics:
    """A tiny thread-safe counter/gauge store."""

    _counters: dict[str, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def incr(self, name: str, amount: float = 1.0) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + amount

    def get(self, name: str) -> float:
        with self._lock:
            return self._counters.get(name, 0.0)

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self._counters)

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()


#: Process-global metrics instance.
METRICS = Metrics()

__all__ = ["METRICS", "Metrics"]
