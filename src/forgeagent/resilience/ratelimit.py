"""Rate limiting via aiolimiter.

External-dependency classes (``web``, ``terminal``, ``llm``) get their own
:class:`aiolimiter.AsyncLimiter`, so the agent cannot hammer a search API, spawn a
runaway number of subprocesses, or exceed a provider's RPM. Pure in-process tools
(filesystem, planning, memory) have no dependency class and pass through a null limiter.

The executor asks the registry for a limiter by the tool's ``dependency_class``; the LLM
client uses the ``llm`` limiter directly. Centralizing the limiters here means a single
place governs all external pressure.
"""

from __future__ import annotations

from aiolimiter import AsyncLimiter


class _NullLimiter:
    """A no-op async context manager for tools with no external dependency."""

    async def __aenter__(self) -> _NullLimiter:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class LimiterRegistry:
    """Maps a dependency-class name to its limiter."""

    def __init__(self, limiters: dict[str, AsyncLimiter]) -> None:
        self._limiters = limiters
        self._null = _NullLimiter()

    def for_class(self, dependency_class: str):
        """Return the limiter for a dependency class (null if none/unknown)."""

        if not dependency_class:
            return self._null
        return self._limiters.get(dependency_class, self._null)


def build_limiter_registry(
    *, web_per_sec: float, terminal_per_sec: float, llm_per_sec: float
) -> LimiterRegistry:
    """Construct the standard limiter registry from per-second rates."""

    return LimiterRegistry(
        {
            "web": AsyncLimiter(max_rate=web_per_sec, time_period=1.0),
            "terminal": AsyncLimiter(max_rate=terminal_per_sec, time_period=1.0),
            "llm": AsyncLimiter(max_rate=llm_per_sec, time_period=1.0),
        }
    )


__all__ = ["LimiterRegistry", "build_limiter_registry"]
