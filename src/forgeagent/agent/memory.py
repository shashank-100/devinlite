"""In-process memory store backing the ``memory`` namespace tools.

Each agent (orchestrator and every subagent) gets its *own* ``MemoryStore`` instance.
That per-agent ownership is part of subagent isolation: a child writing to memory cannot
clobber the parent's memory, because they are different objects. The store keeps simple
keyed entries, a free-form scratchpad, and a list of artifacts; it is deliberately plain
data so it serializes cleanly into persisted state.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class MemoryEntry(BaseModel):
    key: str
    value: str
    tags: list[str] = Field(default_factory=list)


class MemoryStore:
    """A small, isolated key/value + scratchpad store for one agent."""

    def __init__(self) -> None:
        self._entries: dict[str, MemoryEntry] = {}
        self._scratchpad: str = ""

    # -- keyed memory -------------------------------------------------------
    def remember(self, key: str, value: str, tags: list[str] | None = None) -> None:
        self._entries[key] = MemoryEntry(key=key, value=value, tags=tags or [])

    def recall(self, key: str) -> str | None:
        entry = self._entries.get(key)
        return entry.value if entry else None

    def forget(self, key: str) -> bool:
        return self._entries.pop(key, None) is not None

    def keys(self) -> list[str]:
        return sorted(self._entries)

    def search(self, query: str) -> list[MemoryEntry]:
        q = query.lower()
        return [
            e
            for e in self._entries.values()
            if q in e.key.lower() or q in e.value.lower() or any(q in t.lower() for t in e.tags)
        ]

    # -- scratchpad ---------------------------------------------------------
    def write_scratchpad(self, text: str, *, append: bool = False) -> None:
        self._scratchpad = (self._scratchpad + "\n" + text) if append else text

    def read_scratchpad(self) -> str:
        return self._scratchpad


__all__ = ["MemoryEntry", "MemoryStore"]
