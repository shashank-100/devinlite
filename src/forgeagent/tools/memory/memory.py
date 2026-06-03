"""Memory tool catalog.

Operates on the agent's own :class:`MemoryStore` (``ctx.memory``) and its execution
state's artifact list. Because each agent owns its store, these tools are a key part of
Tier-2 context offloading: the model can stash detail in memory / as artifacts and
recall it on demand, keeping the live context small without losing information.
"""

from __future__ import annotations

from pydantic import Field

from forgeagent.agent.state import Artifact
from forgeagent.errors import ExecutionError
from forgeagent.tools.base import ToolContext, ToolInput, ToolOutput, tool


def _memory(ctx: ToolContext):
    if ctx.memory is None:
        raise ExecutionError("no memory store bound to this context", code="memory.unbound")
    return ctx.memory


def _state(ctx: ToolContext):
    state = ctx.extras.get("state")
    if state is None:
        raise ExecutionError("no execution state bound to this context", code="memory.no_state")
    return state


# --------------------------------------------------------------------------- remember


class RememberIn(ToolInput):
    key: str
    value: str
    tags: list[str] = Field(default_factory=list)


class RememberOut(ToolOutput):
    key: str


@tool(
    namespace="memory",
    name="remember",
    description="Store a value under a key for later recall.",
    Input=RememberIn,
    Output=RememberOut,
)
async def remember(inp: RememberIn, ctx: ToolContext) -> RememberOut:
    _memory(ctx).remember(inp.key, inp.value, inp.tags)
    return RememberOut(key=inp.key)


# --------------------------------------------------------------------------- recall


class RecallIn(ToolInput):
    key: str


class RecallOut(ToolOutput):
    key: str
    found: bool
    value: str


@tool(
    namespace="memory",
    name="recall",
    description="Recall a previously stored value by key.",
    Input=RecallIn,
    Output=RecallOut,
    side_effecting=False,
)
async def recall(inp: RecallIn, ctx: ToolContext) -> RecallOut:
    value = _memory(ctx).recall(inp.key)
    return RecallOut(key=inp.key, found=value is not None, value=value or "")


# --------------------------------------------------------------------------- search_memory


class SearchMemoryIn(ToolInput):
    query: str


class SearchMemoryOut(ToolOutput):
    matches: list[str]


@tool(
    namespace="memory",
    name="search_memory",
    description="Search stored memories by key/value/tag substring.",
    Input=SearchMemoryIn,
    Output=SearchMemoryOut,
    side_effecting=False,
)
async def search_memory(inp: SearchMemoryIn, ctx: ToolContext) -> SearchMemoryOut:
    hits = _memory(ctx).search(inp.query)
    return SearchMemoryOut(matches=[f"{e.key}: {e.value[:120]}" for e in hits])


# --------------------------------------------------------------------------- forget


class ForgetIn(ToolInput):
    key: str


class ForgetOut(ToolOutput):
    existed: bool


@tool(
    namespace="memory",
    name="forget",
    description="Delete a stored memory by key.",
    Input=ForgetIn,
    Output=ForgetOut,
)
async def forget(inp: ForgetIn, ctx: ToolContext) -> ForgetOut:
    return ForgetOut(existed=_memory(ctx).forget(inp.key))


# --------------------------------------------------------------------------- list_memories


class ListMemoriesIn(ToolInput):
    pass


class ListMemoriesOut(ToolOutput):
    keys: list[str]


@tool(
    namespace="memory",
    name="list_memories",
    description="List all stored memory keys.",
    Input=ListMemoriesIn,
    Output=ListMemoriesOut,
    side_effecting=False,
)
async def list_memories(inp: ListMemoriesIn, ctx: ToolContext) -> ListMemoriesOut:
    return ListMemoriesOut(keys=_memory(ctx).keys())


# --------------------------------------------------------------------------- write_scratchpad


class WriteScratchpadIn(ToolInput):
    text: str
    append: bool = False


class WriteScratchpadOut(ToolOutput):
    length: int


@tool(
    namespace="memory",
    name="write_scratchpad",
    description="Write (or append to) the agent's free-form scratchpad.",
    Input=WriteScratchpadIn,
    Output=WriteScratchpadOut,
)
async def write_scratchpad(inp: WriteScratchpadIn, ctx: ToolContext) -> WriteScratchpadOut:
    mem = _memory(ctx)
    mem.write_scratchpad(inp.text, append=inp.append)
    return WriteScratchpadOut(length=len(mem.read_scratchpad()))


# --------------------------------------------------------------------------- read_scratchpad


class ReadScratchpadIn(ToolInput):
    pass


class ReadScratchpadOut(ToolOutput):
    content: str


@tool(
    namespace="memory",
    name="read_scratchpad",
    description="Read the agent's scratchpad.",
    Input=ReadScratchpadIn,
    Output=ReadScratchpadOut,
    side_effecting=False,
)
async def read_scratchpad(inp: ReadScratchpadIn, ctx: ToolContext) -> ReadScratchpadOut:
    return ReadScratchpadOut(content=_memory(ctx).read_scratchpad())


# --------------------------------------------------------------------------- save_artifact


class SaveArtifactIn(ToolInput):
    id: str
    kind: str = Field("note", description="file|diff|report|test|note")
    path: str | None = None
    summary: str = ""


class SaveArtifactOut(ToolOutput):
    id: str
    artifact_count: int


@tool(
    namespace="memory",
    name="save_artifact",
    description="Record a durable artifact (file/diff/report/test/note) on the run.",
    Input=SaveArtifactIn,
    Output=SaveArtifactOut,
)
async def save_artifact(inp: SaveArtifactIn, ctx: ToolContext) -> SaveArtifactOut:
    state = _state(ctx)
    kind = inp.kind if inp.kind in {"file", "diff", "report", "test", "note"} else "note"
    state.add_artifact(Artifact(id=inp.id, kind=kind, path=inp.path, summary=inp.summary))  # type: ignore[arg-type]
    return SaveArtifactOut(id=inp.id, artifact_count=len(state.artifacts))


# --------------------------------------------------------------------------- list_artifacts


class ListArtifactsIn(ToolInput):
    pass


class ListArtifactsOut(ToolOutput):
    artifacts: list[str]


@tool(
    namespace="memory",
    name="list_artifacts",
    description="List artifacts recorded on the current run.",
    Input=ListArtifactsIn,
    Output=ListArtifactsOut,
    side_effecting=False,
)
async def list_artifacts(inp: ListArtifactsIn, ctx: ToolContext) -> ListArtifactsOut:
    state = _state(ctx)
    return ListArtifactsOut(
        artifacts=[f"[{a.kind}] {a.id}" + (f" @ {a.path}" if a.path else "") for a in state.artifacts]
    )
