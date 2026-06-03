"""Research tool catalog.

Mixes local codebase-analysis tools (jailed to the workspace) with web tools. The web
tools are the ``web`` dependency class so the executor rate-limits them; they degrade
gracefully when offline (returning a structured "unavailable" result rather than
raising), which keeps deterministic test/eval runs green without network.
"""

from __future__ import annotations

import re

from pydantic import Field

from forgeagent.tools.base import ToolContext, ToolInput, ToolOutput, tool

# --------------------------------------------------------------------------- grep_codebase


class GrepCodebaseIn(ToolInput):
    pattern: str = Field(..., description="Regex to search for across workspace files.")
    glob: str = Field("**/*", description="Glob limiting which files are searched.")
    limit: int = Field(200, ge=1, le=2000)


class GrepHit(ToolOutput):
    file: str
    line: int
    text: str


class GrepCodebaseOut(ToolOutput):
    pattern: str
    hits: list[GrepHit]
    truncated: bool


@tool(
    namespace="research",
    name="grep_codebase",
    description="Regex-search files in the workspace, returning file/line/text hits.",
    Input=GrepCodebaseIn,
    Output=GrepCodebaseOut,
    side_effecting=False,
)
async def grep_codebase(inp: GrepCodebaseIn, ctx: ToolContext) -> GrepCodebaseOut:
    rx = re.compile(inp.pattern)
    hits: list[GrepHit] = []
    for path in sorted(ctx.workspace.root.glob(inp.glob)):
        if not path.is_file():
            continue
        try:
            for i, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
                if rx.search(line):
                    hits.append(
                        GrepHit(file=ctx.workspace.relpath(path), line=i, text=line[:300])
                    )
                    if len(hits) >= inp.limit:
                        return GrepCodebaseOut(pattern=inp.pattern, hits=hits, truncated=True)
        except (UnicodeDecodeError, OSError):
            continue
    return GrepCodebaseOut(pattern=inp.pattern, hits=hits, truncated=False)


# --------------------------------------------------------------------------- find_references


class FindReferencesIn(ToolInput):
    symbol: str = Field(..., description="Identifier to find references to.")
    glob: str = Field("**/*.py", description="Files to search.")


class FindReferencesOut(ToolOutput):
    symbol: str
    files: list[str]
    count: int


@tool(
    namespace="research",
    name="find_references",
    description="Find files that reference a symbol (word-boundary match).",
    Input=FindReferencesIn,
    Output=FindReferencesOut,
    side_effecting=False,
)
async def find_references(inp: FindReferencesIn, ctx: ToolContext) -> FindReferencesOut:
    rx = re.compile(rf"\b{re.escape(inp.symbol)}\b")
    files: list[str] = []
    count = 0
    for path in sorted(ctx.workspace.root.glob(inp.glob)):
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except (UnicodeDecodeError, OSError):
            continue
        matches = len(rx.findall(text))
        if matches:
            files.append(ctx.workspace.relpath(path))
            count += matches
    return FindReferencesOut(symbol=inp.symbol, files=files, count=count)


# --------------------------------------------------------------------------- summarize_file


class SummarizeFileIn(ToolInput):
    path: str
    max_lines: int = Field(40, ge=1, le=400)


class SummarizeFileOut(ToolOutput):
    path: str
    line_count: int
    head: str
    definitions: list[str]


@tool(
    namespace="research",
    name="summarize_file",
    description="Summarize a source file: line count, head, and top-level defs/classes.",
    Input=SummarizeFileIn,
    Output=SummarizeFileOut,
    side_effecting=False,
)
async def summarize_file(inp: SummarizeFileIn, ctx: ToolContext) -> SummarizeFileOut:
    path = ctx.workspace.resolve(inp.path)
    text = path.read_text(errors="replace") if path.is_file() else ""
    lines = text.splitlines()
    defs = [
        ln.strip()
        for ln in lines
        if ln.lstrip().startswith(("def ", "class ", "async def "))
    ]
    return SummarizeFileOut(
        path=inp.path,
        line_count=len(lines),
        head="\n".join(lines[: inp.max_lines]),
        definitions=defs[:100],
    )


# --------------------------------------------------------------------------- locate_entrypoints


class LocateEntrypointsIn(ToolInput):
    pass


class LocateEntrypointsOut(ToolOutput):
    entrypoints: list[str]


@tool(
    namespace="research",
    name="locate_entrypoints",
    description="Heuristically locate likely entrypoints (main, app, __main__, manage).",
    Input=LocateEntrypointsIn,
    Output=LocateEntrypointsOut,
    side_effecting=False,
)
async def locate_entrypoints(inp: LocateEntrypointsIn, ctx: ToolContext) -> LocateEntrypointsOut:
    needles = ("if __name__", "FastAPI(", "app =", "def main(", "create_app")
    found: list[str] = []
    for path in sorted(ctx.workspace.root.glob("**/*.py")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except (UnicodeDecodeError, OSError):
            continue
        if any(n in text for n in needles):
            found.append(ctx.workspace.relpath(path))
    return LocateEntrypointsOut(entrypoints=found)


# --------------------------------------------------------------------------- build_dependency_graph


class DependencyGraphIn(ToolInput):
    glob: str = Field("**/*.py", description="Files to analyze for imports.")


class DependencyGraphOut(ToolOutput):
    edges: dict[str, list[str]]


@tool(
    namespace="research",
    name="build_dependency_graph",
    description="Build a simple import-dependency map of workspace Python files.",
    Input=DependencyGraphIn,
    Output=DependencyGraphOut,
    side_effecting=False,
)
async def build_dependency_graph(inp: DependencyGraphIn, ctx: ToolContext) -> DependencyGraphOut:
    import_rx = re.compile(r"^\s*(?:from|import)\s+([\w\.]+)", re.MULTILINE)
    edges: dict[str, list[str]] = {}
    for path in sorted(ctx.workspace.root.glob(inp.glob)):
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except (UnicodeDecodeError, OSError):
            continue
        rel = ctx.workspace.relpath(path)
        edges[rel] = sorted(set(import_rx.findall(text)))
    return DependencyGraphOut(edges=edges)


# --------------------------------------------------------------------------- read_docs


class ReadDocsIn(ToolInput):
    name: str = Field("README", description="Doc file stem to find (case-insensitive).")


class ReadDocsOut(ToolOutput):
    path: str | None
    content: str


@tool(
    namespace="research",
    name="read_docs",
    description="Find and read a local docs/README file by name.",
    Input=ReadDocsIn,
    Output=ReadDocsOut,
    side_effecting=False,
)
async def read_docs(inp: ReadDocsIn, ctx: ToolContext) -> ReadDocsOut:
    candidates = list(ctx.workspace.root.glob(f"**/{inp.name}*"))
    for path in candidates:
        if path.is_file():
            return ReadDocsOut(
                path=ctx.workspace.relpath(path),
                content=path.read_text(errors="replace")[:8000],
            )
    return ReadDocsOut(path=None, content="")


# --------------------------------------------------------------------------- web_search


class WebSearchIn(ToolInput):
    query: str
    max_results: int = Field(5, ge=1, le=20)


class WebSearchResult(ToolOutput):
    title: str
    url: str
    snippet: str


class WebSearchOut(ToolOutput):
    query: str
    available: bool
    results: list[WebSearchResult]


@tool(
    namespace="research",
    name="web_search",
    description="Search the web for documentation/examples (rate-limited; offline-safe).",
    Input=WebSearchIn,
    Output=WebSearchOut,
    dependency_class="web",
    side_effecting=False,
)
async def web_search(inp: WebSearchIn, ctx: ToolContext) -> WebSearchOut:
    # Offline-safe: real deployments wire a search backend here. Returning a structured
    # "unavailable" result keeps deterministic runs green without network access.
    return WebSearchOut(query=inp.query, available=False, results=[])


# --------------------------------------------------------------------------- web_fetch


class WebFetchIn(ToolInput):
    url: str
    timeout: float = Field(15.0, ge=1, le=60)


class WebFetchOut(ToolOutput):
    url: str
    available: bool
    status: int
    content: str


@tool(
    namespace="research",
    name="web_fetch",
    description="Fetch a URL's text content (rate-limited; offline-safe).",
    Input=WebFetchIn,
    Output=WebFetchOut,
    dependency_class="web",
    side_effecting=False,
)
async def web_fetch(inp: WebFetchIn, ctx: ToolContext) -> WebFetchOut:
    try:
        import httpx

        async with httpx.AsyncClient(timeout=inp.timeout) as client:
            resp = await client.get(inp.url)
            return WebFetchOut(
                url=inp.url,
                available=True,
                status=resp.status_code,
                content=resp.text[:8000],
            )
    except Exception:  # noqa: BLE001 - offline-safe degradation
        return WebFetchOut(url=inp.url, available=False, status=0, content="")
