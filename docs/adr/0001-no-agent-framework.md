# ADR 0001: Hand-write the orchestration layer (no CrewAI/AutoGen/LangChain)

## Status
Accepted.

## Context
The agent needs a tool registry, an LLM loop, subagent orchestration, and explicit
context management. Off-the-shelf frameworks (CrewAI, AutoGen, LangChain agents) provide
much of this out of the box.

## Decision
Implement the orchestration layer by hand. Use LiteLLM only for *model abstraction*, not
for agent control flow.

## Consequences
**Positive**
- The context-management strategy (the hardest requirement) is expressed directly in our
  code (`ContextManager`), where we control compaction triggers, the tier boundaries, and
  the tool_use/tool_result pairing invariant. Frameworks hide this behind their own memory
  abstractions, which we'd have to fight to satisfy the brief.
- Subagent isolation is enforced by *construction* (scoped registry view, fresh state,
  no spawn capability) and is directly testable, rather than relying on a framework's
  notion of an "agent."
- No dependency on a fast-moving framework's breaking changes.

**Negative**
- More code to write and maintain (the loop, the registry, the subagent runner).
- We re-implement conveniences frameworks give for free (e.g. tool-call parsing) — though
  LiteLLM covers the provider-normalization part.

## Alternative considered
Use LangChain's `AgentExecutor` + tools. Rejected: it would make the context-management
and isolation requirements harder to satisfy *and* harder to demonstrate, because the
behavior we're graded on would live inside the framework rather than in our code.
