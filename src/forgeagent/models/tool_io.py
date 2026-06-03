"""Shared base models for tool inputs and outputs.

Tool ``Input``/``Output`` models subclass these so the whole catalog shares a single
schema convention: ``extra="forbid"`` (which becomes ``additionalProperties: false``
in JSON schema — required by Anthropic native tool-use) and predictable serialization.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ToolInput(BaseModel):
    """Base class for all tool input models."""

    model_config = ConfigDict(extra="forbid")


class ToolOutput(BaseModel):
    """Base class for all tool output models."""

    model_config = ConfigDict(extra="forbid")
