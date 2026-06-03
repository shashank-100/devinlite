"""LLM abstraction: a provider-agnostic client protocol with real + scripted impls."""

from .base import LLMClient, LLMResponse, Message, ToolCall
from .scripted_client import ScriptedLLMClient, ScriptedTurn

__all__ = [
    "LLMClient",
    "LLMResponse",
    "Message",
    "ScriptedLLMClient",
    "ScriptedTurn",
    "ToolCall",
]
