"""Application configuration.

Settings are read from the environment (and an optional ``.env`` file) via
``pydantic-settings``. A single :class:`Settings` instance is constructed lazily
through :func:`get_settings` so the rest of the codebase depends on configuration
through one typed surface rather than scattered ``os.getenv`` calls.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings, populated from ``FORGE_*`` environment vars."""

    model_config = SettingsConfigDict(
        env_prefix="FORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM driver ---
    llm: Literal["scripted", "litellm"] = "scripted"
    model: str = "anthropic/claude-sonnet-4-6"
    summarizer_model: str = "anthropic/claude-haiku-4-5-20251001"

    # --- Token budget / context management ---
    model_token_limit: int = 200_000
    reserve_output_tokens: int = 8_000
    soft_ratio: float = 0.70
    recent_window: int = 6

    # --- Execution limits ---
    max_iters: int = 60
    workspaces_dir: str = "./workspaces"
    runs_dir: str = "./runs"

    # --- Rate limiting (requests per second per dependency class) ---
    rl_web_per_sec: float = 5.0
    rl_terminal_per_sec: float = 4.0
    rl_llm_per_sec: float = 8.0

    # --- Observability ---
    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4318"
    log_json: bool = True
    log_level: str = "INFO"

    # The Anthropic key is read without the FORGE_ prefix for convenience.
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""

    return Settings()
