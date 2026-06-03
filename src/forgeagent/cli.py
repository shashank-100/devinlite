"""Console entrypoint.

Thin wrapper that runs the FastAPI app under uvicorn. Kept minimal — the real
surface is the HTTP API and the evaluation harness.
"""

from __future__ import annotations

import uvicorn

from forgeagent.config import get_settings


def main() -> None:
    get_settings()  # validate configuration early
    uvicorn.run("forgeagent.api.app:app", host="0.0.0.0", port=8080)


if __name__ == "__main__":  # pragma: no cover
    main()
