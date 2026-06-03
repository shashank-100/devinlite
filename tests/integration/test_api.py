"""Smoke tests for the HTTP surface."""

from __future__ import annotations

from fastapi.testclient import TestClient

from forgeagent import __version__
from forgeagent.api.app import create_app


def test_health() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_version() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/version")
    assert resp.status_code == 200
    body = resp.json()
    assert body["version"] == __version__
    assert "model" in body
    assert body["llm"] in {"scripted", "litellm"}
