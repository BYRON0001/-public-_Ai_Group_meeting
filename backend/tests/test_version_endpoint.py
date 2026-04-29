from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_version_endpoint_returns_code_identifier() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/api/version")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data.get("service"), str) and data["service"]
    assert isinstance(data.get("version"), str) and data["version"]
    assert isinstance(data.get("code_identifier"), str) and len(data["code_identifier"]) == 12
    assert isinstance(data.get("started_at"), str) and data["started_at"].endswith("Z")
