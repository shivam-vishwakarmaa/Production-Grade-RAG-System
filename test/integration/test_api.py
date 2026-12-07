import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.integration
def test_health_reuses_singleton_pool():
    """
    Verify /health works repeatedly through the FastAPI lifespan without closing
    the shared asyncpg connection pool after the first request.
    """
    with TestClient(app) as client:
        r1 = client.get("/health")
        r2 = client.get("/health")

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["status"] == "ok"
    assert r2.json()["status"] == "ok"
