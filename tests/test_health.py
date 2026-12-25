"""Tests for GET /health endpoint."""

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import Settings
from argus.main import create_app
from tests.conftest import FakeQueue


@pytest.mark.asyncio
async def test_health_ok(client: AsyncClient) -> None:
    """GET /health returns 200 and connected status when database is reachable."""
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "database": "connected"}


@pytest.mark.asyncio
async def test_health_database_failure(
    test_settings: Settings,
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    fake_queue: FakeQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health returns 503 if database connection fails."""
    engine, sessionmaker = test_db
    app = create_app(
        settings=test_settings,
        queue=fake_queue,
        engine=engine,
        sessionmaker=sessionmaker,
    )

    async def broken_execute(*args, **kwargs):
        raise ConnectionError("Database disconnected")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        with monkeypatch.context() as m:
            m.setattr(AsyncSession, "execute", broken_execute)
            resp = await client.get("/health")
            assert resp.status_code == 503
            data = resp.json()
            assert data["status"] == "error"
            assert data["database"] == "unreachable"
