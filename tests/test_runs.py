"""Tests for /runs endpoints with API key security."""

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import Settings
from argus.db.models import ReviewRun, RunStatus
from argus.main import create_app
from tests.conftest import FakeQueue

AUTH_HEADER = {"X-API-Key": "test_api_key_valid"}


@pytest.mark.asyncio
async def test_runs_list_and_detail(
    client: AsyncClient,
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Test GET /runs and GET /runs/{id} with valid API key."""
    _, sessionmaker = test_db

    # Seed 3 review runs
    async with sessionmaker() as session:
        r1 = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=1,
            head_sha="11" * 20,
            status=RunStatus.COMPLETED,
        )
        r2 = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=2,
            head_sha="22" * 20,
            status=RunStatus.RUNNING,
        )
        r3 = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=3,
            head_sha="33" * 20,
            status=RunStatus.QUEUED,
        )
        session.add_all([r1, r2, r3])
        await session.commit()
        await session.refresh(r1)
        await session.refresh(r2)
        await session.refresh(r3)

    # List runs: should return latest first (r3, r2, r1)
    resp = await client.get("/runs?limit=10", headers=AUTH_HEADER)
    assert resp.status_code == 200
    runs = resp.json()
    assert len(runs) == 3
    assert runs[0]["id"] == r3.id
    assert runs[1]["id"] == r2.id
    assert runs[2]["id"] == r1.id

    # Test limit clamping / pagination
    resp_limit = await client.get("/runs?limit=2", headers=AUTH_HEADER)
    assert resp_limit.status_code == 200
    assert len(resp_limit.json()) == 2

    # Test GET /runs/{id} success
    resp_detail = await client.get(f"/runs/{r2.id}", headers=AUTH_HEADER)
    assert resp_detail.status_code == 200
    detail = resp_detail.json()
    assert detail["id"] == r2.id
    assert detail["status"] == RunStatus.RUNNING
    assert detail["pr_number"] == 2
    assert detail["head_sha"] == "22" * 20

    # Test GET /runs/{id} 404 for missing run
    resp_missing = await client.get("/runs/999999", headers=AUTH_HEADER)
    assert resp_missing.status_code == 404
    assert resp_missing.json()["detail"] == "Run not found"


@pytest.mark.asyncio
async def test_runs_limit_validation(client: AsyncClient) -> None:
    """Limit must be between 1 and 100."""
    resp_low = await client.get("/runs?limit=0", headers=AUTH_HEADER)
    assert resp_low.status_code == 422

    resp_high = await client.get("/runs?limit=101", headers=AUTH_HEADER)
    assert resp_high.status_code == 422


@pytest.mark.asyncio
async def test_runs_api_key_missing(client: AsyncClient) -> None:
    """Missing X-API-Key header returns 401."""
    resp = await client.get("/runs")
    assert resp.status_code == 401
    assert "Invalid or missing API key" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_runs_api_key_wrong(client: AsyncClient) -> None:
    """Wrong X-API-Key header returns 401."""
    resp = await client.get("/runs", headers={"X-API-Key": "wrong_key_value"})
    assert resp.status_code == 401
    assert "Invalid or missing API key" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_runs_api_key_correct(client: AsyncClient) -> None:
    """Correct X-API-Key returns 200."""
    resp = await client.get("/runs", headers={"X-API-Key": "test_api_key_valid"})
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_runs_api_key_empty_configured_fails_closed(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    fake_queue: FakeQueue,
) -> None:
    """When api_key is empty/unset on server, reject every request with 401."""
    engine, sessionmaker = test_db
    empty_key_settings = Settings(
        env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        api_key="",
    )
    app = create_app(
        settings=empty_key_settings,
        queue=fake_queue,
        engine=engine,
        sessionmaker=sessionmaker,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Even with header provided or empty
        resp1 = await client.get("/runs", headers={"X-API-Key": "any_key"})
        assert resp1.status_code == 401
        assert "API key authentication required" in resp1.json()["detail"]

        resp2 = await client.get("/runs")
        assert resp2.status_code == 401
