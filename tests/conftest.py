"""Shared pytest fixtures, fakes, and test helpers."""

import hashlib
import hmac
from collections.abc import AsyncGenerator
from typing import Any, Optional
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import Settings
from argus.db.models import Base
from argus.db.session import create_engine_and_sessionmaker
from argus.main import create_app


class FakeQueue:
    """In-memory fake queue that mimics arq.ArqRedis for unit tests."""

    def __init__(self, should_fail: bool = False) -> None:
        self.jobs: list[dict[str, Any]] = []
        self.should_fail = should_fail

    async def enqueue_job(
        self,
        function: str,
        *args: Any,
        _job_id: Optional[str] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.should_fail:
            raise RuntimeError("Simulated background queue connection error")

        job = {
            "function": function,
            "args": args,
            "job_id": _job_id,
            "kwargs": kwargs,
        }
        self.jobs.append(job)
        return job

    async def close(self) -> None:
        pass


def compute_signature(secret: str, raw_body: bytes) -> str:
    """Helper to compute valid GitHub webhook X-Hub-Signature-256 header."""
    mac = hmac.new(
        secret.encode("utf-8"),
        msg=raw_body,
        digestmod=hashlib.sha256,
    )
    return f"sha256={mac.hexdigest()}"


@pytest.fixture
def test_settings() -> Settings:
    """Isolated test settings with in-memory SQLite and fake credentials."""
    return Settings(
        env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379",
        github_webhook_secret="test_webhook_secret_key_123",
        github_app_id="123456",
        github_private_key_path="/fake/key.pem",
        groq_api_key="gsk_fake_groq_key",
        api_key="test_api_key_valid",
        log_level="DEBUG",
    )


@pytest_asyncio.fixture
async def test_db(
    test_settings: Settings,
) -> AsyncGenerator[
    tuple[AsyncEngine, async_sessionmaker[AsyncSession]], None
]:
    """Provide an in-memory SQLite database engine and sessionmaker."""
    engine, sessionmaker = create_engine_and_sessionmaker(test_settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine, sessionmaker

    await engine.dispose()


@pytest.fixture
def fake_queue() -> FakeQueue:
    """Fresh in-memory fake queue instance."""
    return FakeQueue()


@pytest_asyncio.fixture
async def client(
    test_settings: Settings,
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    fake_queue: FakeQueue,
) -> AsyncGenerator[AsyncClient, None]:
    """HTTP client wired to FastAPI app with SQLite and fake queue."""
    engine, sessionmaker = test_db
    app = create_app(
        settings=test_settings,
        queue=fake_queue,
        engine=engine,
        sessionmaker=sessionmaker,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac
