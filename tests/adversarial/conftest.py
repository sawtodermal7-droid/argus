"""Fixtures for isolated adversarial tests against real PostgreSQL and Redis DB 15.

Strictly avoids touching the default `argus` database, Redis DB 0, `.env`, or `secrets/`.
"""

import io
import tarfile
from collections.abc import AsyncGenerator
from typing import Any, Optional
import pytest
import pytest_asyncio
from arq.connections import ArqRedis, RedisSettings, create_pool
from httpx import ASGITransport, AsyncClient
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import Settings
from argus.db.session import create_engine_and_sessionmaker, init_db
from argus.main import create_app

ADV_PG_URL = "postgresql+asyncpg://argus:argus@localhost:5432/argus_adversarial_test"
ADV_REDIS_URL = "redis://localhost:6379/15"


def make_tarball(files: dict[str, bytes], prefix: str = "repo-deadbeef") -> bytes:
    """Build an in-memory gzipped tarball mimicking a GitHub archive."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel_path, content in files.items():
            info = tarfile.TarInfo(name=f"{prefix}/{rel_path}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


@pytest.fixture
def adv_settings() -> Settings:
    """Isolated settings pointing strictly at argus_adversarial_test and Redis DB 15."""
    return Settings(
        _env_file=None,
        env="test",
        database_url=ADV_PG_URL,
        redis_url=ADV_REDIS_URL,
        github_webhook_secret="adv_test_webhook_secret_123",
        github_app_id="999999",
        github_private_key_path="/fake/nonexistent.pem",
        groq_api_key="gsk_fake_adv_key",
        groq_model="openai/gpt-oss-120b",
        groq_requests_per_minute=20,
        groq_tokens_per_minute=6000,
        api_key="adv_test_api_key",
        job_timeout=900,
        log_level="WARNING",
    )


@pytest_asyncio.fixture
async def adv_pg_db() -> AsyncGenerator[
    tuple[AsyncEngine, async_sessionmaker[AsyncSession]], None
]:
    """Real PostgreSQL database (`argus_adversarial_test`), cleaned before and after each test."""
    engine, sessionmaker = create_engine_and_sessionmaker(ADV_PG_URL)
    try:
        await init_db(engine)
        async with engine.begin() as conn:
            await conn.execute(
                text("TRUNCATE TABLE review_runs, webhook_events, code_chunks, indexed_commits RESTART IDENTITY CASCADE;")
            )
    except (OSError, SQLAlchemyError) as exc:
        await engine.dispose()
        pytest.skip(f"PostgreSQL unavailable for adversarial test: {exc}")
    try:
        yield engine, sessionmaker
    finally:
        async with engine.begin() as conn:
            await conn.execute(
                text("TRUNCATE TABLE review_runs, webhook_events, code_chunks, indexed_commits RESTART IDENTITY CASCADE;")
            )
        await engine.dispose()


@pytest_asyncio.fixture
async def adv_redis() -> AsyncGenerator[ArqRedis, None]:
    """Real Redis DB 15 pool (`arq.ArqRedis`), flushed before and after each test."""
    try:
        pool = await create_pool(RedisSettings.from_dsn(ADV_REDIS_URL))
    except (OSError, RedisError) as exc:
        pytest.skip(f"Redis unavailable for adversarial test: {exc}")
    conn_db = pool.connection_pool.connection_kwargs.get("db")
    assert conn_db == 15, f"Refusing to flush non-test Redis DB: {conn_db}"
    await pool.flushdb()
    try:
        yield pool
    finally:
        await pool.flushdb()
        await pool.aclose()


@pytest_asyncio.fixture
async def adv_pg_client(
    adv_settings: Settings,
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    adv_redis: ArqRedis,
) -> AsyncGenerator[AsyncClient, None]:
    """FastAPI test client wired to real Postgres (`argus_adversarial_test`) and real Redis DB 15."""
    engine, sessionmaker = adv_pg_db
    app = create_app(
        settings=adv_settings,
        queue=adv_redis,
        engine=engine,
        sessionmaker=sessionmaker,
    )
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


class RecordingGitHubClient:
    """Fake GitHub client recording all posted reviews and supporting configurable faults."""

    def __init__(
        self,
        *,
        draft: bool = False,
        files: Optional[list[dict[str, Any]]] = None,
        tarball: bytes = b"",
        get_pr_error: Optional[Exception] = None,
        get_files_error: Optional[Exception] = None,
        download_error: Optional[Exception] = None,
        post_review_error: Optional[Exception] = None,
        next_review_id: int = 1000,
    ) -> None:
        self.draft = draft
        self.files = (
            files
            if files is not None
            else [
                {
                    "filename": "app/main.py",
                    "status": "modified",
                    "patch": "@@ -1,1 +1,2 @@\n def f():\n+    return 1",
                }
            ]
        )
        self.tarball = tarball
        self.get_pr_error = get_pr_error
        self.get_files_error = get_files_error
        self.download_error = download_error
        self.post_review_error = post_review_error
        self.next_review_id = next_review_id
        self.posted_reviews: list[dict[str, Any]] = []
        self.post_review_hook: Any = None

    async def get_pull_request(self, repo: str, pr_number: int) -> dict[str, Any]:
        if self.get_pr_error:
            raise self.get_pr_error
        return {"draft": self.draft, "title": "Adv PR", "head_sha": "aa" * 20}

    async def get_pull_request_files(
        self, repo: str, pr_number: int
    ) -> list[dict[str, Any]]:
        if self.get_files_error:
            raise self.get_files_error
        return self.files

    async def download_repo_archive(self, repo: str, ref: str) -> bytes:
        if self.download_error:
            raise self.download_error
        return self.tarball

    async def post_review(
        self,
        repo: str,
        pr_number: int,
        commit_sha: str,
        summary: str,
        comments: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        if self.post_review_hook is not None:
            await self.post_review_hook()
        if self.post_review_error:
            raise self.post_review_error
        self.next_review_id += 1
        review = {
            "id": self.next_review_id,
            "repo": repo,
            "pr_number": pr_number,
            "commit_sha": commit_sha,
            "summary": summary,
            "comments": comments or [],
        }
        self.posted_reviews.append(review)
        return {"id": review["id"], "state": "COMMENTED"}
