"""Adversarial state transition and concurrency tests against real PostgreSQL & Redis DB 15."""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
import pytest
from arq.connections import ArqRedis
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import Settings
from argus.db.models import CodeChunk, IndexedCommit, ReviewRun, RunStatus, WebhookEvent
from argus.indexing.embeddings import FakeEmbedder
from argus.indexing.indexer import index_repo_commit
from argus.queue.worker import review_pull_request, sweep_stale_runs
from argus.review.llm import FakeGroqClient
from tests.adversarial.conftest import RecordingGitHubClient, make_tarball
from tests.conftest import compute_signature


def _headers(secret: str, body: bytes) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": uuid.uuid4().hex,
        "X-Hub-Signature-256": compute_signature(secret, body),
    }


@pytest.mark.asyncio
async def test_draft_pr_then_ready_for_review_same_commit(
    adv_pg_client: AsyncClient,
    adv_settings: Settings,
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """When a draft PR is later marked ready_for_review on the same commit, it must be reviewed."""
    _, sessionmaker = adv_pg_db
    sha = "1" * 40
    repo = "octocat/draft-test"

    # 1. PR opened as draft
    body1 = json.dumps(
        {
            "action": "opened",
            "repository": {"full_name": repo},
            "pull_request": {"number": 5, "head": {"sha": sha}, "draft": True},
            "installation": {"id": 10},
        }
    ).encode()
    r1 = await adv_pg_client.post(
        "/webhooks/github", content=body1, headers=_headers(adv_settings.github_webhook_secret, body1)
    )
    assert r1.status_code == 202
    run_id = r1.json()["run_id"]

    # Worker skips draft and marks run completed with github_review_id=None
    gh = RecordingGitHubClient(draft=True)
    await review_pull_request(
        {
            "job_try": 1,
            "session_factory": sessionmaker,
            "github_client": gh,
            "embedder": FakeEmbedder(),
            "llm": FakeGroqClient(),
        },
        run_id,
    )
    assert len(gh.posted_reviews) == 0

    # 2. Same PR marked ready_for_review on the same commit
    body2 = json.dumps(
        {
            "action": "ready_for_review",
            "repository": {"full_name": repo},
            "pull_request": {"number": 5, "head": {"sha": sha}, "draft": False},
            "installation": {"id": 10},
        }
    ).encode()
    r2 = await adv_pg_client.post(
        "/webhooks/github", content=body2, headers=_headers(adv_settings.github_webhook_secret, body2)
    )
    assert r2.status_code == 202, (
        f"ready_for_review on same commit was skipped as {r2.status_code} {r2.json()}"
    )


@pytest.mark.asyncio
async def test_reopen_after_failed_run_same_commit(
    adv_pg_client: AsyncClient,
    adv_settings: Settings,
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Reopening a PR after a failed run on the same commit should re-run the review."""
    _, sessionmaker = adv_pg_db
    sha = "2" * 40
    repo = "octocat/reopen-test"

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name=repo,
            pr_number=8,
            head_sha=sha,
            installation_id=10,
            status=RunStatus.FAILED,
            error="Previous transient outage",
        )
        session.add(run)
        await session.commit()

    body = json.dumps(
        {
            "action": "reopened",
            "repository": {"full_name": repo},
            "pull_request": {"number": 8, "head": {"sha": sha}},
            "installation": {"id": 10},
        }
    ).encode()
    resp = await adv_pg_client.post(
        "/webhooks/github", content=body, headers=_headers(adv_settings.github_webhook_secret, body)
    )
    assert resp.status_code == 202, (
        f"reopened after failed run returned {resp.status_code} {resp.json()}"
    )


@pytest.mark.asyncio
async def test_crash_between_saving_event_and_saving_run(
    adv_pg_client: AsyncClient,
    adv_settings: Settings,
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """If webhook_events row exists without a review_runs row, retry should still create a run."""
    _, sessionmaker = adv_pg_db
    delivery_id = "crash-delivery-" + uuid.uuid4().hex[:12]
    payload = {
        "action": "opened",
        "repository": {"full_name": "octocat/crash-test"},
        "pull_request": {"number": 9, "head": {"sha": "3" * 40}},
        "installation": {"id": 10},
    }
    async with sessionmaker() as session:
        session.add(
            WebhookEvent(
                delivery_id=delivery_id,
                event_type="pull_request",
                action="opened",
                repo_full_name="octocat/crash-test",
                payload=payload,
            )
        )
        await session.commit()

    body = json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": delivery_id,
        "X-Hub-Signature-256": compute_signature(adv_settings.github_webhook_secret, body),
    }
    resp = await adv_pg_client.post("/webhooks/github", content=body, headers=headers)
    assert resp.status_code == 202, (
        f"Retry after orphan webhook_events row was dropped: {resp.status_code} {resp.json()}"
    )


@pytest.mark.xfail(
    strict=True,
    reason="known limitation: hard crash after post_review before DB commit leaves github_review_id NULL, allowing duplicate review on retry",
)
@pytest.mark.asyncio
async def test_crash_after_posting_review_allows_duplicate_on_retry(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Simulate hard crash (BaseException) right after post_review before DB commit."""
    _, sessionmaker = adv_pg_db
    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/post-crash",
            pr_number=10,
            head_sha="4" * 40,
            installation_id=10,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        run_id = run.id

    gh = RecordingGitHubClient()
    original_post = gh.post_review

    async def post_then_crash(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = await original_post(*args, **kwargs)
        # Simulate SIGKILL / DB connection loss between GitHub accepting review and DB write
        raise SystemExit("simulated hard crash before saving github_review_id")

    gh.post_review = post_then_crash  # type: ignore[method-assign]

    with pytest.raises(SystemExit):
        await review_pull_request(
            {
                "job_try": 1,
                "session_factory": sessionmaker,
                "github_client": gh,
                "embedder": FakeEmbedder(),
                "llm": FakeGroqClient(),
            },
            run_id,
        )

    assert len(gh.posted_reviews) == 1

    # Restore post_review and simulate retry / re-enqueue
    gh.post_review = original_post  # type: ignore[method-assign]
    await review_pull_request(
        {
            "job_try": 2,
            "session_factory": sessionmaker,
            "github_client": gh,
            "embedder": FakeEmbedder(),
            "llm": FakeGroqClient(),
        },
        run_id,
    )
    assert len(gh.posted_reviews) == 1, (
        f"Duplicate review posted after crash-before-persist: {len(gh.posted_reviews)} reviews posted!"
    )


@pytest.mark.asyncio
async def test_concurrent_indexing_same_commit_on_postgres(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Two workers indexing the same commit simultaneously on real Postgres must not fail."""
    _, sessionmaker = adv_pg_db
    tarball = make_tarball(
        {
            "app/a.py": b"def alpha():\n    return 1\n",
            "app/b.py": b"def beta():\n    return 2\n",
        }
    )
    gh = RecordingGitHubClient(tarball=tarball)
    embedder = FakeEmbedder()
    sha = "5" * 40

    async def run_index() -> int:
        async with sessionmaker() as session:
            return await index_repo_commit(
                repo="octocat/race-index",
                commit_sha=sha,
                session=session,
                github_client=gh,  # type: ignore[arg-type]
                embedder=embedder,
            )

    results = await asyncio.gather(run_index(), run_index(), return_exceptions=True)
    errors = [r for r in results if isinstance(r, BaseException)]
    assert not errors, f"Concurrent indexing raised errors on Postgres: {errors!r}"


@pytest.mark.asyncio
async def test_sweeper_racing_slow_worker_on_postgres(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    adv_redis: ArqRedis,
) -> None:
    """Sweeper marking a slow still-running worker 'failed' causes conflicting state transitions."""
    _, sessionmaker = adv_pg_db
    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/sweep-race",
            pr_number=11,
            head_sha="6" * 40,
            installation_id=10,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        run_id = run.id

    entered_post = asyncio.Event()
    release_post = asyncio.Event()
    gh = RecordingGitHubClient()

    async def slow_post() -> None:
        entered_post.set()
        await release_post.wait()

    gh.post_review_hook = slow_post

    worker_task = asyncio.create_task(
        review_pull_request(
            {
                "job_try": 1,
                "session_factory": sessionmaker,
                "github_client": gh,
                "embedder": FakeEmbedder(),
                "llm": FakeGroqClient(),
            },
            run_id,
        )
    )
    await entered_post.wait()

    # Age updated_at past job_timeout so sweeper considers it stuck
    async with sessionmaker() as session:
        r = await session.get(ReviewRun, run_id)
        assert r is not None
        r.updated_at = datetime.now(timezone.utc) - timedelta(seconds=1000)
        await session.commit()

    sweep_res = await sweep_stale_runs(
        {"session_factory": sessionmaker, "redis": adv_redis, "job_timeout": 900}
    )
    release_post.set()
    await worker_task

    assert sweep_res["marked_failed"] == 1
    assert len(gh.posted_reviews) == 1
    async with sessionmaker() as session:
        final = await session.get(ReviewRun, run_id)
        assert final is not None
        assert final.status == RunStatus.COMPLETED
        assert final.github_review_id is not None


@pytest.mark.asyncio
async def test_sweeper_enqueue_failed_when_result_key_exists(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    adv_redis: ArqRedis,
) -> None:
    """enqueue_failed run whose arq:result:<id> already exists should NOT transition to queued."""
    _, sessionmaker = adv_pg_db
    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/enq-fail-result",
            pr_number=12,
            head_sha="7" * 40,
            installation_id=10,
            status=RunStatus.ENQUEUE_FAILED,
            error="Enqueue failure: earlier outage",
        )
        session.add(run)
        await session.commit()
        run_id = run.id

    # Pre-seed stale result key so real Redis arq enqueue_job returns None
    await adv_redis.set(f"arq:result:{run_id}", b"stale")

    await sweep_stale_runs(
        {"session_factory": sessionmaker, "redis": adv_redis, "job_timeout": 900}
    )
    async with sessionmaker() as session:
        updated = await session.get(ReviewRun, run_id)
        assert updated is not None
        assert updated.status != RunStatus.QUEUED, (
            f"Sweeper moved enqueue_failed run to 'queued' even though enqueue_job returned None!"
        )
