"""Tests for arq worker background task: status transitions, retry backoff, and final failure."""

import logging
from arq.worker import Retry
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.db.models import ReviewRun, RunStatus
from argus.github.errors import RetryableGitHubError
from argus.queue.worker import review_pull_request
from argus.review.llm import RetryableGroqError


@pytest.mark.asyncio
async def test_worker_happy_path(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """review_pull_request moves run from queued -> running -> completed."""
    _, sessionmaker = test_db

    # Seed run in queued status
    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=10,
            head_sha="aa" * 20,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
    }

    # Execute worker task
    await review_pull_request(ctx, run_id)

    # Verify run completed
    async with sessionmaker() as session:
        completed_run = await session.get(ReviewRun, run_id)
        assert completed_run is not None
        assert completed_run.status == RunStatus.COMPLETED
        assert completed_run.attempts == 1
        assert completed_run.error is None


@pytest.mark.asyncio
async def test_worker_retry_backoff(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Worker task retries with backoff defer = try^2 * 5 seconds for tries 1 to 4."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=11,
            head_sha="bb" * 20,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    async def simulate_failure(_run_id: int) -> None:
        raise RetryableGitHubError("Simulated GitHub 503", status_code=503)

    for job_try in range(1, 5):
        expected_defer_seconds = (job_try ** 2) * 5
        ctx = {
            "job_try": job_try,
            "session_factory": sessionmaker,
            "review_hook": simulate_failure,
        }

        with pytest.raises(Retry) as exc_info:
            await review_pull_request(ctx, run_id)

        # arq stores defer_score in milliseconds (defer * 1000)
        assert exc_info.value.defer_score == expected_defer_seconds * 1000


@pytest.mark.asyncio
async def test_worker_marks_failed_after_last_try(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """On the 5th (final) attempt, task does not raise Retry and marks run as failed with error."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=12,
            head_sha="cc" * 20,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    async def simulate_failure(_run_id: int) -> None:
        raise RetryableGroqError("Fatal LLM quota exceeded", status_code=429)

    ctx = {
        "job_try": 5,
        "session_factory": sessionmaker,
        "review_hook": simulate_failure,
    }

    # Should not raise Retry
    await review_pull_request(ctx, run_id)

    # Verify run marked failed
    async with sessionmaker() as session:
        failed_run = await session.get(ReviewRun, run_id)
        assert failed_run is not None
        assert failed_run.status == RunStatus.FAILED
        assert failed_run.attempts == 5
        assert "Fatal LLM quota exceeded" in failed_run.error


@pytest.mark.asyncio
async def test_worker_programming_error_not_retried(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Programming errors like KeyError fail immediately without retry and log a traceback."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=13,
            head_sha="dd" * 20,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    async def simulate_key_error(_run_id: int) -> None:
        raise KeyError("body")

    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
        "review_hook": simulate_key_error,
    }

    with caplog.at_level(logging.ERROR, logger="argus.queue.worker"):
        # Should NOT raise Retry
        await review_pull_request(ctx, run_id)

    async with sessionmaker() as session:
        failed_run = await session.get(ReviewRun, run_id)
        assert failed_run is not None
        assert failed_run.status == RunStatus.FAILED
        assert failed_run.attempts == 1
        assert failed_run.error == "KeyError: 'body'"

    assert any(
        record.exc_info is not None and "Unexpected non-retryable failure" in record.message
        for record in caplog.records
    )
