"""Adversarial honesty-of-output tests: summaries must not falsely claim 'no issues'."""

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.db.models import ReviewRun, RunStatus
from argus.github.client import GitHubClient
from argus.indexing.embeddings import FakeEmbedder
from argus.queue.worker import review_pull_request
from argus.review.llm import FakeGroqClient
from tests.adversarial.conftest import RecordingGitHubClient


@pytest.mark.asyncio
async def test_honesty_failed_file_does_not_say_no_bugs(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """When LLM fails to review a file, summary must NOT claim 'No bugs or security issues detected.'"""
    _, sessionmaker = adv_pg_db
    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/honesty-fail",
            pr_number=30,
            head_sha="1" * 40,
            installation_id=10,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        run_id = run.id

    gh = RecordingGitHubClient()
    await review_pull_request(
        {
            "job_try": 1,
            "session_factory": sessionmaker,
            "github_client": gh,
            "embedder": FakeEmbedder(),
            "llm": FakeGroqClient(responses=["bad json", "still bad json"]),
        },
        run_id,
    )
    assert len(gh.posted_reviews) == 1
    summary = gh.posted_reviews[0]["summary"]
    assert "No bugs or security issues detected" not in summary, (
        f"Summary falsely says no bugs despite failed file: {summary!r}"
    )


@pytest.mark.asyncio
async def test_honesty_skipped_files_are_disclosed_in_summary(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """When oversized/binary/lock files are skipped, summary should disclose skipped files."""
    _, sessionmaker = adv_pg_db
    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/honesty-skip",
            pr_number=31,
            head_sha="2" * 40,
            installation_id=10,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        run_id = run.id

    gh = RecordingGitHubClient(
        files=[
            {"filename": "app/ok.py", "status": "modified", "patch": "@@ -1 +1 @@\n+x = 1"},
            {"filename": "app/huge.py", "status": "modified", "patch": "+" + ("a" * 25_000)},
            {"filename": "assets/logo.png", "status": "added", "patch": None},
            {"filename": "poetry.lock", "status": "modified", "patch": "@@ -1 +1 @@\n+v=1"},
        ]
    )
    await review_pull_request(
        {
            "job_try": 1,
            "session_factory": sessionmaker,
            "github_client": gh,
            "embedder": FakeEmbedder(),
            "llm": FakeGroqClient(default_response='{"comments": []}'),
        },
        run_id,
    )
    assert len(gh.posted_reviews) == 1
    summary = gh.posted_reviews[0]["summary"]
    assert "skip" in summary.lower() or "huge.py" in summary, (
        f"Summary does not mention skipped files (3 of 4 skipped!): {summary!r}"
    )
