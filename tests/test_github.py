"""Unit tests for GitHub App authentication, API client, diff parsing, and worker review logic."""

from datetime import datetime, timedelta, timezone
import json
from typing import Any
from unittest.mock import AsyncMock
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import httpx
import pytest
from arq.worker import Retry
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.db.models import ReviewRun, RunStatus
from argus.github.auth import GitHubAuth
from argus.github.client import GitHubClient
from argus.github.diff import (
    filter_reviewable_files,
    is_reviewable_file,
    parse_diff_commentable_lines,
)
from argus.github.errors import PermanentGitHubError, RetryableGitHubError
from argus.indexing.embeddings import FakeEmbedder
from argus.queue.worker import review_pull_request
from argus.review.llm import FakeGroqClient


@pytest.fixture(scope="session")
def test_rsa_key_pem() -> str:
    """Generate in-memory RSA private key PEM for unit testing GitHub App JWTs."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")


# ---------------------------------------------------------------------------
# 1. Diff Line Parsing Tests
# ---------------------------------------------------------------------------


def test_diff_line_parsing_single_and_multi_hunk() -> None:
    """Test unified diff parser correctly identifies new-file commentable line numbers."""
    # Multi-hunk diff patch
    patch = """@@ -1,4 +1,5 @@
 context 1
-deleted 2
+added 2
+added 3
 context 4
@@ -10,3 +11,4 @@
 context 11
-deleted 12
+added 12
+added 13
 context 14"""

    lines = parse_diff_commentable_lines(patch)
    # Hunk 1:
    # new_line starts at 1
    # line 1 (context) -> 1
    # -deleted 2 (skip)
    # +added 2 -> 2
    # +added 3 -> 3
    # context 4 -> 4
    # Hunk 2:
    # new_line starts at 11
    # context 11 -> 11
    # -deleted 12 (skip)
    # +added 12 -> 12
    # +added 13 -> 13
    # context 14 -> 14
    expected = {1, 2, 3, 4, 11, 12, 13, 14}
    assert lines == expected


def test_diff_line_parsing_empty_and_no_hunks() -> None:
    """Empty patch or patch with no hunks returns empty set."""
    assert parse_diff_commentable_lines("") == set()
    assert parse_diff_commentable_lines("Binary files differ") == set()


# ---------------------------------------------------------------------------
# 2. Skipped Files Tests
# ---------------------------------------------------------------------------


def test_diff_skipped_files() -> None:
    """Verify that lock files, minified files, removed files, and large files are skipped."""
    files = [
        # Reviewable python source file
        {"filename": "argus/utils.py", "status": "modified", "patch": "@@ -1 +1 @@\n+foo"},
        # Removed file -> skip
        {"filename": "argus/old.py", "status": "removed", "patch": "@@ -1 +0,0 @@\n-bar"},
        # Binary file without patch -> skip
        {"filename": "logo.png", "status": "added", "patch": None},
        # Lock files -> skip
        {"filename": "package-lock.json", "status": "modified", "patch": "@@ -1 +1 @@\n+{}"},
        {"filename": "poetry.lock", "status": "modified", "patch": "@@ -1 +1 @@\n+version=1"},
        {"filename": "nested/dir/Cargo.lock", "status": "modified", "patch": "@@ -1 +1 @@\n+foo"},
        # Minified / bundled assets -> skip
        {"filename": "static/app.min.js", "status": "modified", "patch": "@@ -1 +1 @@\n+minified"},
        {"filename": "static/styles.bundle.css", "status": "modified", "patch": "@@ -1 +1 @@\n+css"},
        # Oversized patch -> skip
        {
            "filename": "huge.txt",
            "status": "modified",
            "patch": "+" + ("x" * 25000),
        },
    ]

    filtered = filter_reviewable_files(files, max_patch_size=20000)
    assert len(filtered) == 1
    assert filtered[0]["filename"] == "argus/utils.py"


# ---------------------------------------------------------------------------
# 3. Token Caching & Expiry Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_token_caching_and_expiry(test_rsa_key_pem: str) -> None:
    """Verify installation token is cached and refreshed before expiry."""
    request_count = 0

    def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        now = datetime.now(timezone.utc)
        # Returns token expiring in 60 minutes
        expires = (now + timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        return httpx.Response(
            201,
            json={"token": f"ghs_token_{request_count}", "expires_at": expires},
        )

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        auth = GitHubAuth(
            app_id="12345",
            private_key_pem=test_rsa_key_pem,
            client=client,
        )

        # 1. First fetch -> makes network call
        token1 = await auth.get_installation_token(1001)
        assert token1 == "ghs_token_1"
        assert request_count == 1

        # 2. Second fetch within validity window -> served from cache
        token2 = await auth.get_installation_token(1001)
        assert token2 == "ghs_token_1"
        assert request_count == 1

        # 3. Simulate cache close to expiry (within 5 min buffer)
        almost_expired = datetime.now(timezone.utc) + timedelta(minutes=4)
        auth._token_cache[1001] = ("ghs_token_1", almost_expired)

        # Token should refresh
        token3 = await auth.get_installation_token(1001)
        assert token3 == "ghs_token_2"
        assert request_count == 2


# ---------------------------------------------------------------------------
# 4. Review 422 Fallback Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_review_422_fallback() -> None:
    """When GitHub rejects inline comments with 422, client retries with summary only."""
    post_calls = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "/reviews" in request.url.path:
            post_calls.append(request.read())
            # First call with comments rejects with 422
            if len(post_calls) == 1:
                return httpx.Response(422, json={"message": "Unprocessable Entity (line comment outside diff)"})
            # Second call (fallback with summary only) succeeds
            return httpx.Response(200, json={"id": 8888, "state": "COMMENTED"})
        return httpx.Response(404)

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport, base_url="https://api.github.com") as mock_client:
        client = GitHubClient(token="ghs_test", client=mock_client)

        comments = [{"path": "main.py", "line": 999, "body": "Invalid line"}]
        result = await client.post_review(
            repo="octocat/Hello-World",
            pr_number=5,
            commit_sha="a" * 40,
            summary="Review summary",
            comments=comments,
        )

        assert len(post_calls) == 2
        assert result["id"] == 8888


# ---------------------------------------------------------------------------
# 5. Error Classification Tests (Retryable vs Permanent)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_github_errors_retryable_vs_permanent() -> None:
    """Verify 429/5xx/secondary rate limits raise RetryableGitHubError, while 401/404 raise PermanentGitHubError."""
    # 1. 429 Too Many Requests -> Retryable
    resp_429 = httpx.Response(429, headers={"Retry-After": "12"}, text="Too Many Requests")
    client = GitHubClient(token="ghs_test")
    with pytest.raises(RetryableGitHubError) as exc429:
        client._check_response(resp_429)
    assert exc429.value.retry_after == 12

    # 2. 503 Server Error -> Retryable
    resp_503 = httpx.Response(503, text="Service Unavailable")
    with pytest.raises(RetryableGitHubError):
        client._check_response(resp_503)

    # 3. 403 Secondary Rate Limit -> Retryable
    resp_403_sec = httpx.Response(403, text="You have exceeded a secondary rate limit.")
    with pytest.raises(RetryableGitHubError):
        client._check_response(resp_403_sec)

    # 4. 403 Forbidden (Standard permission error) -> Permanent
    resp_403_perm = httpx.Response(403, text="Resource not accessible by integration")
    with pytest.raises(PermanentGitHubError):
        client._check_response(resp_403_perm)

    # 5. 401 Unauthorized -> Permanent
    resp_401 = httpx.Response(401, text="Bad credentials")
    with pytest.raises(PermanentGitHubError):
        client._check_response(resp_401)

    # 6. 404 Not Found -> Permanent
    resp_404 = httpx.Response(404, text="Not Found")
    with pytest.raises(PermanentGitHubError):
        client._check_response(resp_404)


# ---------------------------------------------------------------------------
# 6. Worker Lifecycle with GitHub Mock Tests
# ---------------------------------------------------------------------------


class FakeGitHubClient:
    """Fake GitHub client simulating PR queries and review submissions."""

    def __init__(
        self,
        draft: bool = False,
        files: list[dict[str, Any]] | None = None,
        review_error: Exception | None = None,
    ) -> None:
        self.draft = draft
        self.files = files if files is not None else [
            {"filename": "app/main.py", "status": "modified", "patch": "@@ -1 +1 @@\n+print('hello')"}
        ]
        self.review_error = review_error
        self.posted_reviews: list[dict[str, Any]] = []

    async def get_pull_request(self, repo: str, pr_number: int) -> dict[str, Any]:
        return {"draft": self.draft, "title": "Test PR", "head_sha": "a" * 40}

    async def get_pull_request_files(self, repo: str, pr_number: int) -> list[dict[str, Any]]:
        return self.files

    async def download_repo_archive(self, repo: str, ref: str) -> bytes:
        return b""

    async def post_review(
        self,
        repo: str,
        pr_number: int,
        commit_sha: str,
        summary: str,
        comments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.review_error:
            raise self.review_error
        review_obj = {"id": 123456, "body": summary, "state": "COMMENTED"}
        self.posted_reviews.append(review_obj)
        return review_obj


@pytest.mark.asyncio
async def test_worker_draft_pr_skipped(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Draft pull request is marked completed without posting any review."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=201,
            head_sha="aa" * 20,
            status=RunStatus.QUEUED,
            installation_id=555,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    fake_client = FakeGitHubClient(draft=True)
    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
        "github_client": fake_client,
        "embedder": FakeEmbedder(),
    }

    await review_pull_request(ctx, run_id)

    async with sessionmaker() as session:
        completed_run = await session.get(ReviewRun, run_id)
        assert completed_run is not None
        assert completed_run.status == RunStatus.COMPLETED
        assert completed_run.github_review_id is None
        assert len(fake_client.posted_reviews) == 0


@pytest.mark.asyncio
async def test_worker_no_reviewable_files_skipped(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """PR with only lock files or removed files is completed without posting review."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=202,
            head_sha="bb" * 20,
            status=RunStatus.QUEUED,
            installation_id=555,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    # Only lock files changed
    files = [{"filename": "poetry.lock", "status": "modified", "patch": "@@ -1 +1 @@\n+foo"}]
    fake_client = FakeGitHubClient(draft=False, files=files)
    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
        "github_client": fake_client,
        "embedder": FakeEmbedder(),
    }

    await review_pull_request(ctx, run_id)

    async with sessionmaker() as session:
        completed_run = await session.get(ReviewRun, run_id)
        assert completed_run is not None
        assert completed_run.status == RunStatus.COMPLETED
        assert completed_run.github_review_id is None
        assert len(fake_client.posted_reviews) == 0


@pytest.mark.asyncio
async def test_worker_posts_placeholder_and_saves_review_id(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Standard PR posts placeholder review and stores github_review_id in database."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=203,
            head_sha="cc" * 20,
            status=RunStatus.QUEUED,
            installation_id=555,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    fake_client = FakeGitHubClient(draft=False)
    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
        "github_client": fake_client,
        "embedder": FakeEmbedder(),
        "llm": FakeGroqClient(),
    }

    await review_pull_request(ctx, run_id)

    async with sessionmaker() as session:
        completed_run = await session.get(ReviewRun, run_id)
        assert completed_run is not None
        assert completed_run.status == RunStatus.COMPLETED
        assert completed_run.github_review_id == 123456
        assert len(fake_client.posted_reviews) == 1
        assert "Argus analyzed 1 file(s)" in fake_client.posted_reviews[0]["body"]


@pytest.mark.asyncio
async def test_worker_no_duplicate_post_on_retry(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """If github_review_id is already set when worker starts, skip posting."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=204,
            head_sha="dd" * 20,
            status=RunStatus.QUEUED,
            installation_id=555,
            github_review_id=999999,  # Already posted
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    fake_client = FakeGitHubClient(draft=False)
    ctx = {
        "job_try": 2,
        "session_factory": sessionmaker,
        "github_client": fake_client,
    }

    await review_pull_request(ctx, run_id)

    assert len(fake_client.posted_reviews) == 0


@pytest.mark.asyncio
async def test_worker_permanent_error_marks_failed_without_retry(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Permanent error (e.g. 404 repo not found) marks run failed immediately and does not retry."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/NonExistent",
            pr_number=404,
            head_sha="ee" * 20,
            status=RunStatus.QUEUED,
            installation_id=555,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    fake_client = FakeGitHubClient(
        review_error=PermanentGitHubError("Repository not found", status_code=404)
    )
    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
        "github_client": fake_client,
        "embedder": FakeEmbedder(),
        "llm": FakeGroqClient(),
    }

    # Should NOT raise Retry
    await review_pull_request(ctx, run_id)

    async with sessionmaker() as session:
        failed_run = await session.get(ReviewRun, run_id)
        assert failed_run is not None
        assert failed_run.status == RunStatus.FAILED
        assert "Repository not found" in failed_run.error


@pytest.mark.asyncio
async def test_worker_review_graph_to_real_github_client(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Real review_diff output flows through real review_pull_request and real GitHubClient."""
    _, sessionmaker = test_db
    repo = "octocat/Hello-World"
    pr_number = 301
    head_sha = "ff" * 20

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name=repo,
            pr_number=pr_number,
            head_sha=head_sha,
            status=RunStatus.QUEUED,
            installation_id=555,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    captured_payloads: list[dict[str, Any]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == f"/repos/{repo}/pulls/{pr_number}":
            return httpx.Response(
                200,
                json={"draft": False, "title": "Fix auth", "head": {"sha": head_sha}},
            )
        if request.method == "GET" and request.url.path == f"/repos/{repo}/pulls/{pr_number}/files":
            return httpx.Response(
                200,
                json=[
                    {
                        "filename": "app/auth.py",
                        "status": "modified",
                        "patch": "@@ -1,2 +1,2 @@\n def auth():\n+    SECRET = 'hardcoded'",
                    }
                ],
            )
        if request.method == "GET" and request.url.path == f"/repos/{repo}/tarball/{head_sha}":
            return httpx.Response(200, content=b"")
        if request.method == "POST" and request.url.path == f"/repos/{repo}/pulls/{pr_number}/reviews":
            captured_payloads.append(json.loads(request.content))
            return httpx.Response(200, json={"id": 777, "state": "COMMENTED"})
        return httpx.Response(404, json={"message": f"Unexpected: {request.method} {request.url}"})

    llm_response = json.dumps({
        "comments": [
            {
                "path": "app/auth.py",
                "line": 2,
                "severity": "high",
                "message": "Avoid hardcoded credentials; load the secret from environment variables.",
            }
        ]
    })

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport, base_url="https://api.github.com") as mock_http:
        real_client = GitHubClient(token="ghs_test", client=mock_http)
        ctx = {
            "job_try": 1,
            "session_factory": sessionmaker,
            "github_client": real_client,
            "embedder": FakeEmbedder(),
            "llm": FakeGroqClient(responses=[llm_response]),
        }
        await review_pull_request(ctx, run_id)

    assert len(captured_payloads) == 1
    payload = captured_payloads[0]
    assert payload["commit_id"] == head_sha
    assert payload["event"] == "COMMENT"
    assert "Argus analyzed 1 file(s) and detected 1 issue(s)" in payload["body"]
    assert payload["comments"] == [
        {
            "path": "app/auth.py",
            "line": 2,
            "side": "RIGHT",
            "body": "Avoid hardcoded credentials; load the secret from environment variables.",
        }
    ]

    async with sessionmaker() as session:
        completed_run = await session.get(ReviewRun, run_id)
        assert completed_run is not None
        assert completed_run.status == RunStatus.COMPLETED
        assert completed_run.github_review_id == 777
        assert completed_run.error is None
        assert completed_run.result is not None
        assert completed_run.result["total_detected"] == 1
        assert completed_run.result["comments"][0]["severity"] == "high"
        assert (
            completed_run.result["comments"][0]["message"]
            == "Avoid hardcoded credentials; load the secret from environment variables."
        )
