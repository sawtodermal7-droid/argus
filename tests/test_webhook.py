"""Tests for GitHub webhook verification, payload handling, and 3-layer idempotency."""

import json
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import Settings, get_settings
from argus.db.models import ReviewRun, RunStatus, WebhookEvent
from argus.github.webhook import verify_github_signature
from argus.main import create_app
from tests.conftest import FakeQueue, compute_signature


def make_pr_payload(
    repo: str = "octocat/Hello-World",
    pr_number: int = 42,
    head_sha: str = "a" * 40,
    action: str = "opened",
) -> dict:
    """Helper to generate a valid pull_request webhook payload."""
    return {
        "action": action,
        "repository": {"full_name": repo},
        "pull_request": {
            "number": pr_number,
            "head": {"sha": head_sha},
        },
        "installation": {"id": 12345},
    }


@pytest.mark.asyncio
async def test_signature_valid(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Valid signature should be accepted."""
    payload = json.dumps(make_pr_payload()).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)

    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-valid-001",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 202
    data = response.json()
    assert data["status"] == "queued"
    assert "run_id" in data


@pytest.mark.asyncio
async def test_signature_wrong_secret(client: AsyncClient) -> None:
    """Signature computed with the wrong secret should return 401."""
    payload = json.dumps(make_pr_payload()).encode("utf-8")
    sig = compute_signature("wrong_secret_key", payload)

    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-wrong-sec",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 401
    assert "Invalid webhook signature" in response.json()["detail"]


@pytest.mark.asyncio
async def test_signature_tampered_body(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Tampering with body after signature computation should return 401."""
    original = json.dumps(make_pr_payload()).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, original)
    tampered = original + b" "

    response = await client.post(
        "/webhooks/github",
        content=tampered,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-tampered",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_signature_missing_header(client: AsyncClient) -> None:
    """Missing X-Hub-Signature-256 header should return 401."""
    payload = json.dumps(make_pr_payload()).encode("utf-8")

    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-no-sig",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_signature_wrong_prefix(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Signature missing 'sha256=' prefix should return 401."""
    payload = json.dumps(make_pr_payload()).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)
    raw_hash = sig.replace("sha256=", "sha1=")

    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": raw_hash,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-bad-prefix",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_signature_non_ascii_header_returns_401(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Non-ASCII characters in signature header must return 401 without crashing."""
    payload = json.dumps(make_pr_payload()).encode("utf-8")
    non_ascii_sig = "sha256=é" + "0" * 63

    # Direct function verification returns False
    assert (
        verify_github_signature(
            payload, non_ascii_sig, test_settings.github_webhook_secret
        )
        is False
    )

    # Webhook route returns 401 (pass header as latin-1 bytes to transmit non-ASCII char over HTTP)
    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": non_ascii_sig.encode("latin-1"),
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-non-ascii-sig",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 401
    assert "Invalid webhook signature" in response.json()["detail"]


@pytest.mark.asyncio
async def test_signature_empty_secret_fails_closed(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    fake_queue: FakeQueue,
) -> None:
    """When the server has an empty webhook secret, all requests must be rejected (fail closed)."""
    engine, sessionmaker = test_db
    empty_secret_settings = Settings(
        env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        github_webhook_secret="",
    )
    app = create_app(
        settings=empty_secret_settings,
        queue=fake_queue,
        engine=engine,
        sessionmaker=sessionmaker,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        payload = json.dumps(make_pr_payload()).encode("utf-8")
        # Even if client sends an empty signature or any signature
        response = await client.post(
            "/webhooks/github",
            content=payload,
            headers={
                "X-Hub-Signature-256": "sha256=any",
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "delivery-empty-sec",
                "Content-Type": "application/json",
            },
        )
        assert response.status_code == 401


@pytest.mark.asyncio
async def test_ping_event(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Ping event should be acknowledged with status 'ping'."""
    payload = json.dumps({"zen": "Keep it logically awesome."}).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)

    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "ping",
            "X-GitHub-Delivery": "delivery-ping-001",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ping"}


@pytest.mark.asyncio
async def test_ignored_events(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Events other than pull_request should be ignored."""
    payload = json.dumps({"action": "created", "issue": {"number": 1}}).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)

    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "issues",
            "X-GitHub-Delivery": "delivery-issues-001",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ignored"


@pytest.mark.asyncio
async def test_ignored_pr_action(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Pull request events with unhandled actions (e.g. closed, labeled) should be ignored."""
    payload = json.dumps(make_pr_payload(action="closed")).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)

    response = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-pr-closed",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ignored"
    assert "Unhandled pull_request action: closed" in data["reason"]


@pytest.mark.asyncio
async def test_malformed_payload(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Malformed or invalid JSON bodies should return 400."""
    # 1. Non-JSON text
    raw_invalid = b"not-json-content"
    sig = compute_signature(test_settings.github_webhook_secret, raw_invalid)
    resp = await client.post(
        "/webhooks/github",
        content=raw_invalid,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-bad-json",
            "Content-Type": "application/json",
        },
    )
    assert resp.status_code == 400

    # 2. JSON missing pull_request object
    raw_missing_pr = json.dumps({"action": "opened", "repository": {"full_name": "a/b"}}).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, raw_missing_pr)
    resp = await client.post(
        "/webhooks/github",
        content=raw_missing_pr,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-missing-pr",
            "Content-Type": "application/json",
        },
    )
    assert resp.status_code == 400
    assert "pull_request" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_idempotency_layer_a_duplicate_delivery(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Layer (a): Duplicate delivery_id must return 200 'duplicate_delivery' without enqueuing twice."""
    payload = json.dumps(make_pr_payload(head_sha="11" * 20)).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)
    headers = {
        "X-Hub-Signature-256": sig,
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "delivery-duplicate-a",
        "Content-Type": "application/json",
    }

    # First delivery -> queued (202)
    resp1 = await client.post("/webhooks/github", content=payload, headers=headers)
    assert resp1.status_code == 202
    assert resp1.json()["status"] == "queued"

    # Redelivery of same delivery_id -> duplicate_delivery (200)
    resp2 = await client.post("/webhooks/github", content=payload, headers=headers)
    assert resp2.status_code == 200
    assert resp2.json()["status"] == "duplicate_delivery"


@pytest.mark.asyncio
async def test_idempotency_layer_b_duplicate_commit(
    client: AsyncClient, test_settings: Settings
) -> None:
    """Layer (b): Distinct delivery_id for the same commit must return 200 'duplicate_commit'."""
    sha = "22" * 20
    payload = json.dumps(make_pr_payload(head_sha=sha)).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)

    # First webhook -> 202
    resp1 = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-commit-1",
            "Content-Type": "application/json",
        },
    )
    assert resp1.status_code == 202

    # Second webhook with new delivery_id but same (repo, pr_number, head_sha)
    resp2 = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-commit-2",
            "Content-Type": "application/json",
        },
    )
    assert resp2.status_code == 200
    assert resp2.json()["status"] == "duplicate_commit"


@pytest.mark.asyncio
async def test_new_commit_on_same_pr(
    client: AsyncClient, test_settings: Settings
) -> None:
    """A new commit on the same PR (synchronize event) must create and queue a new run."""
    pr_num = 77
    repo = "octocat/Hello-World"

    # Commit 1
    p1 = json.dumps(make_pr_payload(repo=repo, pr_number=pr_num, head_sha="aa" * 20, action="opened")).encode("utf-8")
    sig1 = compute_signature(test_settings.github_webhook_secret, p1)
    resp1 = await client.post(
        "/webhooks/github",
        content=p1,
        headers={
            "X-Hub-Signature-256": sig1,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-newcommit-1",
            "Content-Type": "application/json",
        },
    )
    assert resp1.status_code == 202
    run1_id = resp1.json()["run_id"]

    # Commit 2 (new SHA, synchronize action)
    p2 = json.dumps(make_pr_payload(repo=repo, pr_number=pr_num, head_sha="bb" * 20, action="synchronize")).encode("utf-8")
    sig2 = compute_signature(test_settings.github_webhook_secret, p2)
    resp2 = await client.post(
        "/webhooks/github",
        content=p2,
        headers={
            "X-Hub-Signature-256": sig2,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-newcommit-2",
            "Content-Type": "application/json",
        },
    )
    assert resp2.status_code == 202
    run2_id = resp2.json()["run_id"]

    assert run1_id != run2_id


@pytest.mark.asyncio
async def test_idempotency_layer_c_job_id(
    client: AsyncClient, test_settings: Settings, fake_queue: FakeQueue
) -> None:
    """Layer (c): The arq job id must equal str(run.id)."""
    payload = json.dumps(make_pr_payload(head_sha="cc" * 20)).encode("utf-8")
    sig = compute_signature(test_settings.github_webhook_secret, payload)

    resp = await client.post(
        "/webhooks/github",
        content=payload,
        headers={
            "X-Hub-Signature-256": sig,
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-layer-c",
            "Content-Type": "application/json",
        },
    )
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]

    assert len(fake_queue.jobs) == 1
    job = fake_queue.jobs[0]
    assert job["function"] == "review_pull_request"
    assert job["args"] == (run_id,)
    assert job["job_id"] == str(run_id)


@pytest.mark.asyncio
async def test_enqueue_failure_marks_run(
    test_settings: Settings,
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """If queue enqueue fails, mark the run enqueue_failed and return 503."""
    engine, sessionmaker = test_db
    failing_queue = FakeQueue(should_fail=True)
    app = create_app(
        settings=test_settings,
        queue=failing_queue,
        engine=engine,
        sessionmaker=sessionmaker,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        payload = json.dumps(make_pr_payload(head_sha="ee" * 20)).encode("utf-8")
        sig = compute_signature(test_settings.github_webhook_secret, payload)

        resp = await client.post(
            "/webhooks/github",
            content=payload,
            headers={
                "X-Hub-Signature-256": sig,
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "delivery-fail-enqueue",
                "Content-Type": "application/json",
            },
        )
        assert resp.status_code == 503

        # Verify run in database was updated to enqueue_failed
        async with sessionmaker() as session:
            stmt = select(ReviewRun).where(ReviewRun.head_sha == "ee" * 20)
            run = await session.scalar(stmt)
            assert run is not None
            assert run.status == RunStatus.ENQUEUE_FAILED
            assert "Simulated background queue connection error" in run.error


@pytest.mark.asyncio
async def test_regression_webhook_with_configured_secret(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    fake_queue: FakeQueue,
) -> None:
    """Regression test: Signs body with configured secret (get_settings().github_webhook_secret)

    and verifies that the webhook endpoint accepts it with 202 (or 200 on duplicate).
    """
    engine, sessionmaker = test_db
    settings = get_settings()
    assert settings.github_webhook_secret, "Configured webhook secret should not be empty"

    app = create_app(
        settings=settings,
        queue=fake_queue,
        engine=engine,
        sessionmaker=sessionmaker,
    )

    payload_dict = make_pr_payload(
        repo="octocat/Configured-Secret-Repo",
        pr_number=101,
        head_sha="f" * 40,
    )
    # The client MUST sign the exact raw byte string transmitted in the request body
    raw_body = json.dumps(payload_dict).encode("utf-8")
    sig = compute_signature(settings.github_webhook_secret, raw_body)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # First valid delivery -> 202 Accepted, queued
        resp = await client.post(
            "/webhooks/github",
            content=raw_body,
            headers={
                "X-Hub-Signature-256": sig,
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "delivery-regression-conf-001",
                "Content-Type": "application/json",
            },
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "queued"
        assert "run_id" in data

        # Duplicate delivery with the same signature -> 200 OK (idempotency layer a)
        resp_dup = await client.post(
            "/webhooks/github",
            content=raw_body,
            headers={
                "X-Hub-Signature-256": sig,
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "delivery-regression-conf-001",
                "Content-Type": "application/json",
            },
        )
        assert resp_dup.status_code == 200
        assert resp_dup.json()["status"] == "duplicate_delivery"


def test_regression_signature_whitespace_and_casing_resilience() -> None:
    """Verify verify_github_signature tolerates surrounding whitespace in secret

    and signature headers, as well as uppercase hex signatures.
    """
    raw_body = b'{"hello": "world"}'
    base_secret = "super_secret_webhook_key_456"
    sig = compute_signature(base_secret, raw_body)
    raw_hash = sig.split("=")[1]

    # Baseline valid signature
    assert verify_github_signature(raw_body, sig, base_secret) is True

    # 1. Whitespace in secret (leading/trailing whitespace or newlines from .env)
    assert verify_github_signature(raw_body, sig, f"  {base_secret} \n") is True

    # 2. Whitespace in header (leading/trailing whitespace from HTTP proxies/smee)
    assert verify_github_signature(raw_body, f"  {sig}  \t", base_secret) is True

    # 3. Uppercase prefix: 'SHA256='
    assert verify_github_signature(raw_body, f"SHA256={raw_hash}", base_secret) is True

    # 4. Uppercase hex digest
    assert verify_github_signature(raw_body, f"sha256={raw_hash.upper()}", base_secret) is True

    # 5. Invalid / tampered body still fails closed
    assert verify_github_signature(b'{"hello": "tampered"}', sig, base_secret) is False

    # 6. Whitespace-only secret fails closed
    assert verify_github_signature(raw_body, sig, "   \n") is False

    # 7. Non-ASCII characters in signature header return False without TypeError
    assert (
        verify_github_signature(raw_body, "sha256=é" + "0" * 63, base_secret)
        is False
    )
