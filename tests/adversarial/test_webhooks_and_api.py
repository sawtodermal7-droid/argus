"""Adversarial webhook & API endpoint tests against real PostgreSQL and Redis DB 15."""

import json
import uuid
from typing import Any
import pytest
from arq.connections import ArqRedis
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import Settings
from argus.main import create_app
from tests.conftest import compute_signature


def _signed_headers(
    secret: str,
    body: bytes,
    *,
    event: str = "pull_request",
    delivery: str | None = None,
    signature: str | None = None,
) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery if delivery is not None else uuid.uuid4().hex,
    }
    if signature is not None:
        headers["X-Hub-Signature-256"] = signature
    else:
        headers["X-Hub-Signature-256"] = compute_signature(secret, body)
    return headers


_UNSET: Any = object()


def _pr_payload(
    *,
    action: Any = "opened",
    repo: Any = "octocat/hello",
    pr_number: Any = 1,
    sha: Any = _UNSET,
    installation_id: Any = 123,
) -> dict[str, Any]:
    return {
        "action": action,
        "repository": {"full_name": repo},
        "pull_request": {
            "number": pr_number,
            "head": {"sha": "a" * 40 if sha is _UNSET else sha},
        },
        "installation": {"id": installation_id},
    }


@pytest.mark.asyncio
async def test_webhook_rejects_bad_signatures(
    adv_pg_client: AsyncClient, adv_settings: Settings
) -> None:
    body = json.dumps(_pr_payload()).encode()
    bad_sigs = [
        "",
        "sha1=" + "0" * 40,
        "sha256=" + "0" * 64,
        "sha256=",
        "sha256=not-hex",
        "md5=" + "0" * 32,
    ]
    for sig in bad_sigs:
        resp = await adv_pg_client.post(
            "/webhooks/github",
            content=body,
            headers=_signed_headers(adv_settings.github_webhook_secret, body, signature=sig),
        )
        assert resp.status_code == 401, f"sig={sig!r} returned {resp.status_code}"


@pytest.mark.xfail(
    strict=True,
    reason="known limitation: webhook handler has no maximum request body size limit (accepts 5 MB payloads)",
)
@pytest.mark.asyncio
async def test_webhook_rejects_huge_body(
    adv_pg_client: AsyncClient, adv_settings: Settings
) -> None:
    """Expect 413 Payload Too Large for a 5 MB webhook body instead of accepting & storing it."""
    payload = _pr_payload()
    payload["padding"] = "x" * (5 * 1024 * 1024)
    body = json.dumps(payload).encode()
    resp = await adv_pg_client.post(
        "/webhooks/github",
        content=body,
        headers=_signed_headers(adv_settings.github_webhook_secret, body),
    )
    assert resp.status_code == 413, (
        f"Expected 413 for 5MB webhook body, got {resp.status_code}: {resp.text[:200]}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_body",
    [
        b"[]",
        b'"just a string"',
        b"123",
        b"null",
        b"true",
        b"\xff\xfe\xfd",
    ],
)
async def test_webhook_rejects_non_object_or_non_utf8_json(
    adv_pg_client: AsyncClient, adv_settings: Settings, raw_body: bytes
) -> None:
    resp = await adv_pg_client.post(
        "/webhooks/github",
        content=raw_body,
        headers=_signed_headers(adv_settings.github_webhook_secret, raw_body),
    )
    assert resp.status_code == 400, f"raw={raw_body!r} got {resp.status_code}: {resp.text}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "label,payload",
    [
        pytest.param(
            "pr_number_bool_true",
            _pr_payload(pr_number=True),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator accepts bool as int for pull_request.number",
            ),
        ),
        pytest.param(
            "pr_number_bool_false",
            _pr_payload(pr_number=False),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator accepts bool as int for pull_request.number",
            ),
        ),
        pytest.param(
            "pr_number_negative",
            _pr_payload(pr_number=-1),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator does not enforce positive int4 bounds on pull_request.number",
            ),
        ),
        pytest.param(
            "pr_number_zero",
            _pr_payload(pr_number=0),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator does not enforce positive int4 bounds on pull_request.number",
            ),
        ),
        pytest.param(
            "pr_number_int4_overflow",
            _pr_payload(pr_number=10**20),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator does not enforce int4 bounds on pull_request.number",
            ),
        ),
        ("pr_number_string", _pr_payload(pr_number="7")),
        ("pr_number_null", _pr_payload(pr_number=None)),
        ("repo_null", _pr_payload(repo=None)),
        ("repo_int", _pr_payload(repo=12345)),
        ("repo_whitespace", _pr_payload(repo="   ")),
        ("sha_null", _pr_payload(sha=None)),
        ("sha_int", _pr_payload(sha=999)),
        pytest.param(
            "sha_too_long_41",
            _pr_payload(sha="a" * 41),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator does not validate 40-char hex format for head.sha",
            ),
        ),
        pytest.param(
            "sha_not_hex",
            _pr_payload(sha="not-a-valid-sha"),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator does not validate 40-char hex format for head.sha",
            ),
        ),
        pytest.param(
            "installation_bool",
            _pr_payload(installation_id=True),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator accepts bool as int for installation.id",
            ),
        ),
        pytest.param(
            "installation_int4_overflow",
            _pr_payload(installation_id=10**20),
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: webhook payload validator does not enforce int4 bounds on installation.id",
            ),
        ),
    ],
)
async def test_webhook_rejects_malformed_field_types_and_bounds(
    adv_pg_client: AsyncClient,
    adv_settings: Settings,
    label: str,
    payload: dict[str, Any],
) -> None:
    body = json.dumps(payload).encode()
    resp = await adv_pg_client.post(
        "/webhooks/github",
        content=body,
        headers=_signed_headers(adv_settings.github_webhook_secret, body),
    )
    assert resp.status_code == 400, (
        f"[{label}] expected 400, got {resp.status_code}: {resp.text[:200]}"
    )


@pytest.mark.xfail(
    strict=True,
    reason="known limitation: non-string pull_request action causes TypeError (unhashable dict) and 500",
)
@pytest.mark.asyncio
async def test_webhook_rejects_action_non_string_unhandled(
    adv_pg_client: AsyncClient, adv_settings: Settings
) -> None:
    payload = _pr_payload(action={"nested": 1})
    body = json.dumps(payload).encode()
    resp = await adv_pg_client.post(
        "/webhooks/github",
        content=body,
        headers=_signed_headers(adv_settings.github_webhook_secret, body),
    )
    assert resp.status_code in (200, 400), f"got {resp.status_code}: {resp.text}"


@pytest.mark.xfail(
    strict=True,
    reason="known limitation: webhook handler does not validate X-GitHub-Delivery length <= 64 before Postgres insert",
)
@pytest.mark.asyncio
async def test_webhook_long_delivery_id_on_postgres(
    adv_pg_client: AsyncClient, adv_settings: Settings
) -> None:
    """delivery_id > 64 chars should return 400, not 500 StringDataRightTruncation."""
    body = json.dumps(_pr_payload()).encode()
    long_delivery = "d" * 100
    resp = await adv_pg_client.post(
        "/webhooks/github",
        content=body,
        headers=_signed_headers(
            adv_settings.github_webhook_secret, body, delivery=long_delivery
        ),
    )
    assert resp.status_code == 400, (
        f"Long delivery_id (100 chars) returned {resp.status_code}: {resp.text[:200]}"
    )


@pytest.mark.xfail(
    strict=True,
    reason="known limitation: webhook handler does not validate repository.full_name length <= 255 before Postgres insert",
)
@pytest.mark.asyncio
async def test_webhook_long_repo_name_on_postgres(
    adv_pg_client: AsyncClient, adv_settings: Settings
) -> None:
    """repo_full_name > 255 chars should return 400, not 500 StringDataRightTruncation."""
    long_repo = "org/" + ("r" * 300)
    body = json.dumps(_pr_payload(repo=long_repo)).encode()
    resp = await adv_pg_client.post(
        "/webhooks/github",
        content=body,
        headers=_signed_headers(adv_settings.github_webhook_secret, body),
    )
    assert resp.status_code == 400, (
        f"Long repo_full_name (304 chars) returned {resp.status_code}: {resp.text[:200]}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("run_id", ["2147483648", "9999999999999999999999", "-1", "0"])
async def test_runs_get_huge_and_non_positive_ids_on_postgres(
    adv_pg_client: AsyncClient, adv_settings: Settings, run_id: str
) -> None:
    """Huge run_id > int4 max should return 404 or 422, not 500 DataError on Postgres."""
    resp = await adv_pg_client.get(
        f"/runs/{run_id}",
        headers={"X-API-Key": adv_settings.api_key},
    )
    assert resp.status_code in (404, 422), (
        f"/runs/{run_id} returned {resp.status_code}: {resp.text[:200]}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limit_val,expected_status",
    [
        ("0", 422),
        ("-1", 422),
        ("101", 422),
        ("9999999999", 422),
        ("abc", 422),
        ("", 422),
        ("null", 422),
        ("1", 200),
        ("100", 200),
    ],
)
async def test_runs_list_odd_limit_values(
    adv_pg_client: AsyncClient,
    adv_settings: Settings,
    limit_val: str,
    expected_status: int,
) -> None:
    resp = await adv_pg_client.get(
        f"/runs?limit={limit_val}",
        headers={"X-API-Key": adv_settings.api_key},
    )
    assert resp.status_code == expected_status, (
        f"limit={limit_val!r} returned {resp.status_code}: {resp.text[:200]}"
    )


@pytest.mark.xfail(
    strict=True,
    reason="known limitation: webhook handler commits status=queued and returns 202 when app.state.queue is None",
)
@pytest.mark.asyncio
async def test_webhook_returns_503_when_queue_is_none(
    adv_settings: Settings,
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """If app.state.queue is None, API should not silently return 202 'queued'."""
    engine, sessionmaker = adv_pg_db
    app = create_app(
        settings=adv_settings,
        queue=None,
        engine=engine,
        sessionmaker=sessionmaker,
    )
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        body = json.dumps(_pr_payload(sha="b" * 40)).encode()
        resp = await client.post(
            "/webhooks/github",
            content=body,
            headers=_signed_headers(adv_settings.github_webhook_secret, body),
        )
    assert resp.status_code != 202, (
        f"API returned 202 queued even though queue=None: {resp.json()}"
    )


@pytest.mark.asyncio
async def test_webhook_detects_enqueue_job_returning_none(
    adv_pg_client: AsyncClient,
    adv_settings: Settings,
    adv_redis: ArqRedis,
) -> None:
    """If arq enqueue_job returns None (pre-existing result key), API should not return 202 queued."""
    # Pre-seed arq:result:1 in Redis DB 15 (first identity ID in clean table is 1)
    await adv_redis.set("arq:result:1", b"stale-result")
    body = json.dumps(_pr_payload(sha="c" * 40)).encode()
    resp = await adv_pg_client.post(
        "/webhooks/github",
        content=body,
        headers=_signed_headers(adv_settings.github_webhook_secret, body),
    )
    assert resp.status_code != 202, (
        f"API returned 202 queued even though enqueue_job('1') returned None: {resp.json()}"
    )
