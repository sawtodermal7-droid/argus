"""API endpoints for webhooks, health status, and review run inspection."""

import hmac
import json
import logging
from datetime import datetime
from typing import Any, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from argus.db.models import ReviewRun, RunStatus, WebhookEvent
from argus.db.session import get_db
from argus.github.webhook import (
    parse_and_validate_pr_payload,
    verify_github_signature,
)

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_PR_ACTIONS = {"opened", "reopened", "synchronize", "ready_for_review"}


class ReviewRunResponse(BaseModel):
    """Schema representing a review run record."""

    id: int
    webhook_event_id: Optional[int]
    repo_full_name: str
    pr_number: int
    head_sha: str
    installation_id: Optional[int]
    github_review_id: Optional[int] = None
    status: str
    attempts: int
    error: Optional[str]
    summary: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


def verify_api_key(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
) -> None:
    """Validate internal API key for protected endpoints.

    Fails closed (401) if api_key is empty or unset in settings.
    Uses constant-time comparison to prevent timing attacks.
    """
    settings = request.app.state.settings
    if not settings.api_key:
        raise HTTPException(
            status_code=401, detail="API key authentication required"
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=401, detail="Invalid or missing API key"
        )


@router.post("/webhooks/github")
async def github_webhook(
    request: Request,
    session: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """GitHub webhook handler with signature verification and 3-layer idempotency.

    Layer (a): delivery_id unique check in webhook_events -> 'duplicate_delivery' (200)
    Layer (b): (repo, pr_number, head_sha) unique check in review_runs -> 'duplicate_commit' (200)
    Layer (c): arq background job id set to run id -> deduplicated in queue
    """
    settings = request.app.state.settings
    signature_header = request.headers.get("X-Hub-Signature-256")
    body_bytes = await request.body()

    # Step 1: Verify HMAC signature (fail closed, 401 on failure)
    if not verify_github_signature(
        body_bytes, signature_header, settings.github_webhook_secret
    ):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    # Step 2: Validate delivery ID header
    delivery_id = request.headers.get("X-GitHub-Delivery")
    if not delivery_id:
        raise HTTPException(
            status_code=400, detail="Missing X-GitHub-Delivery header"
        )

    # Step 3: Parse raw JSON body
    try:
        payload = json.loads(body_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")

    event_type = request.headers.get("X-GitHub-Event")
    if not event_type:
        raise HTTPException(status_code=400, detail="Missing X-GitHub-Event header")

    # Layer (a): Check delivery_id before any processing
    stmt = select(WebhookEvent).where(WebhookEvent.delivery_id == delivery_id)
    existing_event = await session.scalar(stmt)
    if existing_event is not None:
        return JSONResponse(
            status_code=200, content={"status": "duplicate_delivery"}
        )

    # Step 4: Answer "ping" events
    if event_type == "ping":
        repo_name = (
            payload.get("repository", {}).get("full_name")
            if isinstance(payload.get("repository"), dict)
            else None
        )
        ping_event = WebhookEvent(
            delivery_id=delivery_id,
            event_type="ping",
            action=None,
            repo_full_name=repo_name,
            payload=payload,
        )
        session.add(ping_event)
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            return JSONResponse(
                status_code=200, content={"status": "duplicate_delivery"}
            )
        return JSONResponse(status_code=200, content={"status": "ping"})

    # Step 5: Ignore every event except pull_request
    if event_type != "pull_request":
        repo_name = (
            payload.get("repository", {}).get("full_name")
            if isinstance(payload.get("repository"), dict)
            else None
        )
        ignored_event = WebhookEvent(
            delivery_id=delivery_id,
            event_type=event_type,
            action=payload.get("action")
            if isinstance(payload.get("action"), str)
            else None,
            repo_full_name=repo_name,
            payload=payload,
        )
        session.add(ignored_event)
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            return JSONResponse(
                status_code=200, content={"status": "duplicate_delivery"}
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ignored",
                "reason": f"Unhandled event type: {event_type}",
            },
        )

    # Step 6: Filter pull_request actions
    action = payload.get("action")
    if action not in ALLOWED_PR_ACTIONS:
        repo_name = (
            payload.get("repository", {}).get("full_name")
            if isinstance(payload.get("repository"), dict)
            else None
        )
        ignored_event = WebhookEvent(
            delivery_id=delivery_id,
            event_type=event_type,
            action=str(action) if action else None,
            repo_full_name=repo_name,
            payload=payload,
        )
        session.add(ignored_event)
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            return JSONResponse(
                status_code=200, content={"status": "duplicate_delivery"}
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ignored",
                "reason": f"Unhandled pull_request action: {action}",
            },
        )

    # Step 7: Validate pull request payload contents
    try:
        repo_full_name, pr_number, head_sha, installation_id = (
            parse_and_validate_pr_payload(payload)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Persist webhook event record (Layer a DB commit)
    event_record = WebhookEvent(
        delivery_id=delivery_id,
        event_type=event_type,
        action=action,
        repo_full_name=repo_full_name,
        payload=payload,
    )
    session.add(event_record)
    try:
        await session.flush()
    except IntegrityError:
        await session.rollback()
        return JSONResponse(
            status_code=200, content={"status": "duplicate_delivery"}
        )

    # Layer (b): Check unique (repo_full_name, pr_number, head_sha)
    stmt = select(ReviewRun).where(
        ReviewRun.repo_full_name == repo_full_name,
        ReviewRun.pr_number == pr_number,
        ReviewRun.head_sha == head_sha,
    )
    existing_run = await session.scalar(stmt)
    if existing_run is not None:
        await session.commit()
        return JSONResponse(
            status_code=200,
            content={
                "status": "duplicate_commit",
                "run_id": existing_run.id,
            },
        )

    # Create new review run
    new_run = ReviewRun(
        webhook_event_id=event_record.id,
        repo_full_name=repo_full_name,
        pr_number=pr_number,
        head_sha=head_sha,
        installation_id=installation_id,
        status=RunStatus.QUEUED,
    )
    session.add(new_run)
    try:
        await session.flush()
    except IntegrityError:
        # Race condition: duplicate commit inserted simultaneously
        await session.rollback()
        return JSONResponse(
            status_code=200,
            content={"status": "duplicate_commit"},
        )

    # Layer (c): Enqueue into background worker with arq job id == str(run.id)
    queue = getattr(request.app.state, "queue", None)
    if queue is not None:
        try:
            await queue.enqueue_job(
                "review_pull_request",
                new_run.id,
                _job_id=str(new_run.id),
            )
            await session.commit()
        except Exception as exc:
            logger.error("Failed to enqueue job for run %s: %s", new_run.id, exc)
            new_run.status = RunStatus.ENQUEUE_FAILED
            new_run.error = f"Enqueue failure: {exc}"
            await session.commit()
            raise HTTPException(
                status_code=503,
                detail="Failed to enqueue review run in background queue",
            )
    else:
        # If no queue is configured, commit run as queued
        await session.commit()

    return JSONResponse(
        status_code=202,
        content={"status": "queued", "run_id": new_run.id},
    )


@router.get("/health")
async def health_check(session: AsyncSession = Depends(get_db)) -> JSONResponse:
    """Check application and database health."""
    try:
        await session.execute(text("SELECT 1"))
        return JSONResponse(
            status_code=200,
            content={"status": "ok", "database": "connected"},
        )
    except Exception as exc:
        logger.error("Health check failed connecting to database: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "database": "unreachable",
                "detail": str(exc),
            },
        )


@router.get(
    "/runs",
    response_model=list[ReviewRunResponse],
    dependencies=[Depends(verify_api_key)],
)
async def list_runs(
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of runs to return (1-100)",
    ),
    session: AsyncSession = Depends(get_db),
) -> Any:
    """List review runs ordered latest first."""
    stmt = select(ReviewRun).order_by(ReviewRun.id.desc()).limit(limit)
    result = await session.scalars(stmt)
    return result.all()


@router.get(
    "/runs/{run_id}",
    response_model=ReviewRunResponse,
    dependencies=[Depends(verify_api_key)],
)
async def get_run(
    run_id: int,
    session: AsyncSession = Depends(get_db),
) -> Any:
    """Fetch details of a single review run by ID."""
    run = await session.get(ReviewRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run
