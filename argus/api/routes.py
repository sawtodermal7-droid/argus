"""API endpoints for webhooks, health status, and review run inspection."""

import hmac
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional
from arq.constants import (
    default_queue_name,
    in_progress_key_prefix,
    job_key_prefix,
    result_key_prefix,
)
from fastapi import APIRouter, Depends, Header, HTTPException, Path as ApiPath, Query, Request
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
MAX_DELIVERY_ID_LENGTH = 64
MAX_EVENT_TYPE_LENGTH = 64
MAX_ACTION_LENGTH = 64
MAX_REPO_NAME_LENGTH = 255


async def _read_limited_body(request: Request, max_bytes: int) -> bytes:
    """Read request body up to max_bytes, raising 413 before buffering oversized bodies."""
    content_length_raw = request.headers.get("Content-Length")
    if content_length_raw is not None:
        try:
            content_length = int(content_length_raw.strip())
        except ValueError:
            raise HTTPException(
                status_code=400, detail="Invalid Content-Length header"
            )
        if content_length < 0:
            raise HTTPException(
                status_code=400, detail="Invalid Content-Length header"
            )
        if content_length > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Webhook payload exceeds maximum allowed size ({max_bytes} bytes)",
            )

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Webhook payload exceeds maximum allowed size ({max_bytes} bytes)",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _safe_repo_name(payload: dict[str, Any]) -> Optional[str]:
    """Extract repository.full_name for audit logging when it fits the DB column."""
    repo = payload.get("repository")
    if not isinstance(repo, dict):
        return None
    name = repo.get("full_name")
    if isinstance(name, str) and len(name) <= MAX_REPO_NAME_LENGTH:
        return name
    return None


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


async def _enqueue_review_job(queue: Any, run_id: int) -> None:
    """Enqueue a review job and fail closed if enqueue_job returns None with no live job."""
    job_id = str(run_id)
    job = await queue.enqueue_job(
        "review_pull_request",
        run_id,
        _job_id=job_id,
    )
    if job is not None:
        return

    queue_name = getattr(queue, "default_queue_name", default_queue_name)
    in_progress = bool(await queue.exists(in_progress_key_prefix + job_id))
    queued_score = await queue.zscore(queue_name, job_id)
    has_job_key = bool(await queue.exists(job_key_prefix + job_id))
    has_result = bool(await queue.exists(result_key_prefix + job_id))
    if in_progress or (queued_score is not None and has_job_key):
        return

    if has_result:
        raise RuntimeError(
            "enqueue_job returned None (stale result key exists in Redis, no pending or running job)"
        )
    raise RuntimeError(
        "enqueue_job returned None and no pending or running job found in Redis"
    )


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
    body_bytes = await _read_limited_body(
        request, settings.max_webhook_body_bytes
    )

    # Step 1: Verify HMAC signature (fail closed, 401 on failure)
    if not verify_github_signature(
        body_bytes, signature_header, settings.github_webhook_secret
    ):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    # Step 2: Validate delivery ID header
    delivery_id = request.headers.get("X-GitHub-Delivery")
    if not delivery_id or not delivery_id.strip():
        raise HTTPException(
            status_code=400, detail="Missing X-GitHub-Delivery header"
        )
    if len(delivery_id) > MAX_DELIVERY_ID_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"X-GitHub-Delivery header exceeds {MAX_DELIVERY_ID_LENGTH} characters",
        )

    # Step 3: Parse raw JSON body
    try:
        payload = json.loads(body_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")

    event_type = request.headers.get("X-GitHub-Event")
    if not event_type or not event_type.strip():
        raise HTTPException(status_code=400, detail="Missing X-GitHub-Event header")
    if len(event_type) > MAX_EVENT_TYPE_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"X-GitHub-Event header exceeds {MAX_EVENT_TYPE_LENGTH} characters",
        )

    # Layer (a): Check delivery_id before any processing
    stmt = select(WebhookEvent).where(WebhookEvent.delivery_id == delivery_id)
    existing_event = await session.scalar(stmt)
    event_record: Optional[WebhookEvent] = None
    if existing_event is not None:
        # If an eligible pull_request event was persisted without a review_run
        # (e.g. crash between saving event and run), reuse it to create the run.
        if (
            existing_event.event_type == "pull_request"
            and existing_event.action in ALLOWED_PR_ACTIONS
        ):
            has_run = await session.scalar(
                select(ReviewRun.id)
                .where(ReviewRun.webhook_event_id == existing_event.id)
                .limit(1)
            )
            if has_run is not None:
                return JSONResponse(
                    status_code=200, content={"status": "duplicate_delivery"}
                )
            event_record = existing_event
        else:
            return JSONResponse(
                status_code=200, content={"status": "duplicate_delivery"}
            )

    # Step 4: Answer "ping" events
    if event_type == "ping":
        ping_event = WebhookEvent(
            delivery_id=delivery_id,
            event_type="ping",
            action=None,
            repo_full_name=_safe_repo_name(payload),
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
        raw_action = payload.get("action")
        ignored_event = WebhookEvent(
            delivery_id=delivery_id,
            event_type=event_type,
            action=raw_action[:MAX_ACTION_LENGTH]
            if isinstance(raw_action, str)
            else None,
            repo_full_name=_safe_repo_name(payload),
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
    if not isinstance(action, str):
        raise HTTPException(
            status_code=400, detail="Invalid pull_request.action string"
        )
    if action not in ALLOWED_PR_ACTIONS:
        ignored_event = WebhookEvent(
            delivery_id=delivery_id,
            event_type=event_type,
            action=action[:MAX_ACTION_LENGTH] if action else None,
            repo_full_name=_safe_repo_name(payload),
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

    # Persist webhook event record (Layer a DB commit) unless recovering an orphan event
    if event_record is None:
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
        # Allow ready_for_review after a skipped draft and reopened after a failed run
        # when no GitHub review has been posted yet (github_review_id IS NULL).
        should_requeue = existing_run.github_review_id is None and (
            (
                action == "ready_for_review"
                and existing_run.status == RunStatus.COMPLETED
            )
            or (
                action == "reopened"
                and existing_run.status == RunStatus.FAILED
            )
        )
        if should_requeue:
            existing_run.webhook_event_id = event_record.id
            if installation_id is not None:
                existing_run.installation_id = installation_id
            existing_run.status = RunStatus.QUEUED
            existing_run.error = None
            existing_run.updated_at = datetime.now(timezone.utc)
            queue = getattr(request.app.state, "queue", None)
            if queue is None:
                logger.error(
                    "Queue unavailable while re-enqueueing run %s",
                    existing_run.id,
                )
                existing_run.status = RunStatus.ENQUEUE_FAILED
                existing_run.error = "Enqueue failure: queue unavailable"
                await session.commit()
                raise HTTPException(
                    status_code=503,
                    detail="Background queue is unavailable",
                )
            try:
                # Clear any finished arq result marker so the same job id can be enqueued again.
                if hasattr(queue, "delete"):
                    await queue.delete(
                        f"{result_key_prefix}{existing_run.id}"
                    )
                await _enqueue_review_job(queue, existing_run.id)
                await session.commit()
            except Exception as exc:
                logger.error(
                    "Failed to re-enqueue job for run %s: %s",
                    existing_run.id,
                    exc,
                )
                existing_run.status = RunStatus.ENQUEUE_FAILED
                existing_run.error = f"Enqueue failure: {exc}"
                await session.commit()
                raise HTTPException(
                    status_code=503,
                    detail="Failed to enqueue review run in background queue",
                )
            return JSONResponse(
                status_code=202,
                content={"status": "queued", "run_id": existing_run.id},
            )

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
            await _enqueue_review_job(queue, new_run.id)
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
        logger.error("Queue unavailable while enqueuing run %s", new_run.id)
        new_run.status = RunStatus.ENQUEUE_FAILED
        new_run.error = "Enqueue failure: queue unavailable"
        await session.commit()
        raise HTTPException(
            status_code=503,
            detail="Background queue is unavailable",
        )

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
    run_id: int = ApiPath(..., ge=1, le=2_147_483_647),
    session: AsyncSession = Depends(get_db),
) -> Any:
    """Fetch details of a single review run by ID."""
    run = await session.get(ReviewRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run
