"""Background worker tasks and configuration using arq."""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any
import httpx
from arq import cron
from arq.connections import RedisSettings
from arq.constants import (
    default_queue_name,
    in_progress_key_prefix,
    job_key_prefix,
    result_key_prefix,
)
from arq.worker import Retry
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import get_settings
from argus.db.models import ReviewRun, RunStatus
from argus.db.session import create_engine_and_sessionmaker
from argus.github.auth import GitHubAuth
from argus.github.client import GitHubClient
from argus.github.diff import (
    filter_reviewable_files,
    parse_diff_commentable_lines,
)
from argus.github.errors import PermanentGitHubError, RetryableGitHubError
from argus.indexing.embeddings import Embedder, FastEmbedEmbedder
from argus.indexing.indexer import index_repo_commit
from argus.review.cache import FakeReviewCache, RedisReviewCache
from argus.review.graph import review_diff
from argus.review.llm import (
    FakeGroqClient,
    GroqClient,
    LLMClient,
    RetryableGroqError,
)
from argus.review.rate_limit import FakeRateLimiter, RedisRateLimiter

logger = logging.getLogger(__name__)

SEVERITY_RANK = {
    "critical": 1,
    "high": 2,
    "medium": 3,
    "low": 4,
}


async def execute_review_placeholder(ctx: dict[str, Any], run_id: int) -> None:
    """Placeholder hook allowing tests to simulate custom worker pipeline behaviors."""
    hook = ctx.get("review_hook")
    if hook:
        await hook(run_id)


async def review_pull_request(ctx: dict[str, Any], run_id: int) -> None:
    """Background task processing a pull request review.

    Lifecycle:
    1. Loads the run; if github_review_id is already set, skips posting (retry deduplication).
    2. Authenticates via GitHub App installation token.
    3. Fetches PR: if draft or no reviewable files, marks run completed and posts nothing.
    4. Indexes codebase at head commit.
    5. Runs 3-node LangGraph review pipeline (retrieve -> review -> summarize).
    6. Filters comments to valid diff lines, sorts by severity, caps at max_comments_per_review.
    7. Posts ONE review to GitHub and stores summary and result JSON on the ReviewRun.
    8. Retries only RetryableGitHubError / RetryableGroqError up to 5 times.
    """
    job_try: int = ctx.get("job_try", 1)
    session_factory: async_sessionmaker[AsyncSession] = ctx.get("session_factory")
    settings = get_settings()

    if session_factory is None:
        _, session_factory = create_engine_and_sessionmaker(settings.database_url)

    # Step 1: Load run and transition to running
    async with session_factory() as session:
        run = await session.get(ReviewRun, run_id)
        if not run:
            logger.error("ReviewRun %s not found in database", run_id)
            return

        # If review was already submitted to GitHub on an earlier attempt, avoid duplicates
        if run.github_review_id is not None:
            logger.info(
                "ReviewRun %s already has GitHub review %s. Skipping duplicate post.",
                run_id,
                run.github_review_id,
            )
            run.status = RunStatus.COMPLETED
            run.updated_at = datetime.now(timezone.utc)
            await session.commit()
            return

        run.status = RunStatus.RUNNING
        run.attempts = job_try
        run.updated_at = datetime.now(timezone.utc)
        await session.commit()

        repo_full_name = run.repo_full_name
        pr_number = run.pr_number
        head_sha = run.head_sha
        installation_id = run.installation_id

    # Helper to finalize run if interrupted by cancellation/timeout or unexpected error
    async def _finalize_interrupted_run(
        posted_review_id: int | None,
        error_message: str,
    ) -> None:
        async with session_factory() as session:
            run = await session.get(ReviewRun, run_id)
            if not run:
                return
            if run.github_review_id is not None:
                if run.status == RunStatus.RUNNING:
                    run.status = RunStatus.COMPLETED
                    run.updated_at = datetime.now(timezone.utc)
                    await session.commit()
                return
            if posted_review_id is not None:
                run.github_review_id = posted_review_id
                run.status = RunStatus.COMPLETED
                run.updated_at = datetime.now(timezone.utc)
                await session.commit()
                return
            if run.status == RunStatus.RUNNING:
                run.status = RunStatus.FAILED
                run.error = error_message
                run.updated_at = datetime.now(timezone.utc)
                await session.commit()

    # Step 2: Execute GitHub interaction and AI review flow
    client: GitHubClient | None = None
    auth: GitHubAuth | None = None
    posted_github_review_id: int | None = None
    using_injected_client = ctx.get("github_client") is not None
    try:
        # Check test hook
        await execute_review_placeholder(ctx, run_id)

        # GitHub client initialization & single retry on HTTP 401 by refreshing cached token
        for auth_attempt in range(2):
            token_acquired = False
            try:
                client = ctx.get("github_client")
                if client is None:
                    if not installation_id:
                        logger.warning(
                            "ReviewRun %s has no installation_id; cannot authenticate with GitHub App",
                            run_id,
                        )
                        async with session_factory() as session:
                            run = await session.get(ReviewRun, run_id)
                            if run:
                                run.status = RunStatus.COMPLETED
                                run.updated_at = datetime.now(timezone.utc)
                                await session.commit()
                        return

                    if auth is None:
                        auth = ctx.get("github_auth") or GitHubAuth(
                            app_id=settings.github_app_id,
                            private_key_path=settings.github_private_key_path,
                        )
                    token = await auth.get_installation_token(installation_id)
                    token_acquired = True
                    client = GitHubClient(
                        token=token, base_url=auth.api_base_url
                    )

                # Fetch PR metadata
                pr_info = await client.get_pull_request(
                    repo_full_name, pr_number
                )
                if pr_info.get("draft"):
                    logger.info(
                        "PR %s#%s is draft. Skipping review.",
                        repo_full_name,
                        pr_number,
                    )
                    async with session_factory() as session:
                        run = await session.get(ReviewRun, run_id)
                        if run:
                            run.status = RunStatus.COMPLETED
                            run.updated_at = datetime.now(timezone.utc)
                            await session.commit()
                    return

                # Fetch PR files and filter reviewable files
                files = await client.get_pull_request_files(
                    repo_full_name, pr_number
                )
                reviewable = filter_reviewable_files(
                    files, max_patch_size=settings.max_patch_size
                )
                reviewable_names = {f["filename"] for f in reviewable}
                skipped_files = [
                    f["filename"]
                    for f in files
                    if f["filename"] not in reviewable_names
                ]
                if not reviewable:
                    logger.info(
                        "PR %s#%s has no reviewable files. Skipping review.",
                        repo_full_name,
                        pr_number,
                    )
                    async with session_factory() as session:
                        run = await session.get(ReviewRun, run_id)
                        if run:
                            run.status = RunStatus.COMPLETED
                            run.updated_at = datetime.now(timezone.utc)
                            await session.commit()
                    return

                # Step 3: Index codebase at head commit before review
                embedder: Embedder = ctx.get("embedder") or FastEmbedEmbedder()
                async with session_factory() as session:
                    await index_repo_commit(
                        repo=repo_full_name,
                        commit_sha=head_sha,
                        session=session,
                        github_client=client,
                        embedder=embedder,
                        max_files=settings.max_index_files,
                    )

                # Step 4: Execute 3-node LangGraph review flow
                llm: LLMClient = ctx.get("llm") or (
                    GroqClient(
                        api_key=settings.groq_api_key, model=settings.groq_model
                    )
                    if settings.groq_api_key
                    else FakeGroqClient()
                )
                rate_limiter = ctx.get("rate_limiter") or (
                    RedisRateLimiter(
                        redis_client=ctx.get("redis"),
                        max_requests_per_minute=settings.groq_requests_per_minute,
                        max_tokens_per_minute=settings.groq_tokens_per_minute,
                    )
                    if ctx.get("redis")
                    else FakeRateLimiter()
                )
                cache = ctx.get("cache") or (
                    RedisReviewCache(redis_client=ctx.get("redis"))
                    if ctx.get("redis")
                    else FakeReviewCache()
                )

                async with session_factory() as session:
                    graph_output = await review_diff(
                        files=reviewable,
                        repo=repo_full_name,
                        commit_sha=head_sha,
                        pr_number=pr_number,
                        session=session,
                        embedder=embedder,
                        llm=llm,
                        rate_limiter=rate_limiter,
                        cache=cache,
                        max_diff_tokens_per_call=settings.max_diff_tokens_per_call,
                    )

                # Step 5: Filter comments to valid diff lines
                raw_comments = graph_output.get("comments", [])
                file_patches = {
                    f["filename"]: f.get("patch", "") for f in reviewable
                }
                valid_comments: list[dict[str, Any]] = []

                for comment in raw_comments:
                    c_path = comment.get("path")
                    c_line = comment.get("line")
                    patch = file_patches.get(c_path)
                    if patch and c_line:
                        commentable_lines = parse_diff_commentable_lines(patch)
                        if c_line in commentable_lines:
                            valid_comments.append(comment)
                        else:
                            logger.warning(
                                "Dropping comment for %s at line %s: not in diff hunks",
                                c_path,
                                c_line,
                            )

                # Sort by severity (critical > high > medium > low)
                valid_comments.sort(
                    key=lambda c: SEVERITY_RANK.get(
                        c.get("severity", "low"), 5
                    )
                )

                # Cap at max_comments_per_review
                final_comments = valid_comments[
                    : settings.max_comments_per_review
                ]
                failed_files = graph_output.get("failed_files", [])
                dropped_count = len(raw_comments) - len(valid_comments)

                # Build summary strictly from the comments actually posted, failed files, and skipped files.
                if final_comments:
                    crit = sum(
                        1
                        for c in final_comments
                        if c.get("severity") == "critical"
                    )
                    high = sum(
                        1 for c in final_comments if c.get("severity") == "high"
                    )
                    med = sum(
                        1
                        for c in final_comments
                        if c.get("severity") == "medium"
                    )
                    low = sum(
                        1 for c in final_comments if c.get("severity") == "low"
                    )
                    summary = (
                        f"Argus analyzed {len(reviewable)} file(s) and detected {len(final_comments)} issue(s) "
                        f"({crit} critical, {high} high, {med} medium, {low} low)."
                    )
                    if len(valid_comments) > len(final_comments):
                        summary += f" (Showing top {len(final_comments)} of {len(valid_comments)} valid comments.)"
                elif failed_files or skipped_files:
                    summary = (
                        f"Argus analyzed {len(reviewable)} file(s) and posted 0 issue(s). "
                        "Not all files were reviewed."
                    )
                elif dropped_count > 0:
                    summary = (
                        f"Argus analyzed {len(reviewable)} file(s) and posted 0 issue(s) "
                        f"({dropped_count} out-of-diff comment(s) filtered)."
                    )
                else:
                    summary = (
                        f"Argus analyzed {len(reviewable)} file(s). "
                        "No bugs or security issues detected."
                    )

                if failed_files:
                    summary += (
                        f" (Review incomplete for: {', '.join(failed_files)})"
                    )
                if skipped_files:
                    preview = ", ".join(skipped_files[:10])
                    extra = (
                        f" (+{len(skipped_files) - 10} more)"
                        if len(skipped_files) > 10
                        else ""
                    )
                    summary += f" Skipped {len(skipped_files)} file(s): {preview}{extra}."

                # Map graph comment schema ('message') to GitHub review API schema ('body')
                github_comments = [
                    {
                        "path": c["path"],
                        "line": c["line"],
                        "side": c.get("side", "RIGHT"),
                        "body": c["message"],
                    }
                    for c in final_comments
                ]

                # Step 6: Post ONE review with summary and comments
                review = await client.post_review(
                    repo=repo_full_name,
                    pr_number=pr_number,
                    commit_sha=head_sha,
                    summary=summary,
                    comments=github_comments,
                )
                github_review_id = review.get("id")
                posted_github_review_id = github_review_id
                break
            except PermanentGitHubError as exc:
                if (
                    exc.status_code == 401
                    and auth_attempt == 0
                    and token_acquired
                    and not using_injected_client
                    and auth is not None
                    and installation_id
                    and posted_github_review_id is None
                ):
                    logger.warning(
                        "GitHub returned 401 on ReviewRun %s; dropping cached token for installation %s and retrying once",
                        run_id,
                        installation_id,
                    )
                    auth.invalidate_token(installation_id)
                    if client is not None:
                        await client.close()
                        client = None
                    continue
                raise

        # Step 7: Persist summary and result JSON on the ReviewRun
        async with session_factory() as session:
            run = await session.get(ReviewRun, run_id)
            if run:
                run.github_review_id = github_review_id
                run.summary = summary
                run.result = {
                    "comments": final_comments,
                    "total_detected": len(valid_comments),
                }
                run.status = RunStatus.COMPLETED
                run.updated_at = datetime.now(timezone.utc)
                await session.commit()
                logger.info(
                    "ReviewRun %s completed. GitHub review ID: %s (%s comments posted)",
                    run_id,
                    github_review_id,
                    len(final_comments),
                )

    except PermanentGitHubError as exc:
        logger.error(
            "Permanent failure on ReviewRun %s: %s (no retry)", run_id, exc
        )
        async with session_factory() as session:
            run = await session.get(ReviewRun, run_id)
            if run:
                run.status = RunStatus.FAILED
                run.error = str(exc)
                run.updated_at = datetime.now(timezone.utc)
                await session.commit()

    except (
        RetryableGitHubError,
        RetryableGroqError,
        httpx.TimeoutException,
        httpx.TransportError,
        RedisError,
    ) as exc:
        logger.exception(
            "ReviewRun %s encountered retryable error on attempt %s/5: %s",
            run_id,
            job_try,
            exc,
        )
        if job_try < 5:
            defer_seconds = (job_try ** 2) * 5
            raise Retry(defer=defer_seconds) from exc
        else:
            async with session_factory() as session:
                run = await session.get(ReviewRun, run_id)
                if run:
                    run.status = RunStatus.FAILED
                    run.error = str(exc)
                    run.updated_at = datetime.now(timezone.utc)
                    await session.commit()
                    logger.error(
                        "ReviewRun %s permanently failed after %s attempts",
                        run_id,
                        job_try,
                    )

    except asyncio.CancelledError as exc:
        detail = str(exc)
        reason = (
            f"CancelledError: {detail}"
            if detail
            else "CancelledError: job cancelled or timed out"
        )
        logger.warning(
            "ReviewRun %s cancelled or timed out on attempt %s: %s",
            run_id,
            job_try,
            reason,
        )
        cleanup_task = asyncio.create_task(
            _finalize_interrupted_run(posted_github_review_id, reason)
        )
        try:
            await asyncio.shield(cleanup_task)
        except Exception:
            logger.exception(
                "Failed to finalize ReviewRun %s after cancellation", run_id
            )
        raise

    except Exception as exc:
        logger.exception(
            "Unexpected non-retryable failure on ReviewRun %s (no retry): %s",
            run_id,
            exc,
        )
        await _finalize_interrupted_run(
            posted_github_review_id, f"{type(exc).__name__}: {exc}"
        )
    finally:
        if client is not None and not ctx.get("github_client"):
            await client.close()


async def sweep_stale_runs(ctx: dict[str, Any]) -> dict[str, int]:
    """Periodic sweeper for stuck running, queued, and enqueue_failed runs.

    1. Marks runs stuck in 'running' past job_timeout as 'failed' (unless
       github_review_id is already set, in which case they are marked 'completed').
    2. Re-queues runs stuck in 'enqueue_failed' using _job_id=str(run.id)
       (never re-queuing runs that already have a github_review_id).
    3. Handles runs stuck in 'queued' past job_timeout:
       - If github_review_id is already set, marks 'completed' without re-queuing.
       - Re-enqueues with _job_id=str(run.id) so waiting jobs are not duplicated.
       - If enqueue_job returns None and no job is pending or running in Redis,
         marks the run 'failed' with a clear error instead of leaving it 'queued'.
    """
    settings = get_settings()
    session_factory: async_sessionmaker[AsyncSession] | None = ctx.get(
        "session_factory"
    )
    temp_engine: AsyncEngine | None = None
    if session_factory is None:
        temp_engine, session_factory = create_engine_and_sessionmaker(
            settings.database_url
        )

    redis = ctx.get("redis")
    timeout_s = (
        ctx["job_timeout"]
        if ctx.get("job_timeout") is not None
        else settings.job_timeout
    )
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=timeout_s)

    marked_failed = 0
    completed_existing = 0
    requeued = 0

    try:
        # 1. Mark stale 'running' runs as failed (or completed if review already posted)
        async with session_factory() as session:
            stale_stmt = select(ReviewRun).where(
                ReviewRun.status == RunStatus.RUNNING,
                ReviewRun.updated_at < cutoff,
            )
            stale_runs = (await session.scalars(stale_stmt)).all()
            for run in stale_runs:
                if run.github_review_id is not None:
                    logger.info(
                        "Sweeper marking ReviewRun %s completed (already has GitHub review %s)",
                        run.id,
                        run.github_review_id,
                    )
                    run.status = RunStatus.COMPLETED
                    run.updated_at = now
                    completed_existing += 1
                else:
                    logger.warning(
                        "Sweeper marking ReviewRun %s failed (stuck in running past %ss timeout)",
                        run.id,
                        timeout_s,
                    )
                    run.status = RunStatus.FAILED
                    run.error = (
                        f"Timed out: stuck in running for more than {timeout_s}s"
                    )
                    run.updated_at = now
                    marked_failed += 1
            if stale_runs:
                await session.commit()

        # 2. Re-queue 'enqueue_failed' runs (never if github_review_id is already set)
        if redis is None:
            logger.warning(
                "Sweeper has no redis pool in ctx; skipping enqueue_failed re-queue"
            )
        else:
            async with session_factory() as session:
                failed_stmt = select(
                    ReviewRun.id, ReviewRun.github_review_id
                ).where(ReviewRun.status == RunStatus.ENQUEUE_FAILED)
                failed_rows = (await session.execute(failed_stmt)).all()

            for failed_run_id, existing_review_id in failed_rows:
                if existing_review_id is not None:
                    async with session_factory() as session:
                        run = await session.get(ReviewRun, failed_run_id)
                        if run and run.status == RunStatus.ENQUEUE_FAILED:
                            logger.info(
                                "Sweeper marking enqueue_failed ReviewRun %s completed (already has GitHub review %s)",
                                run.id,
                                run.github_review_id,
                            )
                            run.status = RunStatus.COMPLETED
                            run.updated_at = now
                            await session.commit()
                            completed_existing += 1
                    continue

                job_id = str(failed_run_id)
                try:
                    job = await redis.enqueue_job(
                        "review_pull_request",
                        failed_run_id,
                        _job_id=job_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Sweeper failed to re-queue ReviewRun %s: %s",
                        failed_run_id,
                        exc,
                    )
                    continue

                if job is None:
                    queue_name = getattr(
                        redis, "default_queue_name", default_queue_name
                    )
                    try:
                        in_progress = bool(
                            await redis.exists(in_progress_key_prefix + job_id)
                        )
                        queued_score = await redis.zscore(queue_name, job_id)
                        has_job_key = bool(
                            await redis.exists(job_key_prefix + job_id)
                        )
                        has_result = bool(
                            await redis.exists(result_key_prefix + job_id)
                        )
                    except Exception as exc:
                        logger.warning(
                            "Sweeper could not inspect Redis state for enqueue_failed ReviewRun %s: %s",
                            failed_run_id,
                            exc,
                        )
                        continue

                    if not (
                        in_progress
                        or (queued_score is not None and has_job_key)
                    ):
                        error_msg = (
                            "Enqueue failed: enqueue_job returned None "
                            "(result key already exists in Redis, no pending or running job)"
                            if has_result
                            else "Enqueue failed: enqueue_job returned None "
                            "and no pending or running job found in Redis"
                        )
                        async with session_factory() as session:
                            run = await session.get(ReviewRun, failed_run_id)
                            if not run or run.status != RunStatus.ENQUEUE_FAILED:
                                continue
                            if run.github_review_id is not None:
                                run.status = RunStatus.COMPLETED
                                run.updated_at = datetime.now(timezone.utc)
                                await session.commit()
                                completed_existing += 1
                                continue
                            logger.warning(
                                "Sweeper marking enqueue_failed ReviewRun %s failed: %s",
                                run.id,
                                error_msg,
                            )
                            run.status = RunStatus.FAILED
                            run.error = error_msg
                            run.updated_at = datetime.now(timezone.utc)
                            await session.commit()
                            marked_failed += 1
                        continue

                async with session_factory() as session:
                    run = await session.get(ReviewRun, failed_run_id)
                    if (
                        run
                        and run.status == RunStatus.ENQUEUE_FAILED
                        and run.github_review_id is None
                    ):
                        run.status = RunStatus.QUEUED
                        run.error = None
                        run.updated_at = datetime.now(timezone.utc)
                        await session.commit()
                        requeued += 1
                        logger.info("Sweeper re-queued ReviewRun %s", run.id)

            # 3. Handle runs stuck in 'queued' past job_timeout
            async with session_factory() as session:
                stale_queued_stmt = select(
                    ReviewRun.id, ReviewRun.github_review_id
                ).where(
                    ReviewRun.status == RunStatus.QUEUED,
                    ReviewRun.updated_at < cutoff,
                )
                stale_queued_rows = (
                    await session.execute(stale_queued_stmt)
                ).all()

            queue_name = getattr(redis, "default_queue_name", default_queue_name)
            for queued_run_id, existing_review_id in stale_queued_rows:
                if existing_review_id is not None:
                    async with session_factory() as session:
                        run = await session.get(ReviewRun, queued_run_id)
                        if run and run.status == RunStatus.QUEUED:
                            logger.info(
                                "Sweeper marking queued ReviewRun %s completed (already has GitHub review %s)",
                                run.id,
                                run.github_review_id,
                            )
                            run.status = RunStatus.COMPLETED
                            run.updated_at = datetime.now(timezone.utc)
                            await session.commit()
                            completed_existing += 1
                    continue

                job_id = str(queued_run_id)
                try:
                    job = await redis.enqueue_job(
                        "review_pull_request",
                        queued_run_id,
                        _job_id=job_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Sweeper failed to re-enqueue stale queued ReviewRun %s: %s",
                        queued_run_id,
                        exc,
                    )
                    continue

                if job is not None:
                    async with session_factory() as session:
                        run = await session.get(ReviewRun, queued_run_id)
                        if (
                            run
                            and run.status == RunStatus.QUEUED
                            and run.github_review_id is None
                        ):
                            run.updated_at = datetime.now(timezone.utc)
                            await session.commit()
                            requeued += 1
                            logger.info(
                                "Sweeper re-enqueued stale queued ReviewRun %s",
                                run.id,
                            )
                    continue

                # enqueue_job returned None: verify whether a job is still pending or running
                try:
                    in_progress = bool(
                        await redis.exists(in_progress_key_prefix + job_id)
                    )
                    queued_score = await redis.zscore(queue_name, job_id)
                    has_job_key = bool(
                        await redis.exists(job_key_prefix + job_id)
                    )
                    has_result = bool(
                        await redis.exists(result_key_prefix + job_id)
                    )
                except Exception as exc:
                    logger.warning(
                        "Sweeper could not inspect Redis state for stale queued ReviewRun %s: %s",
                        queued_run_id,
                        exc,
                    )
                    continue

                is_pending_or_running = in_progress or (
                    queued_score is not None and has_job_key
                )
                if is_pending_or_running:
                    logger.info(
                        "Sweeper leaving stale queued ReviewRun %s queued (job still pending or running in Redis)",
                        queued_run_id,
                    )
                    continue

                error_msg = (
                    f"Stuck in queued past {timeout_s}s: enqueue_job returned None "
                    "(result key already exists in Redis, no pending or running job)"
                    if has_result
                    else f"Stuck in queued past {timeout_s}s: enqueue_job returned None "
                    "and no pending or running job found in Redis"
                )
                async with session_factory() as session:
                    run = await session.get(ReviewRun, queued_run_id)
                    if not run or run.status != RunStatus.QUEUED:
                        continue
                    if run.github_review_id is not None:
                        run.status = RunStatus.COMPLETED
                        run.updated_at = datetime.now(timezone.utc)
                        await session.commit()
                        completed_existing += 1
                        continue
                    logger.warning(
                        "Sweeper marking stale queued ReviewRun %s failed: %s",
                        run.id,
                        error_msg,
                    )
                    run.status = RunStatus.FAILED
                    run.error = error_msg
                    run.updated_at = datetime.now(timezone.utc)
                    await session.commit()
                    marked_failed += 1
    finally:
        if temp_engine is not None:
            await temp_engine.dispose()

    return {
        "marked_failed": marked_failed,
        "completed_existing": completed_existing,
        "requeued": requeued,
    }


async def startup(ctx: dict[str, Any]) -> None:
    """Initialize resources for the arq worker process."""
    settings = get_settings()
    engine, sessionmaker = create_engine_and_sessionmaker(settings.database_url)
    ctx["engine"] = engine
    ctx["session_factory"] = sessionmaker
    logger.info("Worker started with database connection")


async def shutdown(ctx: dict[str, Any]) -> None:
    """Clean up worker resources."""
    engine: AsyncEngine = ctx.get("engine")
    if engine:
        await engine.dispose()
        logger.info("Worker database connection closed")


class WorkerSettings:
    """Configuration class consumed by the arq CLI command."""

    functions = [review_pull_request]
    cron_jobs = [
        cron(
            sweep_stale_runs,
            minute=set(range(0, 60, 5)),
            second=0,
            run_at_startup=True,
            timeout=60,
        )
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_tries = 5
    job_timeout = get_settings().job_timeout
