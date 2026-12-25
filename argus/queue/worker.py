"""Background worker tasks and configuration using arq."""

import logging
from datetime import datetime, timezone
from typing import Any
from arq.connections import RedisSettings
from arq.worker import Retry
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

    # Step 2: Execute GitHub interaction and AI review flow
    client: GitHubClient | None = None
    try:
        # Check test hook
        await execute_review_placeholder(ctx, run_id)

        # GitHub client initialization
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

            auth: GitHubAuth = ctx.get("github_auth") or GitHubAuth(
                app_id=settings.github_app_id,
                private_key_path=settings.github_private_key_path,
            )
            token = await auth.get_installation_token(installation_id)
            client = GitHubClient(token=token)

        # Fetch PR metadata
        pr_info = await client.get_pull_request(repo_full_name, pr_number)
        if pr_info.get("draft"):
            logger.info("PR %s#%s is draft. Skipping review.", repo_full_name, pr_number)
            async with session_factory() as session:
                run = await session.get(ReviewRun, run_id)
                if run:
                    run.status = RunStatus.COMPLETED
                    run.updated_at = datetime.now(timezone.utc)
                    await session.commit()
            return

        # Fetch PR files and filter reviewable files
        files = await client.get_pull_request_files(repo_full_name, pr_number)
        reviewable = filter_reviewable_files(
            files, max_patch_size=settings.max_patch_size
        )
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
            GroqClient(api_key=settings.groq_api_key, model=settings.groq_model)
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
        file_patches = {f["filename"]: f.get("patch", "") for f in reviewable}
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
            key=lambda c: SEVERITY_RANK.get(c.get("severity", "low"), 5)
        )

        # Cap at max_comments_per_review
        final_comments = valid_comments[: settings.max_comments_per_review]
        summary = graph_output.get("summary") or "Argus code review completed."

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

    except (RetryableGitHubError, RetryableGroqError) as exc:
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

    except Exception as exc:
        logger.exception(
            "Unexpected non-retryable failure on ReviewRun %s (no retry): %s",
            run_id,
            exc,
        )
        async with session_factory() as session:
            run = await session.get(ReviewRun, run_id)
            if run:
                run.status = RunStatus.FAILED
                run.error = f"{type(exc).__name__}: {exc}"
                run.updated_at = datetime.now(timezone.utc)
                await session.commit()
    finally:
        if client is not None and not ctx.get("github_client"):
            await client.close()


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
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_tries = 5
    job_timeout = get_settings().job_timeout
