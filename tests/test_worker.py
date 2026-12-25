"""Tests for arq worker background task: status transitions, retry backoff, and final failure."""

import asyncio
from datetime import datetime, timedelta, timezone
import logging
from typing import Any
from unittest.mock import patch
from arq.jobs import serialize_job
from arq.utils import timestamp_ms
from arq.worker import (
    Retry,
    Worker,
    in_progress_key_prefix,
    job_key_prefix,
)
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.db.models import ReviewRun, RunStatus
from argus.github.errors import RetryableGitHubError
from argus.indexing.embeddings import FakeEmbedder
from argus.queue.worker import (
    WorkerSettings,
    review_pull_request,
    sweep_stale_runs,
)
from argus.review.llm import FakeGroqClient, RetryableGroqError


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


class _FakeArqPipe:
    def __init__(self, store: dict[str, Any], zset: dict[str, int]) -> None:
        self.store = store
        self.zset = zset
        self.cmds: list[tuple[Any, ...]] = []

    async def __aenter__(self) -> "_FakeArqPipe":
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    def get(self, key: str) -> "_FakeArqPipe":
        self.cmds.append(("get", key))
        return self

    def incr(self, key: str) -> "_FakeArqPipe":
        self.cmds.append(("incr", key))
        return self

    def expire(self, key: str, ttl: int) -> "_FakeArqPipe":
        self.cmds.append(("expire", key, ttl))
        return self

    def zrem(self, key: str, member: str) -> "_FakeArqPipe":
        self.cmds.append(("zrem", key, member))
        return self

    def delete(self, *keys: str) -> "_FakeArqPipe":
        self.cmds.append(("delete", keys))
        return self

    def set(self, key: str, val: Any, px: Any = None) -> "_FakeArqPipe":
        self.cmds.append(("set", key, val, px))
        return self

    def zincrby(self, key: str, score: int, member: str) -> "_FakeArqPipe":
        self.cmds.append(("zincrby", key, score, member))
        return self

    def pexpire(self, key: str, ms: int) -> "_FakeArqPipe":
        self.cmds.append(("pexpire", key, ms))
        return self

    async def execute(self) -> list[Any]:
        out: list[Any] = []
        for cmd in self.cmds:
            op = cmd[0]
            if op == "get":
                out.append(self.store.get(cmd[1]))
            elif op == "incr":
                val = int(self.store.get(cmd[1], 0)) + 1
                self.store[cmd[1]] = val
                out.append(val)
            elif op == "expire":
                out.append(True)
            elif op == "zrem":
                self.zset.pop(cmd[2], None)
                out.append(1)
            elif op == "delete":
                for key in cmd[1]:
                    self.store.pop(key, None)
                out.append(1)
            elif op == "set":
                self.store[cmd[1]] = cmd[2]
                out.append(True)
            elif op == "zincrby":
                self.zset[cmd[3]] = self.zset.get(cmd[3], 0) + cmd[2]
                out.append(self.zset[cmd[3]])
            elif op == "pexpire":
                out.append(True)
        return out


class _FakeArqPool:
    def __init__(self, store: dict[str, Any], zset: dict[str, int]) -> None:
        self.store = store
        self.zset = zset

    def pipeline(self, transaction: bool = True) -> _FakeArqPipe:
        return _FakeArqPipe(self.store, self.zset)

    async def setex(self, key: str, ttl: int, val: Any) -> None:
        self.store[key] = val

    async def close(self, close_connection_pool: bool = True) -> None:
        pass


@pytest.mark.asyncio
async def test_worker_arq_job_timeout_marks_run_failed(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """When arq cancels a sleeping job on job_timeout, the run transitions to failed (not stuck running)."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=14,
            head_sha="ee" * 20,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    async def sleepy_hook(_run_id: int) -> None:
        await asyncio.sleep(5)

    now_ms = timestamp_ms()
    job_id = str(run_id)
    store: dict[str, Any] = {
        job_key_prefix + job_id: serialize_job(
            "review_pull_request", (run_id,), {}, 1, now_ms
        ),
        in_progress_key_prefix + job_id: b"1",
    }
    zset = {job_id: now_ms}
    worker = Worker(
        functions=[review_pull_request],
        redis_pool=_FakeArqPool(store, zset),  # type: ignore[arg-type]
        job_timeout=0.15,
        max_tries=5,
        handle_signals=False,
        ctx={
            "session_factory": sessionmaker,
            "review_hook": sleepy_hook,
        },
    )

    await worker.run_job(job_id, now_ms)

    assert worker.jobs_failed == 1
    assert worker.jobs_retried == 0
    assert zset == {}

    async with sessionmaker() as session:
        updated = await session.get(ReviewRun, run_id)
        assert updated is not None
        assert updated.status == RunStatus.FAILED
        assert updated.attempts == 1
        assert updated.error is not None
        assert "cancelled or timed out" in updated.error


@pytest.mark.asyncio
async def test_worker_cancelled_task_marks_run_failed(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Direct task cancellation never leaves a review run stuck in running."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=15,
            head_sha="ff" * 20,
            status=RunStatus.QUEUED,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    started = asyncio.Event()

    async def blocking_hook(_run_id: int) -> None:
        started.set()
        await asyncio.sleep(10)

    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
        "review_hook": blocking_hook,
    }
    task = asyncio.create_task(review_pull_request(ctx, run_id))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    async with sessionmaker() as session:
        updated = await session.get(ReviewRun, run_id)
        assert updated is not None
        assert updated.status == RunStatus.FAILED
        assert updated.error is not None
        assert "cancelled or timed out" in updated.error


@pytest.mark.asyncio
async def test_worker_cancelled_after_post_preserves_review_id(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """If cancelled after post_review returns an ID, save github_review_id and mark completed."""
    _, sessionmaker = test_db

    async with sessionmaker() as session:
        run = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=16,
            head_sha="11" * 20,
            status=RunStatus.QUEUED,
            installation_id=555,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    class _CancelOnFinalGetClient:
        def __init__(self) -> None:
            self.posted = 0

        async def get_pull_request(self, repo: str, pr_number: int) -> dict[str, Any]:
            return {"draft": False, "title": "Test", "head_sha": "11" * 20}

        async def get_pull_request_files(
            self, repo: str, pr_number: int
        ) -> list[dict[str, Any]]:
            return [
                {
                    "filename": "app/main.py",
                    "status": "modified",
                    "patch": "@@ -1 +1 @@\n+x = 1",
                }
            ]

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
            self.posted += 1
            return {"id": 98765}

    fake_client = _CancelOnFinalGetClient()
    ctx = {
        "job_try": 1,
        "session_factory": sessionmaker,
        "github_client": fake_client,
        "embedder": FakeEmbedder(),
        "llm": FakeGroqClient(),
    }

    original_get = AsyncSession.get
    get_calls = 0

    async def cancel_on_step7_get(self: AsyncSession, entity: Any, ident: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal get_calls
        get_calls += 1
        # Call 1 loads the run in Step 1; call 2 loads it in Step 7 after post_review.
        if get_calls == 2:
            raise asyncio.CancelledError("cancelled during persist")
        return await original_get(self, entity, ident, *args, **kwargs)

    with patch.object(AsyncSession, "get", cancel_on_step7_get):
        with pytest.raises(asyncio.CancelledError):
            await review_pull_request(ctx, run_id)

    assert fake_client.posted == 1
    async with sessionmaker() as session:
        updated = await session.get(ReviewRun, run_id)
        assert updated is not None
        assert updated.status == RunStatus.COMPLETED
        assert updated.github_review_id == 98765
        assert updated.error is None


@pytest.mark.asyncio
async def test_sweep_stale_runs_marks_stuck_failed_and_requeues(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Sweeper fails stale running runs, preserves reviewed runs, and safely re-queues enqueue_failed."""
    _, sessionmaker = test_db
    now = datetime.now(timezone.utc)
    stale_time = now - timedelta(seconds=1000)
    recent_time = now - timedelta(seconds=60)

    async with sessionmaker() as session:
        stale_running = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=21,
            head_sha="21" * 20,
            status=RunStatus.RUNNING,
            updated_at=stale_time,
        )
        stale_running_with_review = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=22,
            head_sha="22" * 20,
            status=RunStatus.RUNNING,
            github_review_id=55501,
            updated_at=stale_time,
        )
        recent_running = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=23,
            head_sha="23" * 20,
            status=RunStatus.RUNNING,
            updated_at=recent_time,
        )
        enqueue_failed_ok = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=24,
            head_sha="24" * 20,
            status=RunStatus.ENQUEUE_FAILED,
            error="Enqueue failure: redis down",
            updated_at=stale_time,
        )
        enqueue_failed_with_review = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=25,
            head_sha="25" * 20,
            status=RunStatus.ENQUEUE_FAILED,
            github_review_id=55502,
            error="Enqueue failure: stale error",
            updated_at=stale_time,
        )
        enqueue_failed_error = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=26,
            head_sha="26" * 20,
            status=RunStatus.ENQUEUE_FAILED,
            error="Enqueue failure: transient",
            updated_at=stale_time,
        )
        session.add_all(
            [
                stale_running,
                stale_running_with_review,
                recent_running,
                enqueue_failed_ok,
                enqueue_failed_with_review,
                enqueue_failed_error,
            ]
        )
        await session.commit()
        ids = {
            "stale": stale_running.id,
            "stale_reviewed": stale_running_with_review.id,
            "recent": recent_running.id,
            "requeue_ok": enqueue_failed_ok.id,
            "requeue_reviewed": enqueue_failed_with_review.id,
            "requeue_err": enqueue_failed_error.id,
        }

    enqueued: list[tuple[str, tuple[Any, ...], str | None]] = []

    class _SelectiveFakeRedis:
        async def enqueue_job(
            self,
            function: str,
            *args: Any,
            _job_id: str | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            if args and args[0] == ids["requeue_err"]:
                raise RuntimeError("Simulated transient Redis error")
            enqueued.append((function, args, _job_id))
            return {"function": function, "args": args, "job_id": _job_id}

    ctx = {
        "session_factory": sessionmaker,
        "redis": _SelectiveFakeRedis(),
        "job_timeout": 900,
    }
    summary = await sweep_stale_runs(ctx)

    assert summary == {
        "marked_failed": 1,
        "completed_existing": 2,
        "requeued": 1,
    }
    assert enqueued == [
        ("review_pull_request", (ids["requeue_ok"],), str(ids["requeue_ok"]))
    ]

    async with sessionmaker() as session:
        r_stale = await session.get(ReviewRun, ids["stale"])
        r_stale_rev = await session.get(ReviewRun, ids["stale_reviewed"])
        r_recent = await session.get(ReviewRun, ids["recent"])
        r_ok = await session.get(ReviewRun, ids["requeue_ok"])
        r_rev = await session.get(ReviewRun, ids["requeue_reviewed"])
        r_err = await session.get(ReviewRun, ids["requeue_err"])

        assert r_stale is not None and r_stale.status == RunStatus.FAILED
        assert r_stale.error is not None and "900s" in r_stale.error

        assert r_stale_rev is not None and r_stale_rev.status == RunStatus.COMPLETED
        assert r_stale_rev.github_review_id == 55501

        assert r_recent is not None and r_recent.status == RunStatus.RUNNING

        assert r_ok is not None and r_ok.status == RunStatus.QUEUED
        assert r_ok.error is None

        assert r_rev is not None and r_rev.status == RunStatus.COMPLETED
        assert r_rev.github_review_id == 55502

        assert r_err is not None and r_err.status == RunStatus.ENQUEUE_FAILED


def test_worker_settings_registers_sweeper_cron() -> None:
    """WorkerSettings registers sweep_stale_runs as a periodic cron job."""
    assert any(
        cj.coroutine is sweep_stale_runs for cj in WorkerSettings.cron_jobs
    )


@pytest.mark.asyncio
async def test_sweep_stale_queued_runs(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Sweeper re-enqueues stale queued runs, respects pending/running/reviewed guards, and fails orphaned ones."""
    _, sessionmaker = test_db
    now = datetime.now(timezone.utc)
    stale_time = now - timedelta(seconds=1000)
    recent_time = now - timedelta(seconds=60)

    async with sessionmaker() as session:
        q_requeue = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=31,
            head_sha="31" * 20,
            status=RunStatus.QUEUED,
            updated_at=stale_time,
        )
        q_recent = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=32,
            head_sha="32" * 20,
            status=RunStatus.QUEUED,
            updated_at=recent_time,
        )
        q_reviewed = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=33,
            head_sha="33" * 20,
            status=RunStatus.QUEUED,
            github_review_id=66601,
            updated_at=stale_time,
        )
        q_pending = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=34,
            head_sha="34" * 20,
            status=RunStatus.QUEUED,
            updated_at=stale_time,
        )
        q_running = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=35,
            head_sha="35" * 20,
            status=RunStatus.QUEUED,
            updated_at=stale_time,
        )
        q_result_only = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=36,
            head_sha="36" * 20,
            status=RunStatus.QUEUED,
            updated_at=stale_time,
        )
        q_orphan_none = ReviewRun(
            repo_full_name="octocat/Hello-World",
            pr_number=37,
            head_sha="37" * 20,
            status=RunStatus.QUEUED,
            updated_at=stale_time,
        )
        session.add_all(
            [
                q_requeue,
                q_recent,
                q_reviewed,
                q_pending,
                q_running,
                q_result_only,
                q_orphan_none,
            ]
        )
        await session.commit()
        ids = {
            "requeue": q_requeue.id,
            "recent": q_recent.id,
            "reviewed": q_reviewed.id,
            "pending": q_pending.id,
            "running": q_running.id,
            "result_only": q_result_only.id,
            "orphan_none": q_orphan_none.id,
        }

    # Simulated Redis state for arq keys
    redis_keys: set[str] = {
        f"arq:job:{ids['pending']}",
        f"arq:in-progress:{ids['running']}",
        f"arq:result:{ids['result_only']}",
    }
    queue_zset: dict[str, int] = {str(ids["pending"]): 123456}
    enqueue_calls: list[tuple[str, tuple[Any, ...], str | None]] = []

    class _QueuedTestRedis:
        default_queue_name = "arq:queue"

        async def enqueue_job(
            self,
            function: str,
            *args: Any,
            _job_id: str | None = None,
            **kwargs: Any,
        ) -> dict[str, Any] | None:
            enqueue_calls.append((function, args, _job_id))
            run_id = args[0]
            if run_id in {
                ids["pending"],
                ids["running"],
                ids["result_only"],
                ids["orphan_none"],
            }:
                return None
            return {"function": function, "args": args, "job_id": _job_id}

        async def exists(self, *keys: str) -> int:
            return sum(1 for k in keys if k in redis_keys)

        async def zscore(self, name: str, member: str) -> int | None:
            if name == self.default_queue_name:
                return queue_zset.get(member)
            return None

    ctx = {
        "session_factory": sessionmaker,
        "redis": _QueuedTestRedis(),
        "job_timeout": 900,
    }
    summary = await sweep_stale_runs(ctx)

    assert summary == {
        "marked_failed": 2,
        "completed_existing": 1,
        "requeued": 1,
    }

    # Recent and already-reviewed runs must never be enqueued
    enqueued_ids = {call[2] for call in enqueue_calls}
    assert str(ids["recent"]) not in enqueued_ids
    assert str(ids["reviewed"]) not in enqueued_ids
    # Every enqueue uses _job_id == str(run_id)
    assert all(call[0] == "review_pull_request" for call in enqueue_calls)
    assert all(call[2] == str(call[1][0]) for call in enqueue_calls)

    async with sessionmaker() as session:
        r_requeue = await session.get(ReviewRun, ids["requeue"])
        r_recent = await session.get(ReviewRun, ids["recent"])
        r_reviewed = await session.get(ReviewRun, ids["reviewed"])
        r_pending = await session.get(ReviewRun, ids["pending"])
        r_running = await session.get(ReviewRun, ids["running"])
        r_result = await session.get(ReviewRun, ids["result_only"])
        r_orphan = await session.get(ReviewRun, ids["orphan_none"])

        assert r_requeue is not None and r_requeue.status == RunStatus.QUEUED
        # updated_at was refreshed after successful re-enqueue
        refreshed_at = (
            r_requeue.updated_at.replace(tzinfo=timezone.utc)
            if r_requeue.updated_at.tzinfo is None
            else r_requeue.updated_at
        )
        assert refreshed_at > stale_time

        assert r_recent is not None and r_recent.status == RunStatus.QUEUED
        assert r_reviewed is not None and r_reviewed.status == RunStatus.COMPLETED
        assert r_reviewed.github_review_id == 66601

        assert r_pending is not None and r_pending.status == RunStatus.QUEUED
        assert r_pending.error is None

        assert r_running is not None and r_running.status == RunStatus.QUEUED
        assert r_running.error is None

        assert r_result is not None and r_result.status == RunStatus.FAILED
        assert r_result.error is not None
        assert "enqueue_job returned None" in r_result.error
        assert "result key" in r_result.error

        assert r_orphan is not None and r_orphan.status == RunStatus.FAILED
        assert r_orphan.error is not None
        assert "enqueue_job returned None" in r_orphan.error
        assert "no pending or running job" in r_orphan.error
