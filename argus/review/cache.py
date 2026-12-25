"""Per-file review result cache stored in Redis with 24-hour TTL."""

import hashlib
import json
import logging
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)


def make_cache_key(
    repo: str,
    pr_number: int,
    head_sha: str,
    path: str,
    patch: str,
    prompt_version: str,
) -> str:
    """Generate a deterministic Redis cache key for a file review result."""
    patch_hash = hashlib.sha256(patch.encode("utf-8")).hexdigest()
    return (
        f"argus:review_cache:{repo}:{pr_number}:{head_sha}:{path}:{patch_hash}:{prompt_version}"
    )


class ReviewCache(Protocol):
    """Protocol for per-file review comment caches."""

    async def get(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        path: str,
        patch: str,
        prompt_version: str,
    ) -> Optional[list[dict[str, Any]]]:
        """Retrieve cached review comments if present."""
        ...

    async def set(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        path: str,
        patch: str,
        prompt_version: str,
        comments: list[dict[str, Any]],
        ttl_seconds: int = 86400,
    ) -> None:
        """Store review comments in cache with a TTL (default 24 hours)."""
        ...


class RedisReviewCache:
    """Redis-backed per-file cache storing LLM review results for 24 hours.

    Purpose: If a worker task retries due to a network glitch or timeout on another file,
    already-reviewed files are loaded from cache, saving LLM tokens and API calls.
    """

    def __init__(self, redis_client: Any) -> None:
        self.redis = redis_client

    async def get(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        path: str,
        patch: str,
        prompt_version: str,
    ) -> Optional[list[dict[str, Any]]]:
        """Fetch cached review comments."""
        key = make_cache_key(repo, pr_number, head_sha, path, patch, prompt_version)
        try:
            val = await self.redis.get(key)
            if val is not None:
                logger.info("Cache hit for file %s", path)
                return json.loads(val)
        except Exception as exc:
            logger.warning("Error reading from review cache: %s", exc)
        return None

    async def set(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        path: str,
        patch: str,
        prompt_version: str,
        comments: list[dict[str, Any]],
        ttl_seconds: int = 86400,
    ) -> None:
        """Save review comments to cache."""
        key = make_cache_key(repo, pr_number, head_sha, path, patch, prompt_version)
        try:
            val = json.dumps(comments)
            await self.redis.set(key, val, ex=ttl_seconds)
            logger.info("Cached review comments for %s (TTL: %ss)", path, ttl_seconds)
        except Exception as exc:
            logger.warning("Error writing to review cache: %s", exc)


class FakeReviewCache:
    """In-memory cache for tests."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    async def get(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        path: str,
        patch: str,
        prompt_version: str,
    ) -> Optional[list[dict[str, Any]]]:
        key = make_cache_key(repo, pr_number, head_sha, path, patch, prompt_version)
        if key in self._store:
            self.hits += 1
            return json.loads(self._store[key])
        self.misses += 1
        return None

    async def set(
        self,
        repo: str,
        pr_number: int,
        head_sha: str,
        path: str,
        patch: str,
        prompt_version: str,
        comments: list[dict[str, Any]],
        ttl_seconds: int = 86400,
    ) -> None:
        key = make_cache_key(repo, pr_number, head_sha, path, patch, prompt_version)
        self._store[key] = json.dumps(comments)
