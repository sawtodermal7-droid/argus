"""Rate limiter using fixed-window Redis counters for requests and token budgets."""

import asyncio
import logging
import time
from typing import Any, Optional, Protocol

from argus.review.llm import RetryableGroqError

logger = logging.getLogger(__name__)


class RateLimiter(Protocol):
    """Protocol for API rate limiters."""

    async def acquire(self, estimated_tokens: int) -> None:
        """Block or wait until request and token quotas are available."""
        ...


class RedisRateLimiter:
    """Fixed-window Redis rate limiter tracking requests and tokens per 60-second window.

    When the quota is exceeded, sleeps until the window resets (bounded by max_wait_seconds).
    If the quota is still unavailable after waiting, raises a RetryableGroqError.
    """

    def __init__(
        self,
        redis_client: Any,
        max_requests_per_minute: int = 25,
        max_tokens_per_minute: int = 6000,
        max_wait_seconds: float = 60.0,
    ) -> None:
        self.redis = redis_client
        self.max_rpm = max_requests_per_minute
        self.max_tpm = max_tokens_per_minute
        self.max_wait_seconds = max_wait_seconds

    async def acquire(self, estimated_tokens: int) -> None:
        """Acquire quota for one request and estimated_tokens, waiting if throttled."""
        start_time = time.time()

        while True:
            now = time.time()
            elapsed = now - start_time
            if elapsed >= self.max_wait_seconds:
                raise RetryableGroqError(
                    f"Rate limit wait exceeded maximum window ({self.max_wait_seconds}s)",
                    status_code=429,
                )

            window = int(now // 60)
            req_key = f"argus:ratelimit:req:{window}"
            tok_key = f"argus:ratelimit:tok:{window}"

            # Query current counters
            pipe = self.redis.pipeline()
            pipe.get(req_key)
            pipe.get(tok_key)
            results = await pipe.execute()

            current_req = int(results[0]) if results[0] else 0
            current_tok = int(results[1]) if results[1] else 0

            # Check if quotas would be exceeded
            if (current_req + 1 > self.max_rpm) or (current_tok + estimated_tokens > self.max_tpm):
                # Calculate sleep duration until window roll-over
                seconds_to_reset = 60.0 - (now % 60) + 0.1
                wait_time = min(seconds_to_reset, self.max_wait_seconds - elapsed)
                logger.info(
                    "Groq rate limit reached (req=%s/%s, tok=%s/%s). Waiting %0.1fs for window reset.",
                    current_req,
                    self.max_rpm,
                    current_tok,
                    self.max_tpm,
                    wait_time,
                )
                await asyncio.sleep(wait_time)
                continue

            # Atomically increment counters
            pipe = self.redis.pipeline()
            pipe.incrby(req_key, 1)
            pipe.expire(req_key, 65)
            pipe.incrby(tok_key, estimated_tokens)
            pipe.expire(tok_key, 65)
            await pipe.execute()
            return


class FakeRateLimiter:
    """In-memory rate limiter for isolated testing without Redis."""

    def __init__(
        self,
        max_requests: int = 25,
        max_tokens: int = 6000,
        always_throttle: bool = False,
    ) -> None:
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.always_throttle = always_throttle
        self.request_count = 0
        self.token_count = 0

    async def acquire(self, estimated_tokens: int) -> None:
        if self.always_throttle:
            raise RetryableGroqError("Simulated rate limit exceeded", status_code=429)

        self.request_count += 1
        self.token_count += estimated_tokens
