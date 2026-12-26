"""Async Groq LLM client using httpx with JSON mode support and error classification.

Reasoning-token note (openai/gpt-oss-120b):
  This model defaults to reasoning_format="raw", which injects <think>…</think> tags
  directly into the content string, breaking JSON mode (Groq returns HTTP 400).
  We always send reasoning_format="parsed" so the reasoning chain lands in
  message.reasoning (a separate field) while message.content holds clean JSON.
  The parsed reasoning field is intentionally discarded; we only use content.
"""

import asyncio
import logging
import re
from typing import Any, Optional, Protocol
import httpx

from argus.github.errors import parse_retry_after

logger = logging.getLogger(__name__)

# Models that require reasoning_format="parsed" when JSON mode is requested.
# Without it Groq rejects the request with HTTP 400 (raw think-tags conflict
# with JSON mode).  We detect by prefix so sub-variants are covered automatically.
_REASONING_MODEL_PREFIXES = ("openai/gpt-oss",)


class RetryableGroqError(Exception):
    """Raised when Groq returns temporary failures (HTTP 429 rate limit or 5xx server errors)."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        retry_after: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after


class PermanentGroqError(Exception):
    """Raised on non-retryable client errors (HTTP 400, 401 bad API key, 404)."""
    pass


class LLMClient(Protocol):
    """Protocol for LLM chat completion clients."""

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        """Submit chat completion messages and return text response."""
        ...


class GroqClient:
    """Async client communicating with the Groq OpenAI-compatible API."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        base_url: str = "https://api.groq.com/openai/v1/chat/completions",
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        # Detect whether this model uses a separate reasoning field.
        # openai/gpt-oss-* uses chain-of-thought tokens that must be routed to
        # the parsed field (not inlined into content) when JSON mode is active.
        self._needs_parsed_reasoning = any(
            model.startswith(p) for p in _REASONING_MODEL_PREFIXES
        )
        self.base_url = base_url
        self._custom_client = client is not None
        self._client = client or httpx.AsyncClient(timeout=60.0)

    async def close(self) -> None:
        """Close the underlying HTTP client if locally instantiated."""
        if not self._custom_client:
            await self._client.aclose()

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        """Send chat messages to Groq and return the string content.

        For reasoning models (openai/gpt-oss-*) we always set
        reasoning_format="parsed" when json_mode is True.  This keeps the
        chain-of-thought tokens out of the content string so that JSON mode
        does not get confused by <think> tags.
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
            if self._needs_parsed_reasoning:
                # "parsed" routes reasoning to message.reasoning; content stays clean JSON.
                payload["reasoning_format"] = "parsed"

        response = None
        for attempt in range(5):
            response = await self._client.post(self.base_url, headers=headers, json=payload)
            if response.status_code == 429:
                retry_after_hdr = response.headers.get("Retry-After")
                parsed_retry = parse_retry_after(retry_after_hdr)
                if parsed_retry is not None:
                    retry_after = float(parsed_retry)
                else:
                    try:
                        retry_after = float(retry_after_hdr) if retry_after_hdr else 4.0
                    except (ValueError, TypeError):
                        retry_after = 4.0
                try:
                    err_msg = response.json().get("error", {}).get("message", "")
                    m = re.search(r"try again in ([\d\.]+)s", err_msg)
                    if m:
                        retry_after = max(retry_after, float(m.group(1)) + 0.5)
                except Exception:
                    pass
                logger.warning(
                    "Groq rate limit hit (429). Sleeping for %.2fs before retry (attempt %d/5)...",
                    retry_after,
                    attempt + 1,
                )
                await asyncio.sleep(retry_after)
                continue
            break

        assert response is not None
        if response.status_code in (429, 500, 502, 503, 504):
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            raise RetryableGroqError(
                f"Groq API error ({response.status_code}): {response.text}",
                status_code=response.status_code,
                retry_after=retry_after,
            )

        if not response.is_success:
            raise PermanentGroqError(
                f"Groq API client error ({response.status_code}): {response.text}"
            )

        data = response.json()
        return data["choices"][0]["message"]["content"]


class FakeGroqClient:
    """Configurable fake LLM client for unit tests."""

    def __init__(
        self,
        responses: Optional[list[str]] = None,
        default_response: str = '{"comments": []}',
    ) -> None:
        self.responses = list(responses) if responses else []
        self.default_response = default_response
        self.calls: list[dict[str, Any]] = []

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        self.calls.append({
            "messages": messages,
            "temperature": temperature,
            "json_mode": json_mode,
        })
        if self.responses:
            return self.responses.pop(0)
        return self.default_response
