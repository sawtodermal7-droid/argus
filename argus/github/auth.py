"""GitHub App authentication using RS256 JWTs and installation access tokens."""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
import httpx
import jwt

from argus.github.errors import (
    PermanentGitHubError,
    RetryableGitHubError,
    parse_retry_after,
)

logger = logging.getLogger(__name__)


class GitHubAuth:
    """Manages GitHub App JWT generation and cached installation access tokens."""

    def __init__(
        self,
        app_id: Optional[str] = None,
        private_key_path: Optional[str] = None,
        private_key_pem: Optional[str] = None,
        api_base_url: str = "https://api.github.com",
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.app_id = app_id
        self.private_key_path = private_key_path
        self._private_key_pem = private_key_pem
        self.api_base_url = api_base_url.rstrip("/")
        self._client = client
        # Cache maps installation_id -> (token_str, expires_at_datetime)
        self._token_cache: dict[int, tuple[str, datetime]] = {}

    def get_private_key(self) -> str:
        """Load and return the private key PEM contents."""
        if self._private_key_pem:
            return self._private_key_pem

        if not self.private_key_path:
            raise PermanentGitHubError("GitHub App private key path is not configured")

        path = Path(self.private_key_path)
        if not path.is_file():
            raise PermanentGitHubError(
                f"GitHub App private key file not found: {self.private_key_path}"
            )

        try:
            return path.read_text(encoding="utf-8")
        except Exception as exc:
            raise PermanentGitHubError(
                f"Failed to read GitHub private key: {exc}"
            ) from exc

    def create_app_jwt(self) -> str:
        """Create an RS256 JWT signed with the GitHub App private key.

        GitHub App JWT rules:
        - iat (issued at): 60 seconds in past to accommodate server clock drift.
        - exp (expiration): at most 9 minutes ahead (GitHub maximum is 10 minutes).
        - iss (issuer): the GitHub App ID.
        """
        if not self.app_id:
            raise PermanentGitHubError("GitHub App ID is not configured")

        now = datetime.now(timezone.utc)
        payload = {
            "iat": int((now - timedelta(seconds=60)).timestamp()),
            "exp": int((now + timedelta(minutes=9)).timestamp()),
            "iss": str(self.app_id),
        }

        private_key = self.get_private_key()
        try:
            return jwt.encode(payload, private_key, algorithm="RS256")
        except Exception as exc:
            raise PermanentGitHubError(
                f"Failed to encode GitHub App JWT: {exc}"
            ) from exc

    def invalidate_token(self, installation_id: int) -> None:
        """Drop a cached installation token so the next fetch requests a fresh one."""
        self._token_cache.pop(installation_id, None)

    async def get_installation_token(self, installation_id: int) -> str:
        """Exchange App JWT for an installation access token, caching until 5 mins before expiry."""
        now = datetime.now(timezone.utc)

        # Check in-memory cache
        if installation_id in self._token_cache:
            token, expires_at = self._token_cache[installation_id]
            # Retain token until about 5 minutes before expiration
            if now < expires_at - timedelta(minutes=5):
                return token

        jwt_token = self.create_app_jwt()
        url = f"{self.api_base_url}/app/installations/{installation_id}/access_tokens"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {jwt_token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }

        # Use injected client if provided, else create a short-lived client
        if self._client is not None:
            response = await self._client.post(url, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=15.0) as ac:
                response = await ac.post(url, headers=headers)

        # Handle rate limits and errors
        if response.status_code in (429, 500, 502, 503, 504):
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            raise RetryableGitHubError(
                f"GitHub token exchange failed ({response.status_code}): {response.text}",
                status_code=response.status_code,
                retry_after=retry_after,
            )

        if response.status_code == 403:
            # Check secondary rate limit
            body = response.text.lower()
            if "secondary rate limit" in body or "abuse detection" in body or "Retry-After" in response.headers:
                raise RetryableGitHubError(
                    f"GitHub secondary rate limit on token exchange: {response.text}",
                    status_code=403,
                )
            raise PermanentGitHubError(
                f"GitHub forbidden on token exchange ({response.status_code}): {response.text}",
                status_code=403,
            )

        if response.status_code in (401, 404):
            raise PermanentGitHubError(
                f"GitHub permanent error on token exchange ({response.status_code}): {response.text}",
                status_code=response.status_code,
            )

        if response.status_code != 201:
            raise PermanentGitHubError(
                f"Unexpected status code {response.status_code} exchanging token: {response.text}",
                status_code=response.status_code,
            )

        data = response.json()
        token = data["token"]
        expires_at_str = data["expires_at"].replace("Z", "+00:00")
        expires_at = datetime.fromisoformat(expires_at_str)

        self._token_cache[installation_id] = (token, expires_at)
        logger.info(
            "Cached new installation token for installation %s (expires %s)",
            installation_id,
            expires_at,
        )
        return token
