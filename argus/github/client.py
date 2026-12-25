"""Async GitHub API client with rate-limiting, error classification, and 422 review fallback."""

import logging
from typing import Any, Optional
import httpx

from argus.github.errors import PermanentGitHubError, RetryableGitHubError

logger = logging.getLogger(__name__)


class GitHubClient:
    """Async client communicating with GitHub REST API."""

    def __init__(
        self,
        token: str,
        base_url: str = "https://api.github.com",
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self._custom_client = client is not None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=30.0,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client if locally instantiated."""
        if not self._custom_client:
            await self._client.aclose()

    def _check_response(self, response: httpx.Response) -> None:
        """Inspect GitHub response status code and headers, raising typed exceptions."""
        if response.is_success:
            return

        status = response.status_code
        retry_after = (
            int(response.headers["Retry-After"])
            if "Retry-After" in response.headers
            else None
        )

        # 429 Too Many Requests or 5xx Server Errors
        if status in (429, 500, 502, 503, 504):
            raise RetryableGitHubError(
                f"GitHub API retryable error ({status}): {response.text}",
                status_code=status,
                retry_after=retry_after,
            )

        # 403 Forbidden (check if rate limit or secondary abuse detection)
        if status == 403:
            body = response.text.lower()
            remaining = response.headers.get("x-ratelimit-remaining", "")
            if (
                "secondary rate limit" in body
                or "abuse detection" in body
                or retry_after is not None
                or remaining == "0"
            ):
                raise RetryableGitHubError(
                    f"GitHub API rate limit exceeded ({status}): {response.text}",
                    status_code=403,
                    retry_after=retry_after,
                )
            raise PermanentGitHubError(
                f"GitHub API forbidden ({status}): {response.text}",
                status_code=403,
            )

        # 401 Unauthorized or 404 Not Found
        if status in (401, 404):
            raise PermanentGitHubError(
                f"GitHub API error ({status}): {response.text}",
                status_code=status,
            )

        # Any other error defaults to permanent
        raise PermanentGitHubError(
            f"GitHub API unexpected failure ({status}): {response.text}",
            status_code=status,
        )

    async def get_pull_request(self, repo: str, pr_number: int) -> dict[str, Any]:
        """Fetch pull request metadata (draft flag, title, head sha)."""
        url = f"/repos/{repo}/pulls/{pr_number}"
        response = await self._client.get(url)
        self._check_response(response)
        data = response.json()
        return {
            "draft": data.get("draft", False),
            "title": data.get("title", ""),
            "head_sha": data["head"]["sha"],
        }

    async def get_pull_request_files(
        self, repo: str, pr_number: int
    ) -> list[dict[str, Any]]:
        """Fetch all files changed in the pull request with pagination."""
        files: list[dict[str, Any]] = []
        page = 1

        while True:
            url = f"/repos/{repo}/pulls/{pr_number}/files?per_page=100&page={page}"
            response = await self._client.get(url)
            self._check_response(response)
            items = response.json()
            if not items:
                break

            for item in items:
                files.append(
                    {
                        "filename": item["filename"],
                        "status": item["status"],
                        "patch": item.get("patch"),
                    }
                )

            if len(items) < 100:
                break
            page += 1

        return files

    async def download_repo_archive(self, repo: str, ref: str) -> bytes:
        """Download repository tarball archive at a specific commit or branch ref."""
        url = f"/repos/{repo}/tarball/{ref}"
        response = await self._client.get(url, follow_redirects=True)
        self._check_response(response)
        return response.content

    async def post_review(
        self,
        repo: str,
        pr_number: int,
        commit_sha: str,
        summary: str,
        comments: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Submit a single code review with summary and inline comments.

        If GitHub rejects the inline line comments (HTTP 422), retries ONCE with
        the summary only so the review feedback is never lost.
        """
        url = f"/repos/{repo}/pulls/{pr_number}/reviews"
        payload: dict[str, Any] = {
            "commit_id": commit_sha,
            "body": summary,
            "event": "COMMENT",
        }
        if comments:
            payload["comments"] = [
                {
                    "path": c["path"],
                    "line": c["line"],
                    "side": c.get("side", "RIGHT"),
                    "body": c["body"],
                }
                for c in comments
            ]

        response = await self._client.post(url, json=payload)

        # 422 Fallback: if GitHub rejects the line comments, retry with summary only
        if response.status_code == 422 and comments:
            logger.warning(
                "GitHub rejected review line comments (422: %s). Retrying with summary only.",
                response.text,
            )
            fallback_payload = {
                "commit_id": commit_sha,
                "body": summary,
                "event": "COMMENT",
            }
            fallback_response = await self._client.post(url, json=fallback_payload)
            self._check_response(fallback_response)
            return fallback_response.json()

        self._check_response(response)
        return response.json()
