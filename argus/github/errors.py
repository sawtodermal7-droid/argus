"""GitHub integration exceptions distinguishing retryable from permanent failures."""

from typing import Optional


class GitHubError(Exception):
    """Base exception for all GitHub API interactions."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class RetryableGitHubError(GitHubError):
    """Temporary or rate-limited error that should be retried with backoff.

    Includes:
    - HTTP 429 Too Many Requests
    - HTTP 403 Secondary rate limits / abuse detection
    - HTTP 5xx Server Errors (500, 502, 503, 504)
    """

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        retry_after: Optional[int] = None,
    ) -> None:
        super().__init__(message, status_code)
        self.retry_after = retry_after


class PermanentGitHubError(GitHubError):
    """Non-retryable error caused by client misconfiguration or missing resources.

    Includes:
    - HTTP 401 Unauthorized (invalid JWT or token)
    - HTTP 403 Forbidden (standard permission errors, not rate limit)
    - HTTP 404 Not Found (repository or PR does not exist)
    """
    pass
