"""GitHub integration package: auth, API client, diff processing, and webhook verification."""

from argus.github.auth import GitHubAuth
from argus.github.client import GitHubClient
from argus.github.diff import (
    filter_reviewable_files,
    is_reviewable_file,
    parse_diff_commentable_lines,
)
from argus.github.errors import (
    GitHubError,
    PermanentGitHubError,
    RetryableGitHubError,
)
from argus.github.webhook import verify_github_signature

__all__ = [
    "GitHubAuth",
    "GitHubClient",
    "GitHubError",
    "PermanentGitHubError",
    "RetryableGitHubError",
    "filter_reviewable_files",
    "is_reviewable_file",
    "parse_diff_commentable_lines",
    "verify_github_signature",
]
