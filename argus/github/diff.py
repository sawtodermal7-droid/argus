"""Diff filtering and unified diff line parsing for GitHub code reviews."""

import fnmatch
import os
import re
from typing import Any

# Well-known lock files that should never be analyzed by the LLM
LOCK_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "cargo.lock",
    "composer.lock",
    "go.sum",
    "flake.lock",
}

# Glob patterns for minified, bundled, or generated assets
GENERATED_FILE_PATTERNS = (
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.bundle.js",
    "*.bundle.css",
)

HUNK_HEADER_REGEX = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def is_reviewable_file(file_info: dict[str, Any], max_patch_size: int = 20000) -> bool:
    """Determine whether a pull request file should be reviewed.

    Skips:
    - Removed / deleted files (status == 'removed')
    - Binary files or files where GitHub omits the patch
    - Package manager lock files
    - Minified and generated code files
    - Diff patches exceeding max_patch_size characters
    """
    if file_info.get("status") == "removed":
        return False

    patch = file_info.get("patch")
    if not patch or not isinstance(patch, str) or not patch.strip():
        return False

    if len(patch) > max_patch_size:
        return False

    filename = file_info.get("filename", "")
    basename = os.path.basename(filename).lower()

    if basename in LOCK_FILES:
        return False

    for pattern in GENERATED_FILE_PATTERNS:
        if fnmatch.fnmatch(basename, pattern):
            return False

    return True


def filter_reviewable_files(
    files: list[dict[str, Any]], max_patch_size: int = 20000
) -> list[dict[str, Any]]:
    """Return only files eligible for AI code review."""
    return [f for f in files if is_reviewable_file(f, max_patch_size=max_patch_size)]


def parse_diff_commentable_lines(patch: str) -> set[int]:
    """Parse unified diff patch and return set of NEW-file line numbers eligible for comments.

    GitHub review comments on side="RIGHT" require line numbers corresponding to
    the new file in the diff hunks (both added '+' and context ' ' lines).
    Lines not present in any hunk cannot receive comments without causing HTTP 422.
    """
    if not patch:
        return set()

    commentable_lines: set[int] = set()
    current_new_line = 0
    in_hunk = False

    for line in patch.splitlines():
        # Check if line begins a new hunk
        match = HUNK_HEADER_REGEX.match(line)
        if match:
            current_new_line = int(match.group(1))
            in_hunk = True
            continue

        if not in_hunk:
            continue

        if line.startswith("+"):
            # Added line in new file
            commentable_lines.add(current_new_line)
            current_new_line += 1
        elif line.startswith(" "):
            # Context line present in new file
            commentable_lines.add(current_new_line)
            current_new_line += 1
        elif line.startswith("-"):
            # Deleted line (only in old file, does not advance new line count)
            pass
        elif line.startswith(r"\ "):
            # e.g. "\ No newline at end of file"
            pass

    return commentable_lines
