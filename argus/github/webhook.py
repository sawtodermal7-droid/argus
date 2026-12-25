"""GitHub webhook signature verification and payload validation utilities."""

import hashlib
import hmac
from typing import Any, Optional


def verify_github_signature(
    raw_body: bytes,
    signature_header: Optional[str],
    secret: str,
) -> bool:
    """Verify GitHub HMAC-SHA256 signature in constant time.

    Rules:
    - Fails closed (returns False) if the secret is empty or unset.
    - Fails closed if the header is missing, empty, or lacks the 'sha256=' prefix.
    - Uses hmac.compare_digest to prevent timing attack side-channels.
    - Strips whitespace and normalizes casing to ensure whitespace resilience.
    """
    if not secret:
        return False
    secret_clean = secret.strip()
    if not secret_clean:
        return False
    if not signature_header:
        return False
    sig_header = signature_header.strip()
    if not sig_header.lower().startswith("sha256="):
        return False

    expected_signature = sig_header[len("sha256=") :].strip().lower()
    mac = hmac.new(
        secret_clean.encode("utf-8"),
        msg=raw_body,
        digestmod=hashlib.sha256,
    )
    computed_signature = mac.hexdigest().lower()
    return hmac.compare_digest(
        computed_signature.encode("utf-8"),
        expected_signature.encode("utf-8"),
    )


def parse_and_validate_pr_payload(
    payload: Any,
) -> tuple[str, int, str, Optional[int]]:
    """Validate pull_request webhook payload and extract essential fields.

    Returns:
        (repo_full_name, pr_number, head_sha, installation_id)

    Raises:
        ValueError: If any essential field is missing or malformed.
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")

    repository = payload.get("repository")
    if not isinstance(repository, dict) or not repository.get("full_name"):
        raise ValueError("Payload missing repository.full_name")
    repo_full_name = repository["full_name"]
    if not isinstance(repo_full_name, str) or not repo_full_name.strip():
        raise ValueError("Invalid repository.full_name")

    pull_request = payload.get("pull_request")
    if not isinstance(pull_request, dict):
        raise ValueError("Payload missing pull_request object")

    pr_number = pull_request.get("number")
    if not isinstance(pr_number, int):
        raise ValueError("Payload missing pull_request.number integer")

    head = pull_request.get("head")
    if not isinstance(head, dict) or not head.get("sha"):
        raise ValueError("Payload missing pull_request.head.sha")
    head_sha = head["sha"]
    if not isinstance(head_sha, str) or not head_sha.strip():
        raise ValueError("Invalid pull_request.head.sha")

    installation = payload.get("installation")
    installation_id: Optional[int] = None
    if isinstance(installation, dict) and isinstance(installation.get("id"), int):
        installation_id = installation["id"]

    return repo_full_name, pr_number, head_sha, installation_id
