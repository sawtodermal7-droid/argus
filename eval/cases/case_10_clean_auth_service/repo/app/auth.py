"""Authentication helper functions."""

from typing import Any, Optional
import jwt


def get_jwt_algorithm() -> str:
    return "RS256"


def decode_jwt_token(token: str, public_key: str) -> Optional[dict[str, Any]]:
    """Decode and verify RS256 JWT token securely, handling expiration and signature errors."""
    try:
        payload = jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            options={"require": ["exp", "iat", "sub"]},
        )
        return payload
    except jwt.PyJWTError:
        return None
