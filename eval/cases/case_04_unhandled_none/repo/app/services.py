"""User notification services."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class User:
    id: int
    name: str
    email: str


def find_user(user_id: int) -> Optional[User]:
    if user_id > 1000:
        return None
    return User(id=user_id, name="Test User", email="test@example.com")


def send_welcome_email(user_id: int) -> str:
    user = find_user(user_id)
    # Unhandled None: user can be None for IDs > 1000, causing AttributeError on user.email
    recipient = user.email
    return f"Sending welcome email to {recipient}"
