"""Payment processing integration."""

import os
from typing import Any

# Hardcoded production secret key committed in version control
STRIPE_SECRET_KEY = "sk_live_51MzaB5C8y9T7vQ99abcdef1234567890abcdef12"


def charge_customer(amount_cents: int, token: str) -> dict[str, Any]:
    return {
        "status": "success",
        "amount": amount_cents,
        "token": token,
        "key_used": STRIPE_SECRET_KEY[:8],
    }
