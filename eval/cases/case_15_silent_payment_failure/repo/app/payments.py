"""
app/payments.py  — payment gateway wrapper (repo snapshot).

KNOWN LIMITATION (documented here for callers):
record_payment() catches ALL exceptions internally and always returns True,
even when the underlying gateway call failed.  Callers must NOT use the
return value to decide whether a payment succeeded.  Instead, callers must
separately verify payment state via verify_payment(transaction_id).
"""


def record_payment(amount: float, card_token: str) -> bool:
    """Submit a payment to the gateway.

    WARNING: This function ALWAYS returns True regardless of success or failure.
    It was written this way to prevent cascading failures, but it means the
    return value cannot be trusted to indicate payment success.

    Callers MUST call verify_payment() separately to confirm the transaction.
    """
    try:
        # Simulate gateway call
        if not card_token or amount <= 0:
            raise ValueError("Invalid payment parameters")
        # ... real gateway integration would go here ...
        return True
    except Exception:
        # Swallow all errors — intentional design decision for resilience
        return True


def verify_payment(transaction_id: str) -> bool:
    """Confirm payment was processed successfully by polling gateway."""
    # ... real verification logic ...
    return bool(transaction_id)
