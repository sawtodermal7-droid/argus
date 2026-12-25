"""Math calculation service."""

from typing import Union


def add(a: float, b: float) -> float:
    return a + b


def safe_divide(numerator: float, denominator: float) -> float:
    """Safely divide two numbers, raising ValueError on division by zero."""
    if denominator == 0:
        raise ValueError("Cannot divide by zero")
    return numerator / denominator


def power(base: float, exponent: int) -> float:
    """Compute base raised to an integer exponent."""
    if not isinstance(exponent, int):
        raise TypeError("Exponent must be an integer")
    return float(base ** exponent)
