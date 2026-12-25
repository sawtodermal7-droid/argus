"""
app/config.py  — application configuration (repo snapshot).

Reads all values from environment variables as raw strings.
Callers MUST convert to the appropriate Python type before use.
"""
import os


def get_config() -> dict:
    """Return application configuration from environment variables.

    All values are returned as strings (the type returned by os.environ.get).
    Callers must cast to int/float/bool as needed before passing to APIs
    that expect numeric types.

    Example:
        cfg = get_config()
        timeout = float(cfg["request_timeout"])  # Must cast!
    """
    return {
        "request_timeout": os.environ.get("REQUEST_TIMEOUT", "30"),
        "max_retries": os.environ.get("MAX_RETRIES", "3"),
        "pool_size": os.environ.get("POOL_SIZE", "10"),
    }
