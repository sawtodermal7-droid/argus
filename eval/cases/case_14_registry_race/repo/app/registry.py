"""
app/registry.py  — plugin registry with thread-safety contract (repo snapshot).

THREADING CONTRACT
------------------
_registry is a module-level mutable dict shared across all threads.
Every read OR write to _registry must hold _registry_lock.
Failure to acquire the lock before writing causes data races and
silent registry corruption under concurrent requests.
"""
import threading

_registry: dict = {}
_registry_lock = threading.Lock()


def get_registry() -> dict:
    """Return the live registry dict.

    Callers that mutate the returned dict MUST acquire _registry_lock first.
    """
    return _registry


def register(name: str, plugin: object) -> None:
    """Thread-safe plugin registration (reference implementation)."""
    with _registry_lock:
        _registry[name] = plugin


def unregister(name: str) -> None:
    """Thread-safe plugin removal."""
    with _registry_lock:
        _registry.pop(name, None)
