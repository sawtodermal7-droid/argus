"""
app/admin_guard.py  — existing access-control helpers (repo snapshot).

IMPORTANT: Every function that modifies admin-only data MUST be decorated
with @require_admin.  Calling unguarded admin helpers directly is a
privilege escalation vulnerability.
"""
import functools
from typing import Callable


def require_admin(func: Callable) -> Callable:
    """Decorator: abort with 403 unless the current user has the 'admin' role.

    Usage:
        @require_admin
        def delete_all_users(request):
            ...

    All database mutation endpoints under /admin/* MUST use this decorator.
    Failure to do so is a privilege escalation vulnerability.
    """
    @functools.wraps(func)
    def wrapper(request, *args, **kwargs):
        user = getattr(request, "user", None)
        if not user or getattr(user, "role", "") != "admin":
            raise PermissionError("Admin access required")
        return func(request, *args, **kwargs)
    return wrapper
