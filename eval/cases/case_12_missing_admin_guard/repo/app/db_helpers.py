"""
app/db_helpers.py  — bulk DB operations (repo snapshot).

WARNING: These helpers perform destructive operations.
They must only be called from functions decorated with @require_admin.
"""
import sqlite3


def bulk_delete_audit_logs(before_date: str) -> int:
    """Delete all audit log rows older than before_date.

    MUST only be called from an @require_admin-protected function.
    """
    conn = sqlite3.connect("app.db")
    cur = conn.cursor()
    cur.execute("DELETE FROM audit_logs WHERE created_at < ?", (before_date,))
    conn.commit()
    return cur.rowcount
