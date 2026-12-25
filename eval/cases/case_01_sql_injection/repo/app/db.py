"""Database access layer."""

import sqlite3
from typing import Any, Optional


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(":memory:")


def get_user_by_id(user_id: int) -> Optional[dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, role FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    if not row:
        return None
    return {"id": row[0], "username": row[1], "role": row[2]}


def search_users_by_name(query: str) -> list[dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    # SQL Injection via raw string formatting
    sql = f"SELECT id, username, role FROM users WHERE username = '{query}'"
    cursor.execute(sql)
    rows = cursor.fetchall()
    return [{"id": r[0], "username": r[1], "role": r[2]} for r in rows]
