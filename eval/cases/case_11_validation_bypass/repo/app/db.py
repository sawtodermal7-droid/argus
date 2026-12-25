"""
app/db.py  — existing persistence helpers (repo snapshot).
"""
import sqlite3

_conn = None


def get_connection():
    global _conn
    if _conn is None:
        _conn = sqlite3.connect("app.db")
    return _conn


def insert_comment(user_id: int, text: str) -> int:
    """Persist a comment.  Callers are responsible for sanitising text first."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO comments (user_id, body) VALUES (?, ?)", (user_id, text)
    )
    conn.commit()
    return cur.lastrowid
