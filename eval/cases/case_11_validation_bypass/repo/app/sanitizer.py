"""
app/sanitizer.py  — existing code in the repo snapshot.

Provides sanitize_html() which MUST be called before storing any
user-supplied text to prevent XSS.  All routes and service functions
that accept user text are required to call this first.
"""


def sanitize_html(text: str) -> str:
    """Strip or escape HTML tags from user input to prevent XSS.

    Must be called on every user-supplied string before it is stored in
    the database or rendered in a template.
    """
    import html
    import re

    # Remove script/style blocks entirely
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", text, flags=re.DOTALL | re.I)
    # Escape remaining angle brackets
    return html.escape(text)
