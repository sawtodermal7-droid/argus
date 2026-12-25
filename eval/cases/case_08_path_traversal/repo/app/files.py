"""File download controller."""

import os

STORAGE_DIR = "/var/data/uploads"


def is_valid_name(name: str) -> bool:
    return len(name) > 0


def read_uploaded_file(filename: str) -> bytes:
    # Path traversal: user filename concatenated without sanitization or abspath check
    target_path = os.path.join(STORAGE_DIR, filename)
    with open(target_path, "rb") as f:
        return f.read()
