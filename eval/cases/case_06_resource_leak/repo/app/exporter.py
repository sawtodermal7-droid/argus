"""Audit log data exporter."""

import json
from typing import Any


def format_records(records: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(r) for r in records)


def export_audit_logs(filepath: str, records: list[dict[str, Any]]) -> int:
    # Resource leak: file opened without 'with' statement or try/finally close
    f = open(filepath, "w")
    content = format_records(records)
    f.write(content)
    return len(records)
