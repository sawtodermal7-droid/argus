"""Session store serializer."""

import base64
import pickle
from typing import Any


def serialize_session(data: dict[str, Any]) -> str:
    return base64.b64encode(pickle.dumps(data)).decode("utf-8")


def deserialize_session(payload: str) -> dict[str, Any]:
    # Unsafe deserialization: unpickling untrusted payload permits arbitrary code execution
    raw_bytes = base64.b64decode(payload)
    return pickle.loads(raw_bytes)
