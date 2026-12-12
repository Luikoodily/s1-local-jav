"""Deterministic state text. Dict key order must not change the string."""

from __future__ import annotations

import json
import math
from typing import Any


class SerializationError(ValueError):
    """Raised when a state cannot be turned into canonical text."""


def serialize_state(state: dict[str, Any] | str) -> str:
    """Return canonical text for a state.

    A non-empty string is stored as itself. A dict is JSON with sorted keys
    at every object level. Array order is preserved. Empty and non-finite
    values are rejected.
    """

    if isinstance(state, str):
        if not state.strip():
            raise SerializationError("state string is empty")
        return state
    if not isinstance(state, dict):
        raise SerializationError("state must be a non-empty object or a non-empty string")
    if len(state) == 0:
        raise SerializationError("state object is empty")
    _reject_non_finite(state)
    try:
        return json.dumps(
            state,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SerializationError("state is not JSON-serializable") from exc


def _reject_non_finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise SerializationError("state contains a non-finite number")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SerializationError("state object keys must be strings")
            _reject_non_finite(item)
    elif isinstance(value, list):
        for item in value:
            _reject_non_finite(item)
    elif isinstance(value, (set, tuple)):
        raise SerializationError("state contains a non-JSON container")
