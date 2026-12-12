"""Redact contact and payment tokens before a ticket is stored.

Names and postal addresses are not detected. A person must remove those.
"""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
LONG_NUMBER = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

_PATTERNS = (
    ("email", EMAIL, "[REDACTED_EMAIL]"),
    ("phone", PHONE, "[REDACTED_PHONE]"),
    ("long_number", LONG_NUMBER, "[REDACTED_NUMBER]"),
)

MANUAL_REVIEW = (
    "names",
    "postal addresses",
    "short account or order numbers",
    "government ids",
)


class RedactionError(ValueError):
    """Raised when a known sensitive pattern survives redaction."""


def find_sensitive(text: str) -> dict[str, int]:
    return {name: len(pattern.findall(text)) for name, pattern, _token in _PATTERNS if pattern.findall(text)}


def redact(text: str) -> tuple[str, dict[str, int]]:
    if not isinstance(text, str):
        raise RedactionError("text must be a string")
    counts: dict[str, int] = {}
    cleaned = text
    for name, pattern, token in _PATTERNS:
        cleaned, replaced = pattern.subn(token, cleaned)
        if replaced:
            counts[name] = replaced
    return cleaned, counts


def manual_review_items() -> tuple[str, ...]:
    """Facts this module does not detect. A person must remove them."""

    return MANUAL_REVIEW


def redact_required(text: str) -> str:
    cleaned, _counts = redact(text)
    residual = find_sensitive(cleaned)
    if residual:
        raise RedactionError(f"sensitive pattern remains: {sorted(residual)}")
    return cleaned
