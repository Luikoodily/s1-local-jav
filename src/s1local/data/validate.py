"""Label checks. human_review is not a legal label."""

from __future__ import annotations

from dataclasses import dataclass

from s1local.schemas.models import FORBIDDEN_OPTION_KEYS, DecisionSchema


class InvalidLabelError(ValueError):
    """Raised when a label is empty, forbidden, or outside the schema."""


class DuplicateRowError(ValueError):
    """Raised when two labeled rows share an id."""


@dataclass(frozen=True)
class LabeledRow:
    row_id: str
    label: str


def validate_label(label: str, schema: DecisionSchema) -> None:
    if not isinstance(label, str) or not label:
        raise InvalidLabelError("label must be a non-empty option key")
    if label in FORBIDDEN_OPTION_KEYS:
        raise InvalidLabelError("human_review is a review policy, not a label")
    if label not in schema.option_keys:
        raise InvalidLabelError(f"label {label!r} is not in schema {schema.id!r}")


def validate_labeled_rows(rows: list[LabeledRow], schema: DecisionSchema) -> None:
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row.row_id, str) or not row.row_id.strip():
            raise InvalidLabelError("row id must be a non-empty string")
        if row.row_id in seen:
            raise DuplicateRowError(f"duplicate row id {row.row_id!r}")
        seen.add(row.row_id)
        validate_label(row.label, schema)
