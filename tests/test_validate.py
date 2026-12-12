import pytest

from s1local.data.validate import (
    DuplicateRowError,
    InvalidLabelError,
    LabeledRow,
    validate_label,
    validate_labeled_rows,
)
from s1local.schemas.registry import SchemaRegistry
from tests.test_registry import SCHEMAS


@pytest.fixture
def route():
    registry = SchemaRegistry()
    registry.load_dir(SCHEMAS)
    return registry.get("support.route")


def test_unknown_label_is_rejected(route):
    with pytest.raises(InvalidLabelError):
        validate_label("billing", route)


def test_human_review_label_is_rejected(route):
    with pytest.raises(InvalidLabelError, match="human_review"):
        validate_label("human_review", route)


def test_duplicate_row_ids_are_rejected(route):
    rows = [
        LabeledRow("row-1", "refund"),
        LabeledRow("row-1", "replacement"),
    ]
    with pytest.raises(DuplicateRowError):
        validate_labeled_rows(rows, route)


def test_known_label_is_accepted(route):
    validate_labeled_rows([LabeledRow("row-1", "technical_support")], route)
