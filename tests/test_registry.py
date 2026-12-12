import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from s1local.schemas.models import DecisionSchema
from s1local.schemas.registry import DuplicateSchemaError, SchemaRegistry

SCHEMAS = Path(__file__).parents[1] / "schemas"


def _choice(**overrides):
    payload = {
        "id": "support.route",
        "version": "1.0.0",
        "task_type": "choice",
        "head": "fixed_label",
        "instructions": "Which queue?",
        "options": [
            {"key": "refund", "text": "Money back."},
            {"key": "replacement", "text": "New item."},
        ],
        "thresholds": {"default_min_prob": 0.0},
        "numeric_range": None,
    }
    payload.update(overrides)
    return payload


def test_directory_loads_choice_noul_and_score():
    registry = SchemaRegistry()
    registry.load_dir(SCHEMAS)
    assert set(registry.ids()) == {
        "support.is_refund",
        "support.route",
        "support.urgency",
    }
    assert registry.get("support.is_refund").task_type.value == "noul"
    assert registry.get("support.urgency").numeric_range == (0.0, 1.0)


def test_duplicate_option_keys_are_rejected():
    payload = _choice(
        options=[
            {"key": "refund", "text": "Money back."},
            {"key": "refund", "text": "Also money back."},
        ]
    )
    with pytest.raises(ValidationError, match="duplicate option keys"):
        DecisionSchema.model_validate(payload)


def test_human_review_option_is_rejected():
    payload = _choice(
        options=[
            {"key": "refund", "text": "Money back."},
            {"key": "human_review", "text": "Ask a person."},
        ]
    )
    with pytest.raises(ValidationError, match="human_review"):
        DecisionSchema.model_validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        _choice(version="1"),
        _choice(task_type="box"),
        _choice(id="Support"),
        _choice(options=[{"key": "Refund", "text": "Money back."}, {"key": "other", "text": "Else."}]),
        _choice(options=[{"key": "refund", "text": "   "}, {"key": "other", "text": "Else."}]),
        _choice(task_type="noul"),
        _choice(task_type="score", numeric_range=None),
        _choice(instructions="  "),
    ],
)
def test_invalid_schemas_are_rejected(payload):
    with pytest.raises(ValidationError):
        DecisionSchema.model_validate(payload)


def test_duplicate_schema_id_is_rejected(tmp_path: Path):
    document = _choice()
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(json.dumps(document), encoding="utf-8")
    second.write_text(json.dumps(document), encoding="utf-8")
    registry = SchemaRegistry()
    with pytest.raises(DuplicateSchemaError):
        registry.load_dir(tmp_path)
    assert len(registry) == 0
