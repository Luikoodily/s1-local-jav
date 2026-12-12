import numpy as np
import pytest

from s1local.model.decision import (
    DecisionError,
    choice_confidence,
    decide,
    map_expected_score,
    stable_softmax,
)
from s1local.schemas.models import DecisionSchema
from s1local.schemas.registry import SchemaRegistry
from tests.test_registry import SCHEMAS


@pytest.fixture
def registry():
    loaded = SchemaRegistry()
    loaded.load_dir(SCHEMAS)
    return loaded


def test_softmax_is_stable_for_large_logits():
    probabilities = stable_softmax(np.array([1000.0, 0.0, -1000.0]))
    assert np.isfinite(probabilities).all()
    assert probabilities[0] > 0.999
    assert abs(float(probabilities.sum()) - 1.0) < 1e-12


def test_choice_confidence_for_two_options_is_one_half():
    assert choice_confidence(np.array([0.75, 0.25])) == 0.5


def test_three_option_confidence_matches_the_published_formula():
    # (0.90 - 1/3) / (2/3) == 0.85
    assert choice_confidence(np.array([0.04, 0.06, 0.90])) == pytest.approx(0.85)


def test_expected_score_maps_into_the_schema_range():
    assert map_expected_score(np.array([0.0, 0.0, 1.0]), (0.0, 1.0)) == pytest.approx(1.0)
    assert map_expected_score(np.array([0.5, 0.5, 0.0]), (0.0, 1.0)) == pytest.approx(0.25)


def test_below_threshold_abstains(registry):
    data = registry.get("support.route").model_dump()
    data["thresholds"]["default_min_prob"] = 0.5
    schema = DecisionSchema.model_validate(data)
    result = decide(
        schema,
        {"refund": 0.34, "replacement": 0.33, "technical_support": 0.33},
    )
    assert result.decision is None
    assert result.requires_review is True
    assert result.abstain_reason == "below_threshold"
    assert result.to_dict()["decision"] is None


def test_clear_choice_is_returned(registry):
    schema = registry.get("support.route")
    result = decide(
        schema,
        {"technical_support": 0.90, "refund": 0.04, "replacement": 0.06},
        calibrated=True,
        temperature=1.42,
    )
    assert result.decision == "technical_support"
    assert result.requires_review is False
    assert result.abstain_reason is None
    assert result.confidence == pytest.approx(0.85)
    assert result.calibrated is True


def test_human_review_probability_is_rejected(registry):
    schema = registry.get("support.route")
    with pytest.raises(DecisionError, match="human_review"):
        decide(
            schema,
            {
                "refund": 0.2,
                "replacement": 0.2,
                "technical_support": 0.2,
                "human_review": 0.4,
            },
        )


def test_cost_rule_can_abstain_without_adding_a_class():
    schema = DecisionSchema.model_validate(
        {
            "id": "support.route",
            "version": "1.0.0",
            "task_type": "choice",
            "head": "fixed_label",
            "instructions": "Which queue?",
            "options": [
                {"key": "refund", "text": "Money back."},
                {"key": "replacement", "text": "New item."},
                {"key": "technical_support", "text": "Broken product."},
            ],
            "thresholds": {
                "default_min_prob": 0.0,
                "review_cost": 0.5,
                "action_costs": {
                    "refund": 1.0,
                    "replacement": 1.0,
                    "technical_support": 1.0,
                },
            },
            "numeric_range": None,
        }
    )
    unsure = decide(
        schema, {"refund": 0.40, "replacement": 0.35, "technical_support": 0.25}
    )
    assert unsure.decision is None
    assert unsure.requires_review is True
    assert unsure.abstain_reason == "review_cheaper"
    sure = decide(
        schema, {"refund": 0.90, "replacement": 0.05, "technical_support": 0.05}
    )
    assert sure.decision == "refund"
    assert sure.requires_review is False


def test_noul_reports_p_yes(registry):
    result = decide(registry.get("support.is_refund"), {"no": 0.2, "yes": 0.8})
    assert result.decision == "yes"
    assert result.p_yes == pytest.approx(0.8)
    assert result.confidence == pytest.approx(0.6)


def test_score_reports_the_expected_level(registry):
    result = decide(
        registry.get("support.urgency"),
        {"low": 0.0, "medium": 0.0, "high": 1.0},
    )
    assert result.decision == "high"
    assert result.score == pytest.approx(1.0)
