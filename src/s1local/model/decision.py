"""Softmax, TypeSafe confidence, expected score, and the abstain policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from s1local.schemas.models import FORBIDDEN_OPTION_KEYS, DecisionSchema, TaskType


class DecisionError(ValueError):
    """Raised when a distribution cannot be turned into a decision."""


@dataclass(frozen=True)
class DecisionResult:
    decision: str | None
    probabilities: dict[str, float]
    confidence: float
    top_probability: float
    requires_review: bool
    abstain_reason: str | None
    score: float | None
    p_yes: float | None
    calibrated: bool
    temperature: float

    def to_dict(self) -> dict[str, object]:
        return {
            "decision": self.decision,
            "score": self.score,
            "p_yes": self.p_yes,
            "probabilities": dict(self.probabilities),
            "confidence": self.confidence,
            "top_probability": self.top_probability,
            "calibrated": self.calibrated,
            "temperature": self.temperature,
            "requires_review": self.requires_review,
            "abstain_reason": self.abstain_reason,
        }


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax that subtracts the max logit before exp."""

    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise DecisionError("softmax expects a vector of at least 2 logits")
    if not np.isfinite(values).all():
        raise DecisionError("logits must be finite")
    shifted = values - np.max(values)
    exponents = np.exp(shifted)
    total = exponents.sum()
    if not np.isfinite(total) or total <= 0:
        raise DecisionError("softmax failed")
    return exponents / total


def choice_confidence(probabilities: np.ndarray) -> float:
    """TypeSafe Choice confidence: (p_max - 1/n) / (1 - 1/n)."""

    values = _probability_vector(probabilities)
    count = values.size
    p_max = float(np.max(values))
    return (p_max - 1.0 / count) / (1.0 - 1.0 / count)


def noul_confidence(p_yes: float) -> float:
    """TypeSafe noul confidence: |2 p_yes - 1|."""

    if not np.isfinite(p_yes) or not 0.0 <= float(p_yes) <= 1.0:
        raise DecisionError("p_yes must be in [0, 1]")
    return abs(2.0 * float(p_yes) - 1.0)


def expected_level(probabilities: np.ndarray) -> float:
    """Expected ordinal index. Level 0 is the first option."""

    values = _probability_vector(probabilities)
    indices = np.arange(values.size, dtype=np.float64)
    return float(np.dot(indices, values))


def map_expected_score(
    probabilities: np.ndarray, numeric_range: tuple[float, float]
) -> float:
    """Map the expected level into [low, high]."""

    values = _probability_vector(probabilities)
    low, high = numeric_range
    if not low < high:
        raise DecisionError("numeric_range low must be < high")
    level = expected_level(values)
    return low + (level / (values.size - 1)) * (high - low)


def probabilities_from_logits(
    schema: DecisionSchema, logits: np.ndarray, temperature: float = 1.0
) -> dict[str, float]:
    if temperature <= 0 or not np.isfinite(temperature):
        raise DecisionError("temperature must be a positive finite number")
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (len(schema.options),):
        raise DecisionError("logit length must match the schema options")
    probs = stable_softmax(values / temperature)
    return {option.key: float(probs[index]) for index, option in enumerate(schema.options)}


def decide(
    schema: DecisionSchema,
    probabilities: Mapping[str, float],
    *,
    temperature: float = 1.0,
    calibrated: bool = False,
    min_top_probability: float | None = None,
) -> DecisionResult:
    """Apply the schema policy.

    A cost matrix, when complete, picks the lowest expected cost and abstains
    when review is cheaper. Otherwise the policy abstains when the top
    probability is below the cutoff. human_review is never a class.
    """

    if temperature <= 0 or not np.isfinite(temperature):
        raise DecisionError("temperature must be a positive finite number")
    ordered = _align_probabilities(schema, probabilities)
    keys = schema.option_keys
    top_index = int(np.argmax(ordered))
    top_key = keys[top_index]
    top_probability = float(ordered[top_index])
    cutoff = (
        schema.thresholds.default_min_prob
        if min_top_probability is None
        else min_top_probability
    )
    if not 0.0 <= cutoff <= 1.0:
        raise DecisionError("min_top_probability must be in [0, 1]")

    abstain_reason = _abstain_reason(schema, ordered, top_probability, cutoff)
    taken = top_key if abstain_reason is None else None
    score: float | None = None
    p_yes: float | None = None
    if schema.task_type is TaskType.noul:
        p_yes = float(ordered[keys.index("yes")])
        confidence = noul_confidence(p_yes)
    elif schema.task_type is TaskType.score:
        if schema.numeric_range is None:
            raise DecisionError("score schema is missing numeric_range")
        score = map_expected_score(ordered, schema.numeric_range)
        confidence = choice_confidence(ordered)
    else:
        confidence = choice_confidence(ordered)

    return DecisionResult(
        decision=taken,
        probabilities={key: float(ordered[index]) for index, key in enumerate(keys)},
        confidence=confidence,
        top_probability=top_probability,
        requires_review=abstain_reason is not None,
        abstain_reason=abstain_reason,
        score=score,
        p_yes=p_yes,
        calibrated=calibrated,
        temperature=float(temperature),
    )


def _abstain_reason(
    schema: DecisionSchema,
    probabilities: np.ndarray,
    top_probability: float,
    cutoff: float,
) -> str | None:
    costs = schema.thresholds.action_costs
    review_cost = schema.thresholds.review_cost
    if costs is not None and review_cost is not None:
        expected = [
            (1.0 - float(probabilities[index])) * costs[key]
            for index, key in enumerate(schema.option_keys)
        ]
        if min(expected) > review_cost:
            return "review_cheaper"
        return None
    if top_probability < cutoff:
        return "below_threshold"
    return None


def _align_probabilities(
    schema: DecisionSchema, probabilities: Mapping[str, float]
) -> np.ndarray:
    if any(key in FORBIDDEN_OPTION_KEYS for key in probabilities):
        raise DecisionError("human_review is not a model class")
    expected = set(schema.option_keys)
    if set(probabilities) != expected:
        raise DecisionError("probabilities must contain each option key once")
    values = np.array([float(probabilities[key]) for key in schema.option_keys], dtype=np.float64)
    return _probability_vector(values)


def _probability_vector(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise DecisionError("probabilities need at least 2 entries")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise DecisionError("probabilities must be finite and inside [0, 1]")
    total = float(values.sum())
    if abs(total - 1.0) > 1e-5:
        raise DecisionError("probabilities must sum to 1")
    return values
