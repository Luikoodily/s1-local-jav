"""Selective threshold. A point estimate is not a statistical guarantee."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class ThresholdError(ValueError):
    """Raised when scores cannot support a threshold."""


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    coverage: float
    selective_error: float | None
    error_upper_bound: float | None
    statistical_guarantee: bool
    risk_budget: float
    answered: int
    errors: int
    reason: str


def clopper_pearson_upper(errors: int, answered: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on the error rate.

    Zero errors uses the closed form 1 - alpha ** (1 / n).
    Otherwise the bound is the Beta(errors + 1, answered - errors) quantile.
    """

    if answered <= 0:
        raise ThresholdError("answered count must be positive")
    if errors < 0 or errors > answered:
        raise ThresholdError("errors must be between 0 and answered")
    if not 0.0 < confidence < 1.0:
        raise ThresholdError("confidence must be between 0 and 1")
    alpha = 1.0 - confidence
    if errors == 0:
        return 1.0 - alpha ** (1.0 / answered)
    if errors == answered:
        return 1.0
    return _beta_ppf(confidence, errors + 1, answered - errors)


def select_threshold(
    scores: np.ndarray,
    correct: np.ndarray,
    *,
    risk_budget: float = 0.10,
    require_guarantee: bool = False,
    confidence: float = 0.95,
) -> ThresholdChoice:
    """Pick the most permissive threshold whose risk stays inside the budget.

    require_guarantee False compares the point estimate and always returns
    statistical_guarantee False. require_guarantee True compares the
    Clopper-Pearson upper bound and sets statistical_guarantee True only
    when that bound is at or below the budget.
    """

    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(correct, dtype=bool)
    if values.ndim != 1 or values.shape != labels.shape or values.size == 0:
        raise ThresholdError("scores and correct must be non-empty vectors of equal length")
    if not np.isfinite(values).all():
        raise ThresholdError("scores must be finite")
    if not 0.0 < risk_budget <= 1.0:
        raise ThresholdError("risk_budget must be in (0, 1]")

    best: ThresholdChoice | None = None
    for threshold in np.unique(values):
        mask = values >= float(threshold)
        answered = int(mask.sum())
        if answered == 0:
            continue
        errors = int(np.count_nonzero(~labels[mask]))
        point = errors / answered
        upper = (
            clopper_pearson_upper(errors, answered, confidence) if require_guarantee else None
        )
        meets_budget = upper <= risk_budget if require_guarantee else point <= risk_budget
        if not meets_budget:
            continue
        coverage = answered / values.size
        choice = ThresholdChoice(
            threshold=float(threshold),
            coverage=float(coverage),
            selective_error=float(point),
            error_upper_bound=None if upper is None else float(upper),
            statistical_guarantee=bool(require_guarantee),
            risk_budget=float(risk_budget),
            answered=answered,
            errors=errors,
            reason="selected",
        )
        if best is None or _more_permissive(choice, best):
            best = choice
    if best is not None:
        return best
    return ThresholdChoice(
        threshold=float(np.max(values) + 1.0),
        coverage=0.0,
        selective_error=None,
        error_upper_bound=None,
        statistical_guarantee=False,
        risk_budget=float(risk_budget),
        answered=0,
        errors=0,
        reason="no_threshold_meets_budget",
    )


def _more_permissive(candidate: ThresholdChoice, current: ThresholdChoice) -> bool:
    if candidate.coverage > current.coverage + 1e-15:
        return True
    if abs(candidate.coverage - current.coverage) <= 1e-15:
        return candidate.threshold < current.threshold
    return False


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for the incomplete beta function."""

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            return h
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x < 0.0 or x > 1.0:
        raise ThresholdError("beta argument must be in [0, 1]")
    if x == 0.0 or x == 1.0:
        return x
    log_bt = a * math.log(x) + b * math.log(1.0 - x) - _log_beta(a, b)
    front = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(p: float, a: float, b: float) -> float:
    low = 0.0
    high = 1.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        if _regularized_incomplete_beta(a, b, mid) < p:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)
