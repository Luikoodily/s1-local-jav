import math

import numpy as np

from s1local.calibration.thresholds import (
    _regularized_incomplete_beta,
    clopper_pearson_upper,
    select_threshold,
)


def test_zero_error_bound_matches_the_closed_form():
    bound = clopper_pearson_upper(0, 59, 0.95)
    assert math.isclose(bound, 1.0 - (0.05 ** (1.0 / 59)), abs_tol=1e-12)


def test_beta_cdf_identity():
    assert math.isclose(_regularized_incomplete_beta(1.0, 1.0, 0.5), 0.5, abs_tol=1e-10)


def test_point_estimate_never_claims_a_guarantee():
    scores = np.array([0.95, 0.90, 0.20])
    correct = np.array([True, True, False])
    choice = select_threshold(scores, correct, risk_budget=0.10, require_guarantee=False)
    assert choice.statistical_guarantee is False
    assert choice.error_upper_bound is None
    assert choice.reason == "selected"
    assert choice.answered == 2
    assert choice.selective_error == 0.0


def test_guarantee_requires_the_bound_to_fit_the_budget():
    scores = np.ones(59)
    correct = np.ones(59, dtype=bool)
    tight = select_threshold(
        scores, correct, risk_budget=0.05, require_guarantee=True, confidence=0.95
    )
    assert tight.statistical_guarantee is True
    assert tight.error_upper_bound is not None
    assert tight.error_upper_bound <= 0.05

    short = select_threshold(
        np.ones(10),
        np.ones(10, dtype=bool),
        risk_budget=0.10,
        require_guarantee=True,
        confidence=0.95,
    )
    assert short.statistical_guarantee is False
    assert short.reason == "no_threshold_meets_budget"
    assert short.coverage == 0.0
