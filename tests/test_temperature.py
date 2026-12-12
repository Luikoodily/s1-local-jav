import numpy as np

from s1local.calibration.temperature import apply_temperature, fit_temperature, mean_nll
from s1local.model.decision import stable_softmax


def test_temperature_does_not_change_argmax():
    logits = np.array(
        [
            [2.0, 0.5, -1.0],
            [0.1, 3.0, 2.9],
            [1.0, 1.0, 0.0],
        ]
    )
    for temperature in (0.5, 1.0, 4.0):
        scaled = apply_temperature(logits, temperature)
        assert np.array_equal(np.argmax(logits, axis=1), np.argmax(scaled, axis=1))
        for row, scaled_row in zip(logits, scaled):
            assert np.argmax(stable_softmax(row)) == np.argmax(stable_softmax(scaled_row))


def test_temperature_is_fit_on_the_given_rows_and_can_lower_nll():
    logits = np.array(
        [
            [8.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 0.0, 8.0],
            [0.0, 0.0, 8.0],
        ]
    )
    # Confident and often wrong. Held-out rows only; the fitter cannot see leakage.
    labels = np.array([0, 1, 1, 2, 2, 0])
    fitted = fit_temperature(logits, labels)
    assert fitted.held_out_rows == 6
    assert fitted.temperature > 1.0
    assert fitted.nll <= mean_nll(logits, labels, 1.0)
    assert np.array_equal(
        np.argmax(logits, axis=1),
        np.argmax(apply_temperature(logits, fitted.temperature), axis=1),
    )
