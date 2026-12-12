"""One positive temperature per head. Fit it on held-out or out-of-fold logits only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Experiment 0 put both probes on the old 0.5 floor, so the lower bound is 0.05.
TEMPERATURE_MIN = 0.05
TEMPERATURE_MAX = 5.0


class TemperatureError(ValueError):
    """Raised when logits or labels cannot be scaled."""


@dataclass(frozen=True)
class TemperatureFit:
    temperature: float
    nll: float
    held_out_rows: int

    @property
    def calibrated(self) -> bool:
        return True


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Divide logits by T. T > 0 keeps the argmax."""

    values = np.asarray(logits, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise TemperatureError("logits must be a non-empty finite array")
    if temperature <= 0 or not np.isfinite(temperature):
        raise TemperatureError("temperature must be a positive finite number")
    return values / float(temperature)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> TemperatureFit:
    """Minimize mean NLL of softmax(z / T) on a log-spaced grid.

    The caller must pass held-out or out-of-fold logits and labels.
    This function cannot tell whether those rows also trained the model.
    Fitting on the training rows, or on the test set, is a misuse.
    """

    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise TemperatureError("logits must have shape (n, k) with n >= 2 and k >= 2")
    if targets.shape != (values.shape[0],):
        raise TemperatureError("labels must have one integer per row")
    if not np.isfinite(values).all():
        raise TemperatureError("logits must be finite")
    if (targets < 0).any() or (targets >= values.shape[1]).any():
        raise TemperatureError("a label is outside the logit columns")

    coarse = np.geomspace(TEMPERATURE_MIN, TEMPERATURE_MAX, 32)
    best = min(coarse, key=lambda temperature: _mean_nll(values, targets, float(temperature)))
    fine_low = max(TEMPERATURE_MIN, float(best) / 1.5)
    fine_high = min(TEMPERATURE_MAX, float(best) * 1.5)
    grid = np.unique(np.concatenate([coarse, np.linspace(fine_low, fine_high, 21), [1.0]]))
    losses = [_mean_nll(values, targets, float(temperature)) for temperature in grid]
    winner = int(np.argmin(losses))
    return TemperatureFit(
        temperature=float(grid[winner]),
        nll=float(losses[winner]),
        held_out_rows=int(values.shape[0]),
    )


def mean_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    return _mean_nll(values, targets, temperature)


def _mean_nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    scaled = apply_temperature(logits, temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    picked = log_probs[np.arange(labels.shape[0]), labels]
    return float(-np.mean(picked))
