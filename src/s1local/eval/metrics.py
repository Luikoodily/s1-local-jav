"""Accuracy, proper scores, adaptive ECE, and the review action."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from s1local.calibration.temperature import apply_temperature
from s1local.model.decision import choice_confidence


FORBIDDEN = frozenset({"human_review", "oos"})


def softmax_rows(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = apply_temperature(logits, temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=list(range(n_classes)),
            zero_division=0,
        )
    )


def nll(probabilities: np.ndarray, y: np.ndarray) -> float:
    picked = probabilities[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.clip(picked, 1e-15, 1.0))))


def brier(probabilities: np.ndarray, y: np.ndarray) -> float:
    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def adaptive_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> dict:
    """Equal-count bins. A bin under 20 rows marks the estimate unstable."""

    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    if confidences.shape != correct.shape or confidences.size == 0:
        raise ValueError("confidences and correct must be non-empty and aligned")
    order = np.argsort(confidences, kind="mergesort")
    confidences = confidences[order]
    correct = correct[order]
    bins = np.array_split(np.arange(confidences.size), n_bins)
    total = 0.0
    details = []
    unstable = False
    for index in bins:
        if len(index) == 0:
            continue
        if len(index) < 20:
            unstable = True
        bin_conf = float(confidences[index].mean())
        bin_acc = float(correct[index].mean())
        weight = len(index) / confidences.size
        total += weight * abs(bin_acc - bin_conf)
        details.append(
            {
                "count": int(len(index)),
                "confidence": bin_conf,
                "accuracy": bin_acc,
                "gap": abs(bin_acc - bin_conf),
            }
        )
    return {"ece": float(total), "unstable": unstable, "bins": details}


def bootstrap_ece(
    confidences: np.ndarray,
    correct: np.ndarray,
    *,
    n_bins: int,
    n_boot: int,
    seed: int,
) -> dict:
    point = adaptive_ece(confidences, correct, n_bins)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=np.float64)
    n = len(confidences)
    for i in range(n_boot):
        draw = rng.integers(0, n, n)
        samples[i] = adaptive_ece(confidences[draw], correct[draw], n_bins)["ece"]
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "ece": point["ece"],
        "unstable": point["unstable"],
        "bins": point["bins"],
        "bootstrap_n": int(n_boot),
        "bootstrap_low": float(low),
        "bootstrap_high": float(high),
    }


def risk_coverage(confidences: np.ndarray, correct: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    rows = []
    for threshold in thresholds:
        answered = confidences >= float(threshold)
        count = int(answered.sum())
        error = None if count == 0 else float(1.0 - correct[answered].mean())
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(answered.mean()),
                "selective_error": error,
                "answered": count,
            }
        )
    return rows


def score_predictions(probabilities: np.ndarray, y: np.ndarray, n_classes: int, n_bins: int, n_boot: int, seed: int) -> dict:
    predicted = probabilities.argmax(axis=1)
    top = probabilities[np.arange(len(y)), predicted]
    correct = predicted == y
    return {
        "accuracy": accuracy(y, predicted),
        "macro_f1": macro_f1(y, predicted, n_classes),
        "nll": nll(probabilities, y),
        "brier": brier(probabilities, y),
        "ece": bootstrap_ece(top, correct, n_bins=n_bins, n_boot=n_boot, seed=seed),
    }


def selective_actions(
    label_names: tuple[str, ...],
    probabilities: np.ndarray,
    threshold: float,
    ood_flag: np.ndarray | None = None,
) -> dict:
    """Abstain without adding human_review or oos to the label set."""

    if any(name in FORBIDDEN for name in label_names):
        raise ValueError("human_review and oos are not classification labels")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    top_index = probabilities.argmax(axis=1)
    top_p = probabilities[np.arange(len(probabilities)), top_index]
    low = top_p < threshold
    ood = np.zeros(len(probabilities), dtype=bool) if ood_flag is None else np.asarray(ood_flag, dtype=bool)
    review = low | ood
    decisions: list[str | None] = []
    reasons: list[str | None] = []
    actions: list[str] = []
    for index, flagged in enumerate(review):
        if not flagged:
            decisions.append(label_names[int(top_index[index])])
            reasons.append(None)
            actions.append(label_names[int(top_index[index])])
            continue
        decisions.append(None)
        actions.append("human_review")
        if low[index] and ood[index]:
            reasons.append("below_threshold_and_ood")
        elif low[index]:
            reasons.append("below_threshold")
        else:
            reasons.append("ood")
    confidence = np.array([choice_confidence(row) for row in probabilities], dtype=np.float64)
    return {
        "decision": decisions,
        "review_action": actions,
        "requires_review": review.tolist(),
        "abstain_reason": reasons,
        "top_probability": top_p.tolist(),
        "confidence": confidence.tolist(),
    }
