"""Majority, TF-IDF, and logistic-regression probes. No encoder updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from s1local.data.clinc150 import require_train_split


@dataclass(frozen=True)
class CChoice:
    C: float
    macro_f1: float
    rows: tuple[dict[str, float], ...]


def make_vectorizer(max_features: int = 30000, min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        dtype=np.float32,
    )


def fit_tfidf(
    train_texts: list[str],
    other_texts: list[str],
    *,
    split_name: str,
    max_features: int,
    min_df: int,
):
    require_train_split(split_name)
    vectorizer = make_vectorizer(max_features=max_features, min_df=min_df)
    train_matrix = vectorizer.fit_transform(train_texts)
    other_matrix = vectorizer.transform(other_texts)
    return vectorizer, train_matrix, other_matrix


def make_classifier(C: float, seed: int, *, dense: bool, max_iter: int) -> LogisticRegression:
    solver = "lbfgs" if dense else "saga"
    return LogisticRegression(
        C=C,
        solver=solver,
        max_iter=max_iter,
        tol=1e-3,
        random_state=seed,
    )


def class_logits(classifier: LogisticRegression, features, n_classes: int) -> np.ndarray:
    raw = np.asarray(classifier.decision_function(features), dtype=np.float64)
    if raw.ndim != 2 or set(int(c) for c in classifier.classes_) != set(range(n_classes)):
        raise RuntimeError("classifier must expose one column per train class")
    logits = np.zeros((raw.shape[0], n_classes), dtype=np.float64)
    for column, class_id in enumerate(classifier.classes_):
        logits[:, int(class_id)] = raw[:, column]
    return logits


def majority_logits(y_train: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    if counts.sum() <= 0 or (counts == 0).any():
        raise RuntimeError("majority baseline expects every train class at least once")
    return np.log(counts / counts.sum())


def repeat_logits(row: np.ndarray, n_rows: int) -> np.ndarray:
    return np.repeat(row.reshape(1, -1), n_rows, axis=0)


def oof_logits(
    features,
    y: np.ndarray,
    *,
    C: float,
    seed: int,
    n_classes: int,
    n_splits: int,
    dense: bool,
    max_iter: int,
) -> np.ndarray:
    """Out-of-fold logits. Each row is predicted by a model that did not train on it."""

    folders = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    logits = np.zeros((len(y), n_classes), dtype=np.float64)
    covered = np.zeros(len(y), dtype=bool)
    y = np.asarray(y)
    for train_index, held_index in folders.split(np.zeros(len(y)), y):
        classifier = make_classifier(C, seed, dense=dense, max_iter=max_iter)
        classifier.fit(features[train_index], y[train_index])
        logits[held_index] = class_logits(classifier, features[held_index], n_classes)
        covered[held_index] = True
    if not covered.all():
        raise RuntimeError("out-of-fold split missed a training row")
    return logits


def oof_tfidf_logits(
    texts: list[str],
    y: np.ndarray,
    *,
    C: float,
    seed: int,
    n_classes: int,
    n_splits: int,
    max_features: int,
    min_df: int,
    max_iter: int,
) -> np.ndarray:
    """Refit TF-IDF inside each fold so held-out rows do not affect the vocabulary."""

    folders = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    logits = np.zeros((len(y), n_classes), dtype=np.float64)
    covered = np.zeros(len(y), dtype=bool)
    y = np.asarray(y)
    for train_index, held_index in folders.split(np.zeros(len(y)), y):
        vectorizer = make_vectorizer(max_features=max_features, min_df=min_df)
        train_text = [texts[i] for i in train_index]
        held_text = [texts[i] for i in held_index]
        train_matrix = vectorizer.fit_transform(train_text)
        held_matrix = vectorizer.transform(held_text)
        classifier = make_classifier(C, seed, dense=False, max_iter=max_iter)
        classifier.fit(train_matrix, y[train_index])
        logits[held_index] = class_logits(classifier, held_matrix, n_classes)
        covered[held_index] = True
    if not covered.all():
        raise RuntimeError("out-of-fold split missed a training row")
    return logits


def select_c(
    train_features,
    y_train: np.ndarray,
    val_features,
    y_val: np.ndarray,
    grid: list[float],
    *,
    seed: int,
    n_classes: int,
    dense: bool,
    max_iter: int,
    macro_f1,
) -> CChoice:
    rows = []
    for C in grid:
        classifier = make_classifier(C, seed, dense=dense, max_iter=max_iter)
        classifier.fit(train_features, y_train)
        probabilities = _softmax(class_logits(classifier, val_features, n_classes))
        score = macro_f1(y_val, probabilities.argmax(axis=1), n_classes)
        rows.append({"C": float(C), "macro_f1": float(score)})
    winner = sorted(rows, key=lambda row: (-row["macro_f1"], row["C"]))[0]
    return CChoice(C=winner["C"], macro_f1=winner["macro_f1"], rows=tuple(rows))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
