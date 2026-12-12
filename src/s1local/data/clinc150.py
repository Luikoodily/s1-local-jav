"""CLINC150 full split. Out-of-scope rows are not a class."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

EXPECTED_COUNTS = {
    "train": 15000,
    "val": 3000,
    "test": 4500,
    "oos_train": 100,
    "oos_val": 100,
    "oos_test": 1000,
}
FORBIDDEN_LABELS = frozenset({"oos", "human_review"})


class DatasetError(ValueError):
    """Raised when the CLINC150 file is not the official full split."""


@dataclass(frozen=True)
class TextSplit:
    name: str
    texts: tuple[str, ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Clinc150:
    train: TextSplit
    val: TextSplit
    test: TextSplit
    oos_train: TextSplit
    oos_val: TextSplit
    oos_test: TextSplit
    label_names: tuple[str, ...]
    sha256: str

    def in_scope(self) -> tuple[TextSplit, TextSplit, TextSplit]:
        return (self.train, self.val, self.test)


def load_clinc150(path: Path) -> Clinc150:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise DatasetError("CLINC150 file must be a JSON object")
    missing = [key for key in EXPECTED_COUNTS if key not in payload]
    if missing:
        raise DatasetError(f"missing splits: {missing}")
    splits = {name: _split(name, payload[name]) for name in EXPECTED_COUNTS}
    label_names = tuple(sorted({label for label in splits["train"].labels}))
    if any(label in FORBIDDEN_LABELS for label in label_names):
        raise DatasetError("in-scope labels must not include oos or human_review")
    if len(label_names) != 150:
        raise DatasetError(f"expected 150 train intents, found {len(label_names)}")
    for name in ("val", "test"):
        unknown = set(splits[name].labels) - set(label_names)
        if unknown:
            raise DatasetError(f"{name} contains labels absent from train: {sorted(unknown)[:5]}")
    for name in ("oos_train", "oos_val", "oos_test"):
        if set(splits[name].labels) != {"oos"}:
            raise DatasetError(f"{name} must be labeled oos only")
    return Clinc150(
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        oos_train=splits["oos_train"],
        oos_val=splits["oos_val"],
        oos_test=splits["oos_test"],
        label_names=label_names,
        sha256=digest,
    )


def encode_labels(labels: tuple[str, ...] | list[str], label_names: tuple[str, ...]) -> list[int]:
    index = {name: i for i, name in enumerate(label_names)}
    encoded = []
    for label in labels:
        if label in FORBIDDEN_LABELS:
            raise DatasetError(f"{label} is not a classification label")
        if label not in index:
            raise DatasetError(f"unknown label {label}")
        encoded.append(index[label])
    return encoded


def overlap_count(left: tuple[str, ...] | list[str], right: tuple[str, ...] | list[str]) -> int:
    return len(set(left) & set(right))


def require_train_split(name: str) -> None:
    if name != "train":
        raise DatasetError(f"model fitting is allowed on train only, not {name}")


def _split(name: str, rows: object) -> TextSplit:
    if not isinstance(rows, list) or len(rows) != EXPECTED_COUNTS[name]:
        found = len(rows) if isinstance(rows, list) else type(rows).__name__
        raise DatasetError(f"{name} has {found} rows, expected {EXPECTED_COUNTS[name]}")
    texts: list[str] = []
    labels: list[str] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str) or not isinstance(row[1], str):
            raise DatasetError(f"{name} rows must be [text, label]")
        if not row[0].strip():
            raise DatasetError(f"{name} contains an empty text")
        texts.append(row[0])
        labels.append(row[1])
    return TextSplit(name=name, texts=tuple(texts), labels=tuple(labels))
