import json
from pathlib import Path

import numpy as np
import pytest
import torch

from s1local.data.clinc150 import DatasetError, encode_labels, load_clinc150, overlap_count, require_train_split
from s1local.eval.metrics import adaptive_ece, nll, score_predictions, selective_actions, softmax_rows
from s1local.eval.ood import mean_knn_distance, ood_auroc
from s1local.model.baselines import fit_tfidf, make_vectorizer, oof_logits
from s1local.model.embed import mean_pool

DATA = Path(r"D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\data\clinc150\data_full.json")


def test_official_split_is_isolated_and_has_no_review_label():
    data = load_clinc150(DATA)
    assert len(data.train.texts) == 15000
    assert len(data.val.texts) == 3000
    assert len(data.test.texts) == 4500
    assert len(data.oos_test.texts) == 1000
    assert "human_review" not in data.label_names
    assert "oos" not in data.label_names
    assert len(data.label_names) == 150
    assert set(data.oos_test.labels) == {"oos"}
    encode_labels(data.train.labels, data.label_names)
    with pytest.raises(DatasetError):
        encode_labels(("human_review",), data.label_names)
    with pytest.raises(DatasetError):
        require_train_split("test")
    assert overlap_count(data.train.texts, data.test.texts) == overlap_count(data.train.texts, data.test.texts)


def test_bad_split_size_is_rejected(tmp_path: Path):
    payload = {name: [["text", "oos"]] for name in ("train", "val", "test", "oos_train", "oos_val", "oos_test")}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_clinc150(path)


def test_tfidf_fit_does_not_learn_a_test_only_token():
    vectorizer = make_vectorizer(max_features=100, min_df=1)
    vectorizer.fit(["alpha beta", "alpha gamma"])
    vectorizer.transform(["alpha zetaquark"])
    assert "zetaquark" not in vectorizer.vocabulary_
    _, train_matrix, other = fit_tfidf(
        ["alpha beta", "alpha gamma"],
        ["alpha zetaquark"],
        split_name="train",
        max_features=100,
        min_df=1,
    )
    assert train_matrix.shape[0] == 2
    assert other.shape[0] == 1
    with pytest.raises(DatasetError):
        fit_tfidf(["a"], ["b"], split_name="test", max_features=10, min_df=1)


def test_mean_pool_ignores_padding():
    hidden = torch.tensor([[[1.0, 0.0], [100.0, 0.0]]])
    mask = torch.tensor([[1, 0]])
    pooled = mean_pool(hidden, mask)
    assert torch.allclose(pooled, torch.tensor([[1.0, 0.0]]))


def test_oof_covers_every_train_row_once():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 3))
    y = np.array([0, 1, 2, 3] * 10)
    logits = oof_logits(features, y, C=1.0, seed=0, n_classes=4, n_splits=5, dense=True, max_iter=50)
    assert logits.shape == (40, 4)
    probabilities = softmax_rows(logits, 1.0)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_temperature_changes_nll_but_not_the_label_count():
    logits = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float64)
    y = np.array([0, 1, 2])
    before = score_predictions(softmax_rows(logits, 1.0), y, 3, n_bins=1, n_boot=20, seed=0)
    after = score_predictions(softmax_rows(logits, 2.0), y, 3, n_bins=1, n_boot=20, seed=0)
    assert before["accuracy"] == after["accuracy"] == 1.0
    assert after["nll"] > before["nll"]
    perfect = np.eye(2)
    assert nll(perfect, np.array([0, 1])) < 1e-6
    ece = adaptive_ece(np.array([1.0, 1.0]), np.array([True, True]), n_bins=1)
    assert ece["ece"] == pytest.approx(0.0)


def test_below_threshold_reviews_without_adding_a_class():
    labels = ("refund", "replacement")
    probabilities = np.array([[0.55, 0.45], [0.9, 0.1]])
    actions = selective_actions(labels, probabilities, threshold=0.8)
    assert actions["decision"][0] is None
    assert actions["requires_review"][0] is True
    assert actions["review_action"][0] == "human_review"
    assert actions["abstain_reason"][0] == "below_threshold"
    assert actions["decision"][1] == "refund"
    assert "human_review" not in labels
    with pytest.raises(ValueError):
        selective_actions(("refund", "human_review"), probabilities, 0.5)


def test_knn_distance_ranks_a_far_point_as_ood():
    index = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float64)
    index = index / np.linalg.norm(index, axis=1, keepdims=True)
    near = index[:1]
    far = np.array([[0.0, 1.0]], dtype=np.float64)
    near_d = mean_knn_distance(index, near, k=2)
    far_d = mean_knn_distance(index, far, k=2)
    assert far_d[0] > near_d[0]
    assert ood_auroc(near_d, far_d) == 1.0
