"""kNN distance on frozen embeddings. Higher distance means more out of scope."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


def mean_knn_distance(index_embeddings: np.ndarray, query_embeddings: np.ndarray, k: int) -> np.ndarray:
    if k < 1 or k > len(index_embeddings):
        raise ValueError("k must be between 1 and the index size")
    neighbors = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    neighbors.fit(np.asarray(index_embeddings, dtype=np.float64))
    distances, _ = neighbors.kneighbors(np.asarray(query_embeddings, dtype=np.float64))
    return distances.mean(axis=1)


def ood_auroc(in_scope_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    y = np.concatenate(
        [np.zeros(len(in_scope_scores), dtype=np.int64), np.ones(len(ood_scores), dtype=np.int64)]
    )
    scores = np.concatenate([in_scope_scores, ood_scores])
    return float(roc_auc_score(y, scores))
