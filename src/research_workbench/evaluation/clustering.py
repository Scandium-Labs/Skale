"""Clustering metrics.

Internal metrics (silhouette, Davies–Bouldin, Calinski–Harabasz) need only
features and labels.  External metrics (ARI, NMI) need ground-truth labels.
Mixing the two up is a common source of invalid claims, so they are documented
separately here.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "silhouette_score",
    "davies_bouldin_score",
    "calinski_harabasz_score",
    "adjusted_rand_score",
    "normalized_mutual_info_score",
]


def _pairwise_distances(X: np.ndarray) -> np.ndarray:
    squared = np.sum(X * X, axis=1)
    distances = squared[:, None] + squared[None, :] - 2.0 * (X @ X.T)
    return np.sqrt(np.maximum(distances, 0.0))


def silhouette_score(
    X: np.ndarray,
    labels: np.ndarray,
    sample_size: int | None = None,
    seed: int | None = None,
) -> float:
    """Mean silhouette ``(b − a) / max(a, b)`` over samples.

    ``a`` is the mean distance to the own cluster and ``b`` the mean distance to
    the nearest other cluster.  Singleton clusters are assigned a score of 0
    rather than being silently dropped.
    """

    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels).ravel()
    if X_arr.ndim != 2:
        raise ValueError("X must be 2-D")
    if X_arr.shape[0] != labels_arr.size:
        raise ValueError("X and labels have different lengths")
    unique = np.unique(labels_arr)
    if unique.size < 2 or unique.size >= X_arr.shape[0]:
        raise ValueError("silhouette requires at least 2 clusters and fewer clusters than samples")
    if sample_size is not None and sample_size < X_arr.shape[0]:
        rng = np.random.default_rng(seed)
        indices = rng.choice(X_arr.shape[0], size=sample_size, replace=False)
        X_arr, labels_arr = X_arr[indices], labels_arr[indices]
    distances = _pairwise_distances(X_arr)
    scores = np.zeros(X_arr.shape[0])
    for index in range(X_arr.shape[0]):
        own = labels_arr == labels_arr[index]
        if np.sum(own) <= 1:
            continue
        own_without_self = own.copy()
        own_without_self[index] = False
        a = float(np.mean(distances[index, own_without_self]))
        b = float(
            min(
                np.mean(distances[index, labels_arr == other])
                for other in unique
                if other != labels_arr[index]
            )
        )
        scores[index] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(np.mean(scores))


def davies_bouldin_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Lower is better: average worst-case ratio of within- to between-cluster spread."""

    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels).ravel()
    unique = np.unique(labels_arr)
    if unique.size < 2:
        raise ValueError("Davies–Bouldin requires at least two clusters")
    centroids = np.array([X_arr[labels_arr == label].mean(axis=0) for label in unique])
    scatter = np.array(
        [
            np.mean(np.linalg.norm(X_arr[labels_arr == label] - centroid, axis=1))
            for label, centroid in zip(unique, centroids, strict=True)
        ]
    )
    distances = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    ratios = []
    for i in range(unique.size):
        candidates = [
            (scatter[i] + scatter[j]) / distances[i, j]
            for j in range(unique.size)
            if i != j and distances[i, j] > 0
        ]
        if candidates:
            ratios.append(max(candidates))
    return float(np.mean(ratios)) if ratios else float("inf")


def calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Higher is better: between-cluster dispersion / within-cluster dispersion."""

    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels).ravel()
    unique = np.unique(labels_arr)
    n = X_arr.shape[0]
    k = unique.size
    if k < 2 or k >= n:
        raise ValueError("Calinski–Harabasz requires 2 <= k < n")
    global_mean = X_arr.mean(axis=0)
    between = 0.0
    within = 0.0
    for label in unique:
        members = X_arr[labels_arr == label]
        centroid = members.mean(axis=0)
        between += members.shape[0] * np.sum((centroid - global_mean) ** 2)
        within += np.sum((members - centroid) ** 2)
    if within == 0:
        return float("inf")
    return float((between / (k - 1)) / (within / (n - k)))


def _contingency(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    labels_a, inverse_a = np.unique(a, return_inverse=True)
    labels_b, inverse_b = np.unique(b, return_inverse=True)
    table = np.zeros((labels_a.size, labels_b.size), dtype=float)
    for i, j in zip(inverse_a, inverse_b, strict=True):
        table[i, j] += 1
    return table


def adjusted_rand_score(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Rand index corrected for chance (1.0 = identical partitions)."""

    a = np.asarray(labels_true).ravel()
    b = np.asarray(labels_pred).ravel()
    table = _contingency(a, b)
    n = a.size

    def comb2(x: np.ndarray) -> np.ndarray:
        return x * (x - 1.0) / 2.0

    sum_comb = np.sum(comb2(table))
    sum_a = np.sum(comb2(table.sum(axis=1)))
    sum_b = np.sum(comb2(table.sum(axis=0)))
    total = comb2(np.array(float(n)))
    expected = sum_a * sum_b / total if total else 0.0
    maximum = 0.5 * (sum_a + sum_b)
    if maximum == expected:
        return 1.0
    return float((sum_comb - expected) / (maximum - expected))


def normalized_mutual_info_score(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """NMI with arithmetic normalisation; 1.0 means identical partitions."""

    a = np.asarray(labels_true).ravel()
    b = np.asarray(labels_pred).ravel()
    table = _contingency(a, b)
    n = a.size
    pij = table / n
    pi = pij.sum(axis=1)
    pj = pij.sum(axis=0)
    nonzero = pij > 0
    mutual = float(
        np.sum(pij[nonzero] * np.log(pij[nonzero] / (pi[:, None] * pj[None, :])[nonzero]))
    )
    entropy_a = float(-np.sum(pi[pi > 0] * np.log(pi[pi > 0])))
    entropy_b = float(-np.sum(pj[pj > 0] * np.log(pj[pj > 0])))
    denominator = 0.5 * (entropy_a + entropy_b)
    return float(mutual / denominator) if denominator else 1.0
