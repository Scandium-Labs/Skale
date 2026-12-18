"""K-means clustering with k-means++ initialisation.

Objective: ``J = Σ_k Σ_{x ∈ C_k} ‖x − μ_k‖²`` (inertia).

Lloyd's algorithm alternates assignment and centroid updates; each step cannot
increase ``J``, so the recorded inertia is monotonically non-increasing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...exceptions import DataError
from ..base import BaseModel, ClusterMixin

__all__ = ["KMeans", "KMeansHistory"]


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Pairwise squared distances using the norm identity, without 3-D arrays.

    ``||x - c||² = ||x||² + ||c||² - 2x·c``.  This avoids allocating an
    ``(n_samples, n_clusters, n_features)`` temporary.
    """

    x_norm = np.einsum("ij,ij->i", X, X)[:, None]
    c_norm = np.einsum("ij,ij->i", centers, centers)[None, :]
    distances = x_norm + c_norm - 2.0 * (X @ centers.T)
    return np.maximum(distances, 0.0)


@dataclass(slots=True)
class KMeansHistory:
    inertia: list[float] = field(default_factory=list)


class KMeans(ClusterMixin, BaseModel):
    """Hard k-means with multiple restarts.

    Parameters
    ----------
    n_clusters:
        Number of clusters ``k``.
    max_iter:
        Maximum Lloyd iterations per restart.
    tol:
        Convergence tolerance on centroid movement (squared).
    n_init:
        Number of independent initialisations; the lowest-inertia run wins.
    """

    name = "kmeans"

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-6,
        n_init: int = 10,
        seed: int | None = None,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        if n_init < 1:
            raise ValueError("n_init must be >= 1")
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.seed = seed
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = float("inf")
        self.n_iter_: int = 0
        self.history_: KMeansHistory | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> KMeans:
        X_arr = self._check_X(X)
        if self.n_clusters > X_arr.shape[0]:
            raise DataError(f"n_clusters={self.n_clusters} exceeds n_samples={X_arr.shape[0]}")
        rng = np.random.default_rng(self.seed)
        best: tuple[float, np.ndarray, np.ndarray, int, list[float]] | None = None
        for _ in range(self.n_init):
            centers = self._kmeans_plus_plus(X_arr, rng)
            labels, centers, inertia, iterations, trace = self._lloyd(X_arr, centers)
            if best is None or inertia < best[0]:
                best = (inertia, centers, labels, iterations, trace)
        if best is None:
            raise DataError("k-means failed to initialise")
        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_, trace = best
        self.history_ = KMeansHistory(trace)
        return self

    def _kmeans_plus_plus(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        centers = [X[rng.integers(n)]]
        closest = np.sum((X - centers[0]) ** 2, axis=1)
        for _ in range(1, self.n_clusters):
            probabilities = closest / closest.sum() if closest.sum() > 0 else None
            index = rng.choice(n, p=probabilities) if probabilities is not None else rng.integers(n)
            centers.append(X[index])
            closest = np.minimum(closest, np.sum((X - X[index]) ** 2, axis=1))
        return np.array(centers)

    def _lloyd(self, X: np.ndarray, centers: np.ndarray):
        trace: list[float] = []
        labels = np.zeros(X.shape[0], dtype=int)
        iterations = self.max_iter
        for step in range(1, self.max_iter + 1):
            iterations = step
            squared = _squared_distances(X, centers)
            labels = np.argmin(squared, axis=1)
            new_centers = centers.copy()
            for k in range(self.n_clusters):
                members = X[labels == k]
                if members.size:
                    new_centers[k] = members.mean(axis=0)
            shift = float(np.sum((new_centers - centers) ** 2))
            centers = new_centers
            inertia = float(np.sum(np.min(_squared_distances(X, centers), axis=1)))
            trace.append(inertia)
            if shift <= self.tol:
                break
        return labels, centers, inertia, iterations, trace

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise DataError("call fit before predict")
        X_arr = self._check_X(X)
        return np.argmin(_squared_distances(X_arr, self.cluster_centers_), axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        if self.labels_ is None:
            raise DataError("call fit before fit_predict")
        return self.labels_

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        return X_arr
