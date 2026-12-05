"""Dataset container with shape validation and lightweight metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..exceptions import DataError


@dataclass(slots=True)
class Dataset:
    """Features ``X`` and optional targets ``y``.

    ``X`` is always 2-D ``(n_samples, n_features)``.  A 1-D target is stored as
    ``(n_samples,)``; multiclass one-hot targets keep their 2-D shape.
    """

    X: np.ndarray
    y: np.ndarray | None = None
    feature_names: list[str] = field(default_factory=list)
    target_name: str = "target"
    name: str = "dataset"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=float)
        if self.X.ndim == 1:
            self.X = self.X.reshape(-1, 1)
        if self.X.ndim != 2:
            raise DataError(f"X must be 2-D, got shape {self.X.shape}")
        if not np.all(np.isfinite(self.X)):
            raise DataError("X contains NaN or infinite values")
        if self.y is not None:
            self.y = np.asarray(self.y)
            if self.y.ndim not in (1, 2):
                raise DataError(f"y must be 1-D or 2-D, got shape {self.y.shape}")
            if self.y.shape[0] != self.X.shape[0]:
                raise DataError(f"X has {self.X.shape[0]} rows but y has {self.y.shape[0]}")
        if not self.feature_names:
            self.feature_names = [f"x{i}" for i in range(self.X.shape[1])]
        elif len(self.feature_names) != self.X.shape[1]:
            raise DataError("feature_names length does not match X")

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def __len__(self) -> int:
        return self.n_samples

    def subset(self, indices: np.ndarray, name: str | None = None) -> Dataset:
        indices = np.asarray(indices)
        return Dataset(
            X=self.X[indices],
            y=None if self.y is None else self.y[indices],
            feature_names=list(self.feature_names),
            target_name=self.target_name,
            name=name or f"{self.name}[subset]",
            metadata=dict(self.metadata),
        )

    def summary(self) -> str:
        target = "none" if self.y is None else f"{self.y.shape}"
        return (
            f"Dataset({self.name}): {self.n_samples} samples, "
            f"{self.n_features} features, target={target}"
        )

    def __repr__(self) -> str:  # pragma: no cover - repr helper
        return self.summary()
