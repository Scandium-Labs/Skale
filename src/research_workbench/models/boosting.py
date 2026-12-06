"""Gradient-boosting regression with transparent regression trees.

Scope: squared-error gradient boosting with shallow CART regression trees.  No
classification objective, early stopping or quantile loss yet.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import DataError
from .base import BaseModel, RegressorMixin
from .trees import DecisionTreeRegressor

__all__ = ["GradientBoostingRegressor"]


class GradientBoostingRegressor(RegressorMixin, BaseModel):
    """Sequential residual fitting with a shrinkage learning rate."""

    name = "gradient_boosting_regressor"

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        seed: int | None = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must be in (0, 1]")
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.seed = seed
        self.estimators_: list[DecisionTreeRegressor] = []
        self.base_prediction_: float = 0.0
        self.feature_importances_: np.ndarray | None = None
        self.train_loss_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingRegressor:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        if X_arr.shape[0] == 0:
            raise DataError("cannot fit an empty dataset")
        rng = np.random.default_rng(self.seed)
        self.base_prediction_ = float(np.mean(y_arr))
        prediction = np.full(y_arr.shape, self.base_prediction_)
        self.estimators_ = []
        self.train_loss_ = []
        importances = np.zeros(X_arr.shape[1])
        for _index in range(self.n_estimators):
            residual = y_arr - prediction
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            if self.subsample < 1.0:
                indices = rng.choice(
                    X_arr.shape[0],
                    size=max(2, int(self.subsample * X_arr.shape[0])),
                    replace=False,
                )
                tree.fit(X_arr[indices], residual[indices])
            else:
                tree.fit(X_arr, residual)
            prediction = prediction + self.learning_rate * tree.predict(X_arr)
            self.estimators_.append(tree)
            self.train_loss_.append(float(np.mean((y_arr - prediction) ** 2)))
            if tree.feature_importances_ is not None:
                importances += tree.feature_importances_
        self.feature_importances_ = importances / max(1, self.n_estimators)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.estimators_:
            raise DataError("call fit before predict")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        prediction = np.full(X_arr.shape[0], self.base_prediction_)
        for tree in self.estimators_:
            prediction += self.learning_rate * tree.predict(X_arr)
        return prediction

    def staged_predict(self, X: np.ndarray):
        """Yield predictions after each boosting round (for learning curves)."""

        if not self.estimators_:
            raise DataError("call fit before predict")
        X_arr = np.asarray(X, dtype=float)
        prediction = np.full(X_arr.shape[0], self.base_prediction_)
        for tree in self.estimators_:
            prediction += self.learning_rate * tree.predict(X_arr)
            yield prediction.copy()
