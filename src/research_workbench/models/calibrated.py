"""Sigmoid probability calibration fitted on out-of-fold training scores."""

from __future__ import annotations

import copy
import inspect
from typing import Any

import numpy as np

from ..exceptions import DataError
from .base import BaseModel, ClassifierMixin
from .linear.logistic_regression import LogisticRegression

__all__ = ["CalibratedClassifier"]


def _make_estimator(factory, seed: int):
    if callable(factory) and not hasattr(factory, "fit"):
        parameters = inspect.signature(factory).parameters
        return factory(seed=seed) if "seed" in parameters else factory()
    estimator = copy.deepcopy(factory)
    if hasattr(estimator, "seed"):
        estimator.seed = seed
    return estimator


class CalibratedClassifier(ClassifierMixin, BaseModel):
    """Wrap a binary classifier and fit a sigmoid calibrator on OOF scores.

    Calibration is fitted on out-of-fold predictions from the training data, not
    the test set.  Only sigmoid (Platt) calibration is implemented.
    """

    name = "calibrated_classifier"

    def __init__(
        self,
        estimator_factory,
        method: str = "sigmoid",
        cv: int = 5,
        seed: int = 0,
    ) -> None:
        if method != "sigmoid":
            raise ValueError("only method='sigmoid' is implemented")
        if cv < 2:
            raise ValueError("cv must be >= 2")
        self.estimator_factory = estimator_factory
        self.method = method
        self.cv = int(cv)
        self.seed = seed
        self.estimator: Any | None = None
        self.calibrator: LogisticRegression | None = None
        self.classes_: np.ndarray | None = None
        self.calibration_source_ = "out_of_fold_train"

    def _scores(self, estimator, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if hasattr(estimator, "decision_function"):
            return np.asarray(estimator.decision_function(X_arr), dtype=float).ravel()
        if hasattr(estimator, "predict_proba"):
            probabilities = np.asarray(estimator.predict_proba(X_arr), dtype=float)
            if probabilities.ndim != 2 or probabilities.shape[1] != 2:
                raise DataError("calibrated classifier requires binary probabilities")
            positive = np.clip(probabilities[:, 1], 1e-12, 1.0 - 1e-12)
            return np.log(positive / (1.0 - positive))
        raise DataError("estimator needs decision_function or binary predict_proba")

    def fit(self, X: np.ndarray, y: np.ndarray) -> CalibratedClassifier:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different numbers of rows")
        self.classes_ = np.unique(y_arr)
        if self.classes_.size != 2:
            raise DataError("calibration requires exactly two classes")
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(X_arr.shape[0])
        folds = np.array_split(order, self.cv)
        scores = []
        targets = []
        for fold_index, test_index in enumerate(folds):
            train_index = np.setdiff1d(order, test_index, assume_unique=True)
            estimator = _make_estimator(self.estimator_factory, self.seed + fold_index)
            estimator.fit(X_arr[train_index], y_arr[train_index])
            scores.append(self._scores(estimator, X_arr[test_index]))
            targets.append(y_arr[test_index])
        oof_scores = np.concatenate(scores)
        oof_targets = np.concatenate(targets)
        self.calibrator = LogisticRegression(learning_rate=0.5, epochs=500, fit_intercept=True).fit(
            oof_scores.reshape(-1, 1), oof_targets
        )
        self.estimator = _make_estimator(self.estimator_factory, self.seed)
        self.estimator.fit(X_arr, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None or self.calibrator is None:
            raise DataError("call fit before predict_proba")
        scores = self._scores(self.estimator, X)
        return np.asarray(self.calibrator.predict_proba(scores.reshape(-1, 1)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise DataError("call fit before predict")
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def get_config(self) -> dict:
        return {"method": self.method, "cv": self.cv, "seed": self.seed}
