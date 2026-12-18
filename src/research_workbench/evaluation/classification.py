"""Classification metrics with explicit averaging semantics."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import rankdata

__all__ = [
    "UndefinedMetricWarning",
    "confusion_matrix",
    "accuracy_score",
    "precision_score",
    "recall_score",
    "f1_score",
    "specificity_score",
    "balanced_accuracy_score",
    "matthews_corrcoef",
    "cohen_kappa",
    "log_loss",
    "roc_auc_score",
    "average_precision_score",
    "classification_report",
]


class UndefinedMetricWarning(RuntimeWarning):
    """Warning raised when a metric ratio has a zero denominator."""


def _check(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("empty arrays")
    for name, values in (("y_true", a), ("y_pred", b)):
        if values.dtype.kind in "fc" and not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains NaN or infinity")
    return a, b


def _validate_scores(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_true).ravel()
    s = np.asarray(y_score, dtype=float).ravel()
    if a.shape != s.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {s.shape}")
    if a.size == 0:
        raise ValueError("empty arrays")
    if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
        raise ValueError("y_true contains NaN or infinity")
    if not np.all(np.isfinite(s)):
        raise ValueError("y_score contains NaN or infinity")
    return a, s


def _validate_probabilities(y_prob) -> np.ndarray:
    p = np.asarray(y_prob, dtype=float)
    if p.size == 0:
        raise ValueError("empty probability array")
    if not np.all(np.isfinite(p)):
        raise ValueError("probability values must be finite")
    if p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("probability values must be within [0, 1]")
    return p


def _validate_zero_division(zero_division) -> None:
    if zero_division not in {"warn", 0, 1}:
        raise ValueError("zero_division must be 'warn', 0 or 1")


def _ratio(
    numerator: float,
    denominator: float,
    zero_division: str | int,
    metric_name: str,
) -> float:
    if denominator > 0:
        return float(numerator / denominator)
    if zero_division == "warn":
        warnings.warn(
            f"{metric_name} is ill-defined and set to 0.0 because the denominator is zero",
            UndefinedMetricWarning,
            stacklevel=3,
        )
        return 0.0
    return float(zero_division)


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Rows are true classes, columns are predicted classes."""

    a, b = _check(y_true, y_pred)
    labels = np.unique(np.concatenate([a, b])) if labels is None else np.asarray(labels)
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((labels.size, labels.size), dtype=int)
    for true, predicted in zip(a, b, strict=True):
        matrix[index[true], index[predicted]] += 1
    return matrix


def accuracy_score(y_true, y_pred) -> float:
    a, b = _check(y_true, y_pred)
    return float(np.mean(a == b))


def _binary_counts(y_true, y_pred, positive_label=None) -> tuple[float, float, float, float]:
    a, b = _check(y_true, y_pred)
    labels = np.unique(a)
    if positive_label is None:
        if labels.size != 2:
            raise ValueError("binary metric requires exactly two classes; pass positive_label")
        positive_label = labels[1]
    tp = float(np.sum((a == positive_label) & (b == positive_label)))
    fp = float(np.sum((a != positive_label) & (b == positive_label)))
    fn = float(np.sum((a == positive_label) & (b != positive_label)))
    tn = float(np.sum((a != positive_label) & (b != positive_label)))
    return tp, fp, fn, tn


def precision_score(
    y_true,
    y_pred,
    average: str = "binary",
    positive_label=None,
    zero_division: str | int = "warn",
) -> float:
    """``TP / (TP + FP)``."""

    _validate_zero_division(zero_division)
    if average == "binary":
        tp, fp, _, _ = _binary_counts(y_true, y_pred, positive_label)
        return _ratio(tp, tp + fp, zero_division, "precision")
    return _multiclass_average(y_true, y_pred, "precision", average, zero_division)


def recall_score(
    y_true,
    y_pred,
    average: str = "binary",
    positive_label=None,
    zero_division: str | int = "warn",
) -> float:
    """``TP / (TP + FN)`` (sensitivity)."""

    _validate_zero_division(zero_division)
    if average == "binary":
        tp, _, fn, _ = _binary_counts(y_true, y_pred, positive_label)
        return _ratio(tp, tp + fn, zero_division, "recall")
    return _multiclass_average(y_true, y_pred, "recall", average, zero_division)


def f1_score(
    y_true,
    y_pred,
    average: str = "binary",
    positive_label=None,
    zero_division: str | int = "warn",
) -> float:
    """Harmonic mean of precision and recall."""

    _validate_zero_division(zero_division)
    if average == "binary":
        tp, fp, fn, _ = _binary_counts(y_true, y_pred, positive_label)
        precision = _ratio(tp, tp + fp, zero_division, "precision")
        recall = _ratio(tp, tp + fn, zero_division, "recall")
        return _ratio(2 * precision * recall, precision + recall, zero_division, "f1")
    return _multiclass_average(y_true, y_pred, "f1", average, zero_division)


def specificity_score(
    y_true,
    y_pred,
    positive_label=None,
    zero_division: str | int = "warn",
) -> float:
    """True-negative rate ``TN / (TN + FP)``."""

    _validate_zero_division(zero_division)
    _, fp, _, tn = _binary_counts(y_true, y_pred, positive_label)
    return _ratio(tn, tn + fp, zero_division, "specificity")


def balanced_accuracy_score(y_true, y_pred) -> float:
    """Mean per-class recall; ignores class frequency by design."""

    a, b = _check(y_true, y_pred)
    recalls = []
    for label in np.unique(a):
        recalls.append(float(np.mean(b[a == label] == label)))
    return float(np.mean(recalls))


def matthews_corrcoef(y_true, y_pred, positive_label=None) -> float:
    """Matthews correlation coefficient (range ``[-1, 1]``)."""

    tp, fp, fn, tn = _binary_counts(y_true, y_pred, positive_label)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0
    return float((tp * tn - fp * fn) / denominator)


def cohen_kappa(y_true, y_pred) -> float:
    """Agreement corrected for chance."""

    a, b = _check(y_true, y_pred)
    labels = np.unique(np.concatenate([a, b]))
    n = a.size
    observed = np.mean(a == b)
    expected = sum((np.sum(a == label) / n) * (np.sum(b == label) / n) for label in labels)
    return float((observed - expected) / (1 - expected)) if expected < 1 else 0.0


def log_loss(y_true, y_prob, eps: float = 1e-15) -> float:
    """Binary or multiclass log loss.  ``y_prob`` must be a probability array."""

    if not 0.0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    a = np.asarray(y_true).ravel()
    p = _validate_probabilities(y_prob)
    if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
        raise ValueError("y_true contains NaN or infinity")
    if p.ndim == 1:
        if a.shape != p.shape:
            raise ValueError(f"shape mismatch: {a.shape} vs {p.shape}")
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("binary log_loss requires y_true values in {0, 1}")
        clipped = np.clip(p, eps, 1.0 - eps)
        return float(-np.mean(a * np.log(clipped) + (1 - a) * np.log(1 - clipped)))
    if p.ndim == 2:
        if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("probability rows must sum to 1")
        clipped = np.clip(p, eps, 1.0 - eps)
        if a.ndim == 1:
            if a.size != p.shape[0]:
                raise ValueError(f"shape mismatch: {a.shape} vs {p.shape}")
            labels = a.astype(int)
            if not np.all(a == labels) or labels.min() < 0 or labels.max() >= p.shape[1]:
                raise ValueError("y_true contains invalid class indices")
            rows = np.arange(a.size)
            return float(-np.mean(np.log(clipped[rows, labels])))
        if a.shape != p.shape:
            raise ValueError(f"shape mismatch: {a.shape} vs {p.shape}")
        return float(-np.mean(np.sum(a * np.log(clipped), axis=1)))
    raise ValueError("y_prob must be 1-D or 2-D")


def roc_auc_score(y_true, y_score, positive_label=None) -> float:
    """Rank-based ROC AUC (equivalent to the Mann–Whitney U statistic)."""

    a, scores = _validate_scores(y_true, y_score)
    if positive_label is None:
        labels = np.unique(a)
        if labels.size != 2:
            raise ValueError("ROC AUC requires exactly two classes")
        positive_label = labels[1]
    positive = a == positive_label
    n_pos = int(positive.sum())
    n_neg = int(a.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision_score(y_true, y_score, positive_label=None) -> float:
    """Area under the precision–recall curve using the step-wise definition."""

    a, scores = _validate_scores(y_true, y_score)
    if positive_label is None:
        labels = np.unique(a)
        if labels.size != 2:
            raise ValueError("PR AUC requires exactly two classes")
        positive_label = labels[1]
    binary = (a == positive_label).astype(int)
    n_pos = int(binary.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    binary = binary[order]
    # One precision/recall point per distinct threshold; tied scores share an
    # operating point and must not depend on input row order.
    last_of_group = np.r_[np.where(np.diff(scores))[0], scores.size - 1]
    tp = np.cumsum(binary)[last_of_group]
    fp = (last_of_group + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _multiclass_average(
    y_true,
    y_pred,
    metric: str,
    average: str,
    zero_division: str | int = "warn",
) -> float:
    a, b = _check(y_true, y_pred)
    labels = np.unique(a)
    scores: list[float] = []
    weights: list[float] = []
    for label in labels:
        tp = float(np.sum((a == label) & (b == label)))
        fp = float(np.sum((a != label) & (b == label)))
        fn = float(np.sum((a == label) & (b != label)))
        if metric == "precision":
            score = _ratio(tp, tp + fp, zero_division, "precision")
        elif metric == "recall":
            score = _ratio(tp, tp + fn, zero_division, "recall")
        else:
            precision = _ratio(tp, tp + fp, zero_division, "precision")
            recall = _ratio(tp, tp + fn, zero_division, "recall")
            score = _ratio(2 * precision * recall, precision + recall, zero_division, "f1")
        scores.append(float(score))
        weights.append(float(np.sum(a == label)))
    if average == "macro":
        return float(np.mean(scores))
    if average == "weighted":
        return float(np.average(scores, weights=weights))
    raise ValueError(f"unknown average {average!r}; use 'binary', 'macro' or 'weighted'")


def classification_report(y_true, y_pred) -> str:
    """Plain-text per-class precision/recall/F1 and support."""

    a, b = _check(y_true, y_pred)
    labels = np.unique(np.concatenate([a, b]))
    lines = [f"{'class':>8}{'precision':>12}{'recall':>10}{'f1':>10}{'support':>10}"]
    lines.append("-" * 50)
    for label in labels:
        tp = np.sum((a == label) & (b == label))
        fp = np.sum((a != label) & (b == label))
        fn = np.sum((a == label) & (b != label))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        lines.append(
            f"{str(label):>8}{precision:>12.3f}{recall:>10.3f}{f1:>10.3f}{int(np.sum(a == label)):>10d}"
        )
    lines.append("-" * 50)
    lines.append(
        f"{'accuracy':>8}{accuracy_score(a, b):>12.3f}"
        f"{'macro-F1':>10}{f1_score(a, b, average='macro'):>10.3f}"
    )
    return "\n".join(lines)
