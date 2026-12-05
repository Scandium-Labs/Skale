"""Classification metrics with explicit averaging semantics."""

from __future__ import annotations

import numpy as np

__all__ = [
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


def _check(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("empty arrays")
    return a, b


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


def precision_score(y_true, y_pred, average: str = "binary", positive_label=None) -> float:
    """``TP / (TP + FP)``."""

    if average == "binary":
        tp, fp, _, _ = _binary_counts(y_true, y_pred, positive_label)
        return float(tp / (tp + fp)) if tp + fp else 0.0
    return _multiclass_average(y_true, y_pred, "precision", average)


def recall_score(y_true, y_pred, average: str = "binary", positive_label=None) -> float:
    """``TP / (TP + FN)`` (sensitivity)."""

    if average == "binary":
        tp, _, fn, _ = _binary_counts(y_true, y_pred, positive_label)
        return float(tp / (tp + fn)) if tp + fn else 0.0
    return _multiclass_average(y_true, y_pred, "recall", average)


def f1_score(y_true, y_pred, average: str = "binary", positive_label=None) -> float:
    """Harmonic mean of precision and recall."""

    if average == "binary":
        precision = precision_score(y_true, y_pred, "binary", positive_label)
        recall = recall_score(y_true, y_pred, "binary", positive_label)
        return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return _multiclass_average(y_true, y_pred, "f1", average)


def specificity_score(y_true, y_pred, positive_label=None) -> float:
    """True-negative rate ``TN / (TN + FP)``."""

    _, fp, _, tn = _binary_counts(y_true, y_pred, positive_label)
    return float(tn / (tn + fp)) if tn + fp else 0.0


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

    a = np.asarray(y_true).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float), eps, 1 - eps)
    if p.ndim == 1:
        return float(-np.mean(a * np.log(p) + (1 - a) * np.log(1 - p)))
    if p.ndim == 2:
        if a.ndim == 1:
            rows = np.arange(a.size)
            return float(-np.mean(np.log(p[rows, a.astype(int)])))
        return float(-np.mean(np.sum(a * np.log(p), axis=1)))
    raise ValueError("y_prob must be 1-D or 2-D")


def roc_auc_score(y_true, y_score, positive_label=None) -> float:
    """Rank-based ROC AUC (equivalent to the Mann–Whitney U statistic)."""

    a = np.asarray(y_true).ravel()
    scores = np.asarray(y_score, dtype=float).ravel()
    if a.shape != scores.shape:
        raise ValueError("shape mismatch")
    if positive_label is None:
        labels = np.unique(a)
        if labels.size != 2:
            raise ValueError("ROC AUC requires exactly two classes")
        positive_label = labels[1]
    positive = scores[a == positive_label]
    negative = scores[a != positive_label]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    greater = np.sum(positive[:, None] > negative[None, :])
    ties = np.sum(positive[:, None] == negative[None, :])
    return float((greater + 0.5 * ties) / (positive.size * negative.size))


def average_precision_score(y_true, y_score, positive_label=None) -> float:
    """Area under the precision–recall curve using the step-wise definition."""

    a = np.asarray(y_true).ravel()
    scores = np.asarray(y_score, dtype=float).ravel()
    if positive_label is None:
        labels = np.unique(a)
        if labels.size != 2:
            raise ValueError("PR AUC requires exactly two classes")
        positive_label = labels[1]
    binary = (a == positive_label).astype(int)
    order = np.argsort(-scores, kind="stable")
    binary = binary[order]
    scores = scores[order]
    cum_true = np.cumsum(binary)
    cum_false = np.cumsum(1 - binary)
    precision = cum_true / np.maximum(cum_true + cum_false, 1)
    recall = cum_true / max(binary.sum(), 1)
    # Average precision: sum of precision at each recall increment.
    delta_recall = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(precision * delta_recall))


def _multiclass_average(y_true, y_pred, metric: str, average: str) -> float:
    a, b = _check(y_true, y_pred)
    labels = np.unique(a)
    scores: list[float] = []
    weights: list[float] = []
    for label in labels:
        tp = float(np.sum((a == label) & (b == label)))
        fp = float(np.sum((a != label) & (b == label)))
        fn = float(np.sum((a == label) & (b != label)))
        if metric == "precision":
            score = tp / (tp + fp) if tp + fp else 0.0
        elif metric == "recall":
            score = tp / (tp + fn) if tp + fn else 0.0
        else:
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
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
