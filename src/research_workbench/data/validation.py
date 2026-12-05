"""Dataset validation and leakage checks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..exceptions import DataError

__all__ = [
    "ValidationReport",
    "validate_dataset",
    "class_balance",
    "check_duplicates",
    "leakage_report",
]


@dataclass(slots=True)
class ValidationReport:
    ok: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)

    def raise_if_invalid(self) -> None:
        if not self.ok:
            raise DataError("; ".join(self.issues))

    def summary(self) -> str:
        if self.ok and not self.warnings:
            return "Validation passed."
        lines = ["Validation report:"]
        lines += [f"  ERROR: {issue}" for issue in self.issues]
        lines += [f"  WARNING: {warning}" for warning in self.warnings]
        return "\n".join(lines)


def validate_dataset(X: np.ndarray, y: np.ndarray | None = None) -> ValidationReport:
    """Check shapes, finiteness and class counts."""

    issues: list[str] = []
    warnings: list[str] = []
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        issues.append(f"X must be 2-D, got {X_arr.ndim}-D")
    if X_arr.size == 0:
        issues.append("X is empty")
    elif not np.all(np.isfinite(X_arr)):
        issues.append("X contains NaN or infinite values")
    if X_arr.ndim == 2 and X_arr.shape[1] == 0:
        issues.append("X has zero features")
    stats: dict[str, object] = {"n_samples": int(X_arr.shape[0]) if X_arr.ndim >= 1 else 0}
    if y is not None:
        y_arr = np.asarray(y)
        if y_arr.shape[0] != X_arr.shape[0]:
            issues.append("X and y have different numbers of rows")
        stats["target_shape"] = list(y_arr.shape)
        if y_arr.ndim == 1 and y_arr.size:
            unique, counts = np.unique(y_arr, return_counts=True)
            stats["classes"] = {str(u): int(c) for u, c in zip(unique, counts, strict=True)}
            if unique.size > 1:
                imbalance = counts.min() / counts.max()
                stats["imbalance_ratio"] = float(imbalance)
                if imbalance < 0.1:
                    warnings.append(
                        f"severe class imbalance (minority/majority = {imbalance:.2%}); "
                        "accuracy will be misleading"
                    )
        if y_arr.size and not np.all(np.isfinite(np.asarray(y_arr, dtype=float))):
            issues.append("y contains NaN or infinite values")
    return ValidationReport(not issues, issues, warnings, stats)


def class_balance(y: np.ndarray) -> dict[int | str, float]:
    """Return the empirical class prior, not just raw counts."""

    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("class_balance expects 1-D labels")
    unique, counts = np.unique(labels, return_counts=True)
    total = counts.sum()
    return {
        int(u) if np.issubdtype(type(u), np.integer) else str(u): float(c / total)
        for u, c in zip(unique, counts, strict=True)
    }


def check_duplicates(X: np.ndarray) -> dict[str, object]:
    """Detect exact duplicate rows and report how many exist."""

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2-D")
    _, counts = np.unique(X_arr, axis=0, return_counts=True)
    duplicates = int(np.sum(counts > 1))
    return {
        "duplicate_rows": duplicates,
        "duplicate_fraction": float(duplicates / X_arr.shape[0]) if X_arr.shape[0] else 0.0,
    }


def leakage_report(train_X: np.ndarray, test_X: np.ndarray) -> dict[str, object]:
    """Find identical rows shared between train and test splits.

    Exact overlap is the clearest form of leakage.  Near-duplicate detection and
    temporal leakage require domain-specific checks and are not claimed here.
    """

    train_arr = np.asarray(train_X, dtype=float)
    test_arr = np.asarray(test_X, dtype=float)
    if train_arr.ndim != 2 or test_arr.ndim != 2:
        raise ValueError("both splits must be 2-D")
    if train_arr.shape[1] != test_arr.shape[1]:
        raise ValueError("splits have different feature counts")
    train_view = {tuple(row) for row in train_arr}
    overlap = sum(1 for row in test_arr if tuple(row) in train_view)
    return {
        "overlapping_rows": int(overlap),
        "overlap_fraction": float(overlap / test_arr.shape[0]) if test_arr.shape[0] else 0.0,
        "leakage_detected": overlap > 0,
    }
