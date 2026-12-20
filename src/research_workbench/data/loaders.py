"""CSV loading without hidden preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..exceptions import DataError
from .dataset import Dataset

__all__ = ["load_csv", "from_arrays"]


def load_csv(
    path: str | Path,
    target: str | int | None = None,
    drop: list[str] | None = None,
    name: str | None = None,
) -> Dataset:
    """Load a CSV file into a :class:`Dataset`.

    ``target`` selects the target column (by name or index).  No imputation or
    encoding is performed silently: non-numeric columns raise a clear error.
    """

    path = Path(path)
    if not path.exists():
        raise DataError(f"file not found: {path}")
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise DataError("pandas is required to load CSV files") from exc

    frame = pd.read_csv(path)
    if drop:
        missing = [column for column in drop if column not in frame.columns]
        if missing:
            raise DataError(f"columns to drop not found: {missing}")
        frame = frame.drop(columns=drop)

    y = None
    if target is not None:
        if isinstance(target, int):
            target_name = frame.columns[target]
        else:
            if target not in frame.columns:
                raise DataError(f"target column not found: {target}")
            target_name = target
        y = frame[target_name].to_numpy()
        frame = frame.drop(columns=[target_name])
    else:
        target_name = "target"

    non_numeric = [
        column for column in frame.columns if not np.issubdtype(frame[column].dtype, np.number)
    ]
    if non_numeric:
        raise DataError(
            "non-numeric feature columns require explicit encoding: " + ", ".join(non_numeric)
        )
    X = frame.to_numpy(dtype=float)
    if np.isnan(X).any() or np.isinf(X).any():
        raise DataError("dataset contains non-finite values (NaN or Inf)")
    if y is not None and (np.isnan(y).any() or np.isinf(y).any()):
        raise DataError("target array contains non-finite values (NaN or Inf)")
    feature_names = list(frame.columns)
    return Dataset(
        X,
        y,
        feature_names=feature_names,
        target_name=target_name,
        name=name or path.stem,
    )


def from_arrays(
    X,
    y=None,
    feature_names: list[str] | None = None,
    target_name: str = "target",
    name: str = "array-dataset",
) -> Dataset:
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise DataError(f"X must be 2-dimensional array, got shape {X_arr.shape}")
    y_arr = None if y is None else np.asarray(y)
    if y_arr is not None and len(y_arr) != len(X_arr):
        raise DataError(f"length of y ({len(y_arr)}) does not match length of X ({len(X_arr)})")
    return Dataset(
        X_arr,
        y_arr,
        feature_names=feature_names or [],
        target_name=target_name,
        name=name,
    )

