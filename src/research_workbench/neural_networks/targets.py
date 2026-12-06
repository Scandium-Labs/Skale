"""Target/prediction shape policy.

The workbench allows exactly two equivalent conventions for single-output
models:

* predictions ``(n,)`` and targets ``(n,)``;
* predictions ``(n, 1)`` and targets ``(n,)`` (targets are promoted).

Anything else must match exactly.  In particular, a 1-D target must never
broadcast against ``(n, 1)`` predictions into an ``(n, n)`` matrix — a bug that
silently changes the loss for every sample.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ShapeError

__all__ = ["aligned_shape", "prepare_targets", "align_target"]


def aligned_shape(
    prediction_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
) -> tuple[int, ...]:
    """Return the target shape to use, or raise :class:`ShapeError`.

    Promotion rules:

    - ``(n, 1)`` predictions accept ``(n,)`` targets by promoting them to ``(n, 1)``;
    - ``(n,)`` predictions accept ``(n, 1)`` targets by flattening them to ``(n,)``;
    - every other case requires identical shapes.
    """

    prediction_shape = tuple(int(size) for size in prediction_shape)
    target_shape = tuple(int(size) for size in target_shape)

    if prediction_shape == target_shape:
        return target_shape

    if not prediction_shape or not target_shape:
        raise ShapeError(
            "prediction and target must have the same rank when one is scalar: "
            f"prediction shape {prediction_shape}, target shape {target_shape}"
        )

    if prediction_shape[0] != target_shape[0]:
        raise ShapeError(
            "batch size mismatch: prediction has "
            f"{prediction_shape[0]} rows, target has {target_shape[0]}"
        )

    if len(prediction_shape) == 2 and prediction_shape[1] == 1 and len(target_shape) == 1:
        return (target_shape[0], 1)

    if len(prediction_shape) == 1 and len(target_shape) == 2 and target_shape[1] == 1:
        return (target_shape[0],)

    raise ShapeError(
        f"incompatible prediction shape {prediction_shape} and target shape {target_shape}. "
        "Single-output models use (n,) or (n,1); multi-output models require identical shapes. "
        "Cross-entropy integer labels must be shape (n,)."
    )


def prepare_targets(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """NumPy version of the shape policy used by losses and evaluation."""

    prediction_arr = np.asarray(prediction)
    target_arr = np.asarray(target)
    shape = aligned_shape(prediction_arr.shape, target_arr.shape)
    return target_arr.reshape(shape)


def align_target(prediction, target):
    """Align a :class:`Tensor` target without breaking its graph.

    Returns the original tensor when no reshaping is needed, otherwise a reshaped
    view that still records gradients.
    """

    from .tensor import Tensor

    if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
        raise TypeError("align_target expects Tensor instances")
    shape = aligned_shape(prediction.data.shape, target.data.shape)
    if shape == target.data.shape:
        return target
    return target.reshape(shape)
