"""Integrated Gradients for models built on the workbench Tensor engine.

Attribution is relative to a chosen baseline and target output. It is not a
causal explanation.

Reference: Sundararajan, Taly & Yan (2017), *Axiomatic Attribution for Deep
Networks*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..neural_networks import Tensor, no_grad

__all__ = ["IntegratedGradientsResult", "integrated_gradients"]


@dataclass(slots=True)
class IntegratedGradientsResult:
    attributions: np.ndarray
    baseline: np.ndarray
    inputs: np.ndarray
    target: int
    steps: int
    completeness_error: float
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    @property
    def absolute_completeness_error(self) -> float:
        return abs(self.completeness_error)

    def completeness_summary(self) -> str:
        return (
            f"Integrated Gradients: steps={self.steps}, target={self.target}, "
            f"completeness error={self.completeness_error:+.6f} "
            f"(|error|={self.absolute_completeness_error:.6f})"
        )

    def summary(self) -> str:
        lines = [self.completeness_summary()]
        if self.attributions.ndim == 2:
            lines.append("mean absolute attribution per feature:")
            means = np.mean(np.abs(self.attributions), axis=0)
            for index, value in enumerate(means):
                lines.append(f"  feature {index}: {value:.6f}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target": self.target,
            "steps": self.steps,
            "completeness_error": self.completeness_error,
            "absolute_completeness_error": self.absolute_completeness_error,
            "baseline": self.baseline.tolist(),
            "inputs": self.inputs.tolist(),
            "attributions": self.attributions.tolist(),
            "metadata": dict(self.metadata),
        }


def _scalar_output(model, sample: np.ndarray, target: int) -> Tensor:
    output = model(Tensor(sample))
    if not isinstance(output, Tensor):
        raise TypeError("integrated_gradients requires a model returning a Tensor")
    flattened = output.reshape(-1)
    if not 0 <= target < flattened.data.size:
        raise ValueError(
            f"target index {target} is out of range for output size {flattened.data.size}"
        )
    return flattened[target]


def _input_gradient(model, sample: np.ndarray, target: int) -> np.ndarray:
    tensor = Tensor(sample, requires_grad=True)
    output = model(tensor)
    if not isinstance(output, Tensor):
        raise TypeError("integrated_gradients requires a model returning a Tensor")
    flattened = output.reshape(-1)
    if not 0 <= target < flattened.data.size:
        raise ValueError(
            f"target index {target} is out of range for output size {flattened.data.size}"
        )
    flattened[target].backward()
    if tensor.grad is None:
        raise RuntimeError("backward pass did not produce an input gradient")
    return tensor.grad.reshape(-1).copy()


def integrated_gradients(
    model,
    inputs: np.ndarray,
    baseline: np.ndarray | float = 0.0,
    target: int = 0,
    steps: int = 64,
    metadata: dict[str, Any] | None = None,
) -> IntegratedGradientsResult:
    """Approximate ``(x−x')∫ ∂F/∂x`` along the straight-line path.

    Parameters
    ----------
    model:
        Callable mapping a ``(1, n_features)`` Tensor to a Tensor.  The selected
        output element is differentiated with respect to the input.
    inputs:
        ``(n_samples, n_features)`` array.  A single 1-D sample is promoted.
    baseline:
        Scalar or array broadcastable to ``(n_samples, n_features)``.  Defaults to
        zeros.
    target:
        Flattened output index to explain (e.g. a class probability/logit).
    steps:
        Number of midpoint samples along the path.
    """

    X = np.asarray(inputs, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2:
        raise ValueError("inputs must be 1-D or 2-D")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    baseline_array = np.asarray(baseline, dtype=float)
    try:
        baseline_array = np.broadcast_to(baseline_array, X.shape).copy()
    except ValueError as exc:
        raise ValueError("baseline must be broadcastable to the inputs shape") from exc

    parameters = list(getattr(model, "parameters", lambda: [])())
    saved_gradients = [
        (parameter, None if parameter.grad is None else parameter.grad.copy())
        for parameter in parameters
    ]
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    for parameter in parameters:
        parameter.grad = None

    alphas = (np.arange(steps, dtype=float) + 0.5) / steps
    attributions = np.zeros_like(X)
    completeness_errors = []
    try:
        for sample_index in range(X.shape[0]):
            sample = X[sample_index : sample_index + 1]
            base = baseline_array[sample_index : sample_index + 1]
            average_gradient = np.zeros_like(sample)
            for alpha in alphas:
                interpolated = base + alpha * (sample - base)
                average_gradient += _input_gradient(model, interpolated, target)
            average_gradient /= steps
            attributions[sample_index] = (sample - base).reshape(-1) * average_gradient
            with no_grad():
                start = float(_scalar_output(model, base, target).data)
                end = float(_scalar_output(model, sample, target).data)
            completeness_errors.append(float(np.sum(attributions[sample_index]) - (end - start)))
    finally:
        for parameter, previous in saved_gradients:
            parameter.grad = previous
        if was_training and hasattr(model, "train"):
            model.train()

    return IntegratedGradientsResult(
        attributions=attributions,
        baseline=baseline_array,
        inputs=X,
        target=target,
        steps=steps,
        completeness_error=float(np.mean(completeness_errors)) if completeness_errors else 0.0,
        metadata=dict(metadata or {}),
    )
