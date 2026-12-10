"""Inspectable adapters for SKALE ``Sequential`` models."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np

from ..exceptions import AdapterError
from ..neural_networks import Sequential, Tensor, no_grad
from .base import BaseAdapter, Capability, jsonable

__all__ = ["SequentialInspectionAdapter"]


def _modules(model: Sequential):
    yield model
    for layer in model.layers:
        if isinstance(layer, Sequential):
            yield from _modules(layer)
        else:
            yield layer


@contextmanager
def _preserved_state(model: Sequential, preserve_grads: bool = False):
    modes = {module: module.training for module in _modules(model)}
    input_shape = model.input_shape_
    output_shapes = list(model._output_shapes)
    grads = (
        {
            id(parameter): (None if parameter.grad is None else parameter.grad.copy())
            for parameter in model.parameters()
        }
        if preserve_grads
        else None
    )
    try:
        yield
    finally:
        for module, was_training in modes.items():
            module.training = was_training
        model.input_shape_ = input_shape
        model._output_shapes = output_shapes
        if grads is not None:
            for parameter in model.parameters():
                parameter.grad = grads[id(parameter)]


class SequentialInspectionAdapter(BaseAdapter):
    """Expose prediction, activations, gradients and layer metadata.

    Only ``Sequential`` models are accepted. Training mode, recorded shapes and
    parameter gradients are restored after inspection, so the adapter does not
    silently change model state.
    """

    name = "sequential_inspection"

    def capabilities_for(self, model: Any) -> frozenset[str]:
        if not isinstance(model, Sequential):
            return frozenset()
        return frozenset(
            capability.value
            for capability in (
                Capability.PREDICT,
                Capability.ACTIVATIONS,
                Capability.GRADIENTS,
                Capability.LAYERS,
            )
        )

    @staticmethod
    def _require(model: Any) -> Sequential:
        if not isinstance(model, Sequential):
            raise AdapterError("SequentialInspectionAdapter requires a Sequential model")
        return model

    def run_case(self, model: Any, case: Any, repetition: int, seed: int) -> Any:
        sequential = self._require(model)
        with _preserved_state(sequential):
            return sequential.predict(case.inputs)

    def layer_metadata(self, model: Any) -> list[dict[str, Any]]:
        sequential = self._require(model)
        metadata = []
        for index, layer in enumerate(sequential.layers):
            metadata.append(
                {
                    "index": index,
                    "type": type(layer).__name__,
                    "config": jsonable(layer.get_config()) if hasattr(layer, "get_config") else {},
                    "n_parameters": int(layer.n_parameters),
                }
            )
        return metadata

    def activations(self, model: Any, inputs: Any) -> dict[str, np.ndarray]:
        sequential = self._require(model)
        captured: dict[str, np.ndarray] = {}
        with _preserved_state(sequential):
            sequential.eval()
            with no_grad():
                current = Tensor(np.asarray(inputs, dtype=float))
                if current.data.ndim == 1:
                    current = Tensor(current.data.reshape(1, -1))
                for index, layer in enumerate(sequential.layers):
                    current = layer(current)
                    captured[f"{index}:{type(layer).__name__}"] = current.data.copy()
        return captured

    def input_gradients(
        self,
        model: Any,
        inputs: Any,
        target: Any = None,
    ) -> np.ndarray:
        """Return ``d objective / d inputs``.

        With no target, the objective is the sum of outputs. A target array of
        the same shape as the output weights the objective elementwise.
        """

        sequential = self._require(model)
        with _preserved_state(sequential, preserve_grads=True):
            sequential.eval()
            array = np.asarray(inputs, dtype=float)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            x = Tensor(array, requires_grad=True)
            output = sequential(x)
            if target is None:
                objective = output.sum()
            else:
                weights = np.asarray(target, dtype=float)
                if weights.shape != output.data.shape:
                    raise AdapterError(
                        f"target shape {weights.shape} does not match output {output.data.shape}"
                    )
                objective = (output * Tensor(weights)).sum()
            objective.backward()
            if x.grad is None:  # pragma: no cover - defensive
                raise AdapterError("input gradient was not produced")
            return x.grad.copy()
