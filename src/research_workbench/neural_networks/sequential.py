"""Sequential model: a linear stack of layers with inspection helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from .module import Module
from .tensor import Tensor, no_grad

__all__ = ["Sequential"]


class Sequential(Module):
    """Run layers in order and record shapes for architecture diagrams."""

    def __init__(self, layers: Iterable[Module] | None = None) -> None:
        self.training = True
        self.layers: list[Module] = list(layers or [])
        self.input_shape_: tuple[int, ...] | None = None
        self._output_shapes: list[tuple[int, ...]] = []
        self.archive_manifest: dict[str, Any] = {}
        self.archive_metadata: dict[str, Any] = {}
        self.archive_preprocessing: dict[str, Any] = {}
        self.archive_class_labels: list[Any] | None = None

    def add(self, layer: Module) -> Sequential:
        self.layers.append(layer)
        return self

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if not self.input_shape_:
            self.input_shape_ = x.data.shape
        outputs: list[tuple[int, ...]] = []
        current = x
        for layer in self.layers:
            current = layer(current)
            outputs.append(current.data.shape)
        self._output_shapes = outputs
        return current

    def predict(self, X: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """Evaluate in inference mode and return a NumPy array."""

        was_training = self.training
        self.eval()
        try:
            X_arr = np.asarray(X, dtype=float)
            with no_grad():
                if batch_size is None or batch_size >= X_arr.shape[0]:
                    return self(Tensor(X_arr)).data
                predictions = []
                for start in range(0, X_arr.shape[0], batch_size):
                    predictions.append(self(Tensor(X_arr[start : start + batch_size])).data)
                return np.vstack(predictions)
        finally:
            if was_training:
                self.train()

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        current = input_shape
        for layer in self.layers:
            current = layer.output_shape(current)
        return current

    def summary(self, input_shape: tuple[int | None, ...] | None = None) -> str:
        shape = input_shape or self.input_shape_
        lines = ["Model: Sequential", ""]
        lines.append(f"{'Layer':<24}{'Output Shape':<24}{'Parameters':>12}")
        lines.append("-" * 60)
        total = 0
        if shape is not None:
            lines.append(f"{'Input':<24}{str((None, *shape[1:])):<24}{0:>12}")
        current = (
            tuple(1 if dimension is None else dimension for dimension in shape)
            if shape is not None
            else None
        )
        for index, layer in enumerate(self.layers):
            name = type(layer).__name__
            config = layer.get_config() if hasattr(layer, "get_config") else {}
            if config:
                name = f"{name}({', '.join(f'{k}={v}' for k, v in config.items())})"
            if current is not None:
                current = layer.output_shape(current)
                shape_text = str((None, *current[1:]))
            elif index < len(self._output_shapes):
                shape_text = str((None, *self._output_shapes[index][1:]))
            else:
                shape_text = "unknown"
            count = layer.n_parameters
            lines.append(f"{name:<24}{shape_text:<24}{count:>12}")
            total += count
        lines.append("-" * 60)
        lines.append(f"Total parameters: {total}")
        return "\n".join(lines)

    # -------------------------------------------------------- persistence
    def state_dict(self) -> dict[str, np.ndarray]:
        return {name: parameter.data.copy() for name, parameter in self.named_parameters()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        parameters = self.named_parameters()
        missing = [name for name, _ in parameters if name not in state]
        if missing:
            raise KeyError(f"missing parameters in state: {missing}")
        for name, parameter in parameters:
            array = np.asarray(state[name], dtype=float)
            if array.shape != parameter.data.shape:
                raise ValueError(
                    f"shape mismatch for {name}: expected {parameter.data.shape}, got {array.shape}"
                )
            parameter.data = array.copy()

    def __len__(self) -> int:
        return len(self.layers)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Sequential({', '.join(type(layer).__name__ for layer in self.layers)})"
