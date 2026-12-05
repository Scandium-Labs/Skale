"""Module base class, parameter discovery and architecture summaries."""

from __future__ import annotations

from typing import Any

from .tensor import Parameter, Tensor

__all__ = ["Module"]


class Module:
    """Base class for differentiable components.

    Subclasses implement ``forward(Tensor) -> Tensor``.  Parameters are
    discovered recursively from instance attributes that are :class:`Parameter`
    or :class:`Module` instances; there is no global registry.
    """

    def __call__(self, *inputs, **kwargs) -> Tensor:
        return self.forward(*inputs, **kwargs)

    def forward(self, *inputs, **kwargs) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__}.forward is not implemented")

    # --------------------------------------------------------- parameters
    def named_parameters(self, prefix: str = "") -> list[tuple[str, Parameter]]:
        found: list[tuple[str, Parameter]] = []
        seen: set[int] = set()

        def visit(module: Module, scope: str) -> None:
            for name, value in vars(module).items():
                if isinstance(value, Parameter):
                    if id(value) not in seen:
                        seen.add(id(value))
                        found.append((f"{scope}{name}", value))
                elif isinstance(value, Module):
                    visit(value, f"{scope}{name}.")
                elif isinstance(value, list | tuple):
                    for index, item in enumerate(value):
                        if isinstance(item, Parameter) and id(item) not in seen:
                            seen.add(id(item))
                            found.append((f"{scope}{name}[{index}]", item))
                        elif isinstance(item, Module):
                            visit(item, f"{scope}{name}[{index}].")

        visit(self, prefix)
        return found

    def parameters(self) -> list[Parameter]:
        return [parameter for _, parameter in self.named_parameters()]

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.grad = None

    @property
    def n_parameters(self) -> int:
        return sum(parameter.data.size for parameter in self.parameters())

    # -------------------------------------------------------------- mode
    def train(self) -> Module:
        self.training = True
        for module in self._child_modules():
            module.train()
        return self

    def eval(self) -> Module:
        self.training = False
        for module in self._child_modules():
            module.eval()
        return self

    def _child_modules(self) -> list[Module]:
        children: list[Module] = []
        for value in vars(self).values():
            if isinstance(value, Module):
                children.append(value)
            elif isinstance(value, list | tuple):
                children.extend(item for item in value if isinstance(item, Module))
        return children

    @property
    def training(self) -> bool:
        return getattr(self, "_training", True)

    @training.setter
    def training(self, value: bool) -> None:
        self._training = bool(value)

    # -------------------------------------------------------- inspection
    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Infer output shape without running data through the module."""

        return input_shape

    def summary(self, input_shape: tuple[int, ...] | None = None) -> str:
        """Human-readable architecture table.

        If ``input_shape`` is omitted, the shape recorded by the most recent
        forward pass is used when available.
        """

        shapes = getattr(self, "_recorded_shapes", None)
        if input_shape is None and shapes:
            input_shape = shapes[0]
        lines = [
            f"Model: {type(self).__name__}",
            "",
            f"{'Layer':<22}{'Output Shape':<22}{'Parameters':>12}",
        ]
        lines.append("-" * 56)
        total = 0
        if shapes and input_shape is not None:
            for (name, shape), parameter_count in zip(
                shapes, _shape_parameter_counts(self), strict=False
            ):
                lines.append(f"{name:<22}{str(shape):<22}{parameter_count:>12}")
                total += parameter_count
        else:
            current = input_shape
            for module in self._child_modules():
                name = type(module).__name__
                if current is not None:
                    current = module.output_shape(current)
                    shape_text = str((None, *current[1:])) if current else "-"
                else:
                    shape_text = "unknown"
                count = module.n_parameters
                lines.append(f"{name:<22}{shape_text:<22}{count:>12}")
                total += count
        lines.append("-" * 56)
        lines.append(f"Total parameters: {total}")
        return "\n".join(lines)

    def describe(self) -> dict[str, Any]:
        """Structured layer metadata for the assistant and report writer."""

        return {
            "type": type(self).__name__,
            "n_parameters": self.n_parameters,
            "layers": [
                {
                    "type": type(module).__name__,
                    "n_parameters": module.n_parameters,
                    "config": module.get_config() if hasattr(module, "get_config") else {},
                }
                for module in self._child_modules()
            ],
        }

    def get_config(self) -> dict[str, Any]:
        return {}


def _shape_parameter_counts(module: Module) -> list[int]:
    return [child.n_parameters for child in module._child_modules()]
