"""Capability-aware model adapters.

Benchmarks should not assume every model is a NumPy estimator. An adapter
declares what a model can do and normalises invocation, so a suite can reject an
incompatible model *before* an expensive run instead of silently skipping an
essential evaluation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from ..exceptions import AdapterError, CapabilityError

__all__ = [
    "Capability",
    "ModelDescriptor",
    "BaseAdapter",
    "capability_names",
    "jsonable",
]


class Capability(StrEnum):
    PREDICT = "predict"
    PREDICT_PROBA = "predict_proba"
    DECISION_FUNCTION = "decision_function"
    GENERATE = "generate"
    ACTIVATIONS = "activations"
    GRADIENTS = "gradients"
    LAYERS = "layers"
    INTERVENE = "intervene"
    REMOTE = "remote"
    NETWORK = "network"


def capability_names(values: Iterable[Any]) -> set[str]:
    """Normalise capability enums and strings to plain names."""

    names: set[str] = set()
    for value in values:
        if isinstance(value, Capability):
            names.add(value.value)
        elif isinstance(value, str):
            names.add(value)
        else:
            raise TypeError(f"unsupported capability value: {value!r}")
    return names


def jsonable(value: Any) -> Any:
    """Convert values to JSON-compatible data without pickling."""

    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(jsonable(item) for item in value)
    if isinstance(value, list | tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, str | int | bool) or value is None:
        return value
    return {
        "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value)[:300],
    }


@dataclass(frozen=True, slots=True)
class ModelDescriptor:
    """A model's identity and access capabilities."""

    family: str
    name: str
    capabilities: tuple[str, ...]
    revision: str | None = None
    local: bool = True
    deterministic: bool | None = None
    network_required: bool = False
    data_retention: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.family or not self.name:
            raise ValueError("descriptor family and name must be non-empty")
        object.__setattr__(self, "capabilities", tuple(capability_names(self.capabilities)))

    @property
    def capability_set(self) -> set[str]:
        return set(self.capabilities)

    def supports(self, capability: str | Capability) -> bool:
        return (
            capability.value if isinstance(capability, Capability) else capability
        ) in self.capabilities

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "name": self.name,
            "revision": self.revision,
            "local": bool(self.local),
            "capabilities": list(self.capabilities),
            "deterministic": self.deterministic,
            "network_required": bool(self.network_required),
            "data_retention": self.data_retention,
            "metadata": jsonable(self.metadata),
        }


class BaseAdapter:
    """Base class for model adapters used by :func:`run_suite`."""

    name = "adapter"
    version = "1.0.0"

    @property
    def capabilities(self) -> frozenset[Capability]:
        """Static capabilities. Override :meth:`capabilities_for` when they depend on the model."""

        return frozenset()

    def capabilities_for(self, model: Any) -> frozenset[str]:
        values = capability_names(self.capabilities)
        detector = getattr(model, "capabilities", None)
        if detector is not None and not callable(detector):
            try:
                values |= capability_names(detector)
            except TypeError:
                pass
        return frozenset(values)

    def supports(self, capability: str | Capability, model: Any = None) -> bool:
        available = (
            self.capabilities_for(model)
            if model is not None
            else capability_names(self.capabilities)
        )
        return (capability.value if isinstance(capability, Capability) else capability) in available

    def require(self, required: Iterable[str | Capability], model: Any = None) -> None:
        available = (
            self.capabilities_for(model)
            if model is not None
            else capability_names(self.capabilities)
        )
        missing = capability_names(required) - available
        if missing:
            raise CapabilityError(
                f"adapter {self.name!r} lacks required capabilities: {sorted(missing)}"
            )

    def describe(self, model: Any) -> ModelDescriptor:
        return ModelDescriptor(
            family=type(model).__name__,
            name=getattr(model, "name", type(model).__name__),
            revision=getattr(model, "revision", None),
            local=True,
            capabilities=tuple(sorted(self.capabilities_for(model))),
        )

    def identity(self) -> dict[str, Any]:
        """Identity recorded in run provenance. Never include secrets."""

        return {
            "name": self.name,
            "version": self.version,
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "capabilities": sorted(capability_names(self.capabilities)),
        }

    def run_case(self, model: Any, case: Any, repetition: int, seed: int) -> Any:
        raise AdapterError(f"{type(self).__name__} does not implement run_case()")

    def redacted(self) -> dict[str, Any]:
        return jsonable(self.identity())
