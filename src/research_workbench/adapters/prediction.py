"""Prediction adapters for estimator-style models."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..exceptions import AdapterError
from .base import BaseAdapter, Capability

__all__ = ["PredictionAdapter", "SklearnPredictionAdapter", "NativePredictionAdapter"]

_OUTPUT_MODES = {"auto", "label", "probability", "decision"}


class PredictionAdapter(BaseAdapter):
    """Invoke ``predict``, ``predict_proba`` or ``decision_function``.

    ``output`` selects the method:

    * ``label`` — ``predict``;
    * ``probability`` — ``predict_proba`` or, if absent, ``decision_function``;
    * ``decision`` — ``decision_function``;
    * ``auto`` — ``predict`` (the default).

    The adapter never fits or mutates the model.
    """

    name = "prediction"

    def __init__(self, output: str = "auto") -> None:
        if output not in _OUTPUT_MODES:
            raise ValueError(f"output must be one of {sorted(_OUTPUT_MODES)}")
        self.output = output

    def capabilities_for(self, model: Any) -> frozenset[str]:
        capabilities: set[Capability] = set()
        if hasattr(model, "predict"):
            capabilities.add(Capability.PREDICT)
        if hasattr(model, "predict_proba"):
            capabilities.add(Capability.PREDICT_PROBA)
        if hasattr(model, "decision_function"):
            capabilities.add(Capability.DECISION_FUNCTION)
        return frozenset(capability.value for capability in capabilities)

    def _method(self, model: Any):
        if self.output == "auto":
            if not hasattr(model, "predict"):
                raise AdapterError("model does not implement predict()")
            return model.predict
        if self.output == "label":
            if not hasattr(model, "predict"):
                raise AdapterError("model does not implement predict()")
            return model.predict
        if self.output == "probability":
            if hasattr(model, "predict_proba"):
                return model.predict_proba
            if hasattr(model, "decision_function"):
                return model.decision_function
            raise AdapterError("model does not implement predict_proba() or decision_function()")
        if not hasattr(model, "decision_function"):
            raise AdapterError("model does not implement decision_function()")
        return model.decision_function

    def run_case(self, model: Any, case: Any, repetition: int, seed: int) -> Any:
        method = self._method(model)
        try:
            output = method(case.inputs)
        except Exception as exc:  # normalise model-specific failures
            raise AdapterError(f"{type(exc).__name__}: {exc}") from exc
        array = np.asarray(output)
        if array.size == 0:
            raise AdapterError("model returned an empty prediction")
        if not np.all(np.isfinite(array)):
            raise AdapterError("model returned non-finite predictions")
        return array

    def identity(self) -> dict[str, Any]:
        info = super().identity()
        info["output"] = self.output
        return info


class NativePredictionAdapter(PredictionAdapter):
    """Prediction adapter for SKALE's native estimators."""

    name = "native_prediction"


class SklearnPredictionAdapter(PredictionAdapter):
    """Prediction adapter for scikit-learn compatible estimators.

    This adapter requires no scikit-learn import; it relies on the estimator's
    ``predict``/``predict_proba`` contract and therefore works for any compatible
    object.
    """

    name = "sklearn_prediction"
