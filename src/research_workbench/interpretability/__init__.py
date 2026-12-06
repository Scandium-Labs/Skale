"""Model-agnostic interpretability."""

from .attribution import IntegratedGradientsResult, integrated_gradients
from .importance import (
    PartialDependence,
    PermutationImportance,
    partial_dependence,
    permutation_importance,
)

__all__ = [
    "IntegratedGradientsResult",
    "integrated_gradients",
    "PartialDependence",
    "PermutationImportance",
    "partial_dependence",
    "permutation_importance",
]
