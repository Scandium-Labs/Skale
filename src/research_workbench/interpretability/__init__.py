"""Model-agnostic interpretability."""

from .importance import (
    PartialDependence,
    PermutationImportance,
    partial_dependence,
    permutation_importance,
)

__all__ = [
    "PartialDependence",
    "PermutationImportance",
    "partial_dependence",
    "permutation_importance",
]
