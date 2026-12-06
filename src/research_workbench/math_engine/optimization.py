"""Compatibility alias for the US spelling ``optimization``.

``research_workbench.math_engine.optimisation`` is the canonical module.  This
alias exists so downstream code using the US spelling keeps working.
"""

from .optimisation import (
    OBJECTIVES,
    GradientDescent,
    Objective,
    OptimisationResult,
    Optimiser,
    get_objective,
    gradient_descent,
)

__all__ = [
    "OBJECTIVES",
    "GradientDescent",
    "Objective",
    "OptimisationResult",
    "Optimiser",
    "get_objective",
    "gradient_descent",
]
