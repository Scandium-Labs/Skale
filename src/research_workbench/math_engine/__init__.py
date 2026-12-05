"""Mathematical foundations engine.

Public surface::

    from research_workbench.math_engine import Calculus, gradient_descent

    calculus = Calculus()
    calculus.derivative(lambda x: x**2, point=3).value   # ~6.0
"""

from .calculus import (
    Calculus,
    DerivativeResult,
    GradientResult,
    HessianResult,
    numerical_gradient_check,
    tangent_line,
)
from .linear_algebra import (
    distance,
    eigendecomposition,
    linear_regression_normal_equation,
    matmul,
    norms,
    projection,
    svd,
)
from .numerical import (
    bisection,
    central_difference,
    condition_number,
    finite_difference,
    float_info,
    hessian,
    jacobian,
    logsumexp,
    newton_root,
    simpson,
    softmax,
    stable_sigmoid,
    trapezoid,
)
from .optimisation import (
    OBJECTIVES,
    GradientDescent,
    Objective,
    OptimisationResult,
    get_objective,
    gradient_descent,
)
from .probability import (
    bayes_theorem,
    central_limit_demo,
    expectation,
    mle_bernoulli,
    mle_gaussian,
    normal_cdf,
    normal_pdf,
    sampling_distribution,
    variance,
)
from .statistics import (
    bootstrap_ci,
    cohens_d,
    confidence_interval,
    correlation,
    covariance,
    describe,
    paired_t_test,
    welch_t_test,
)

__all__ = [
    "Calculus",
    "DerivativeResult",
    "GradientResult",
    "HessianResult",
    "numerical_gradient_check",
    "tangent_line",
    "distance",
    "eigendecomposition",
    "linear_regression_normal_equation",
    "matmul",
    "norms",
    "projection",
    "svd",
    "bisection",
    "central_difference",
    "condition_number",
    "finite_difference",
    "float_info",
    "hessian",
    "jacobian",
    "logsumexp",
    "newton_root",
    "simpson",
    "softmax",
    "stable_sigmoid",
    "trapezoid",
    "OBJECTIVES",
    "GradientDescent",
    "Objective",
    "OptimisationResult",
    "get_objective",
    "gradient_descent",
    "bayes_theorem",
    "central_limit_demo",
    "expectation",
    "mle_bernoulli",
    "mle_gaussian",
    "normal_cdf",
    "normal_pdf",
    "sampling_distribution",
    "variance",
    "bootstrap_ci",
    "cohens_d",
    "confidence_interval",
    "correlation",
    "covariance",
    "describe",
    "paired_t_test",
    "welch_t_test",
]
