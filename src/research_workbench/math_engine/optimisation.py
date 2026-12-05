"""Optimisation algorithms on mathematical test functions.

This module is deliberately independent of the neural network engine: it exists
so that optimiser behaviour can be studied on a *known* surface before it is
applied to a model.  Neural network optimisers live in
``research_workbench.neural_networks.optimizers`` and share the same update
equations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Objective",
    "OBJECTIVES",
    "get_objective",
    "OptimisationResult",
    "gradient_descent",
    "Optimiser",
    "GradientDescent",
]


@dataclass(frozen=True, slots=True)
class Objective:
    """A test function with an analytic gradient."""

    name: str
    function: Callable[[np.ndarray], float]
    gradient: Callable[[np.ndarray], np.ndarray]
    minimum: np.ndarray
    domain: tuple[float, float]
    description: str = ""

    def value(self, point: np.ndarray) -> float:
        return float(self.function(np.asarray(point, dtype=float)))

    def grad(self, point: np.ndarray) -> np.ndarray:
        return np.asarray(self.gradient(np.asarray(point, dtype=float)), dtype=float)


def _quadratic(x: np.ndarray) -> float:
    return float(0.5 * np.dot(x, x))


def _quadratic_grad(x: np.ndarray) -> np.ndarray:
    return x


def _rosenbrock(x: np.ndarray) -> float:
    return float((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)


def _rosenbrock_grad(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2),
            200 * (x[1] - x[0] ** 2),
        ]
    )


def _saddle(x: np.ndarray) -> float:
    return float(x[0] ** 2 - x[1] ** 2)


def _saddle_grad(x: np.ndarray) -> np.ndarray:
    return np.array([2 * x[0], -2 * x[1]])


def _beale(x: np.ndarray) -> float:
    return float(
        (1.5 - x[0] + x[0] * x[1]) ** 2
        + (2.25 - x[0] + x[0] * x[1] ** 2) ** 2
        + (2.625 - x[0] + x[0] * x[1] ** 3) ** 2
    )


def _beale_grad(x: np.ndarray) -> np.ndarray:
    a = 1.5 - x[0] + x[0] * x[1]
    b = 2.25 - x[0] + x[0] * x[1] ** 2
    c = 2.625 - x[0] + x[0] * x[1] ** 3
    da = -1 + x[1]
    db = -1 + x[1] ** 2
    dc = -1 + x[1] ** 3
    return np.array(
        [
            2 * a * da + 2 * b * db + 2 * c * dc,
            2 * a * (x[0]) + 2 * b * (2 * x[0] * x[1]) + 2 * c * (3 * x[0] * x[1] ** 2),
        ]
    )


def _rastrigin(x: np.ndarray) -> float:
    return float(20 + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def _rastrigin_grad(x: np.ndarray) -> np.ndarray:
    return 2 * x + 20 * np.pi * np.sin(2 * np.pi * x)


OBJECTIVES: dict[str, Objective] = {
    "quadratic": Objective(
        "quadratic",
        _quadratic,
        _quadratic_grad,
        np.zeros(2),
        (-5.0, 5.0),
        "Convex bowl; the easiest sanity check.",
    ),
    "rosenbrock": Objective(
        "rosenbrock",
        _rosenbrock,
        _rosenbrock_grad,
        np.ones(2),
        (-2.5, 2.5),
        "Narrow curved valley; sensitive to step size.",
    ),
    "saddle": Objective(
        "saddle",
        _saddle,
        _saddle_grad,
        np.zeros(2),
        (-3.0, 3.0),
        "Saddle point; momentum can escape faster than vanilla descent.",
    ),
    "beale": Objective(
        "beale",
        _beale,
        _beale_grad,
        np.array([3.0, 0.5]),
        (-4.5, 4.5),
        "Flat regions and a sharp minimum.",
    ),
    "rastrigin": Objective(
        "rastrigin",
        _rastrigin,
        _rastrigin_grad,
        np.zeros(2),
        (-4.0, 4.0),
        "Many local minima; illustrates non-convexity.",
    ),
}


def get_objective(name: str | Objective) -> Objective:
    if isinstance(name, Objective):
        return name
    try:
        return OBJECTIVES[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown objective {name!r}; choose from {sorted(OBJECTIVES)}") from exc


@dataclass(slots=True)
class OptimisationResult:
    path: np.ndarray
    losses: list[float]
    objective: str
    optimizer: str
    converged: bool = False
    iterations: int = 0
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def final_point(self) -> np.ndarray:
        return self.path[-1]

    @property
    def final_loss(self) -> float:
        return self.losses[-1]


def gradient_descent(
    objective: str | Objective,
    initial_point: np.ndarray | None = None,
    learning_rate: float = 0.01,
    iterations: int = 200,
    method: str = "adam",
    tolerance: float = 1e-9,
    seed: int | None = None,
) -> OptimisationResult:
    """Run an optimiser on a mathematical objective.

    Supported methods: ``gd``, ``momentum``, ``nesterov``, ``adagrad``,
    ``rmsprop``, ``adam``, ``adamw``.  All updates are implemented here so that
    the trajectory can be visualised without a training framework in between.
    """

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    obj = get_objective(objective)
    rng = np.random.default_rng(seed)
    point = (
        obj.minimum + rng.normal(scale=0.5, size=obj.minimum.size)
        if initial_point is None
        else np.array(initial_point, dtype=float)
    )
    if point.shape != obj.minimum.shape:
        raise ValueError(f"initial point must have shape {obj.minimum.shape}")

    method = method.lower()
    velocity = np.zeros_like(point)
    squared = np.zeros_like(point)
    first = np.zeros_like(point)
    second = np.zeros_like(point)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    path = [point.copy()]
    losses = [obj.value(point)]

    for step in range(1, iterations + 1):
        grad = obj.grad(point)
        if method == "gd":
            point = point - learning_rate * grad
        elif method == "momentum":
            velocity = 0.9 * velocity - learning_rate * grad
            point = point + velocity
        elif method == "nesterov":
            lookahead = point - 0.9 * velocity
            grad = obj.grad(lookahead)
            velocity = 0.9 * velocity - learning_rate * grad
            point = point + velocity
        elif method == "adagrad":
            squared += grad * grad
            point = point - learning_rate * grad / (np.sqrt(squared) + eps)
        elif method == "rmsprop":
            squared = 0.9 * squared + 0.1 * grad * grad
            point = point - learning_rate * grad / (np.sqrt(squared) + eps)
        elif method == "adam":
            first = beta1 * first + (1 - beta1) * grad
            second = beta2 * second + (1 - beta2) * grad * grad
            m_hat = first / (1 - beta1**step)
            v_hat = second / (1 - beta2**step)
            point = point - learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        elif method == "adamw":
            first = beta1 * first + (1 - beta1) * grad
            second = beta2 * second + (1 - beta2) * grad * grad
            m_hat = first / (1 - beta1**step)
            v_hat = second / (1 - beta2**step)
            point = point - learning_rate * (m_hat / (np.sqrt(v_hat) + eps) + 0.01 * point)
        else:
            raise ValueError(f"unknown method {method!r}")

        path.append(point.copy())
        losses.append(obj.value(point))
        if not np.all(np.isfinite(point)):
            return OptimisationResult(
                np.array(path), losses, obj.name, method, False, step, {"diverged": True}
            )
        if np.linalg.norm(grad) < tolerance:
            return OptimisationResult(
                np.array(path),
                losses,
                obj.name,
                method,
                True,
                step,
                {"stopped": "gradient tolerance"},
            )

    return OptimisationResult(
        np.array(path), losses, obj.name, method, False, iterations, {"stopped": "iteration limit"}
    )


class Optimiser:
    """Minimal descriptor retained for API symmetry with the guide."""

    def __init__(self, learning_rate: float = 0.01, iterations: int = 100) -> None:
        self.learning_rate = learning_rate
        self.iterations = iterations

    def optimize(
        self, function: str | Objective, initial_point=None, **kwargs
    ) -> OptimisationResult:
        return gradient_descent(
            function,
            initial_point,
            learning_rate=self.learning_rate,
            iterations=self.iterations,
            **kwargs,
        )


class GradientDescent(Optimiser):
    """``θ_{t+1} = θ_t − η ∇L(θ_t)``."""
