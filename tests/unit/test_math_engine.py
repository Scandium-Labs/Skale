"""Unit tests for the mathematical foundations engine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from research_workbench.math_engine import (
    Calculus,
    bayes_theorem,
    bisection,
    central_difference,
    confidence_interval,
    correlation,
    describe,
    eigendecomposition,
    expectation,
    float_info,
    gradient_descent,
    linear_regression_normal_equation,
    logsumexp,
    matmul,
    mle_bernoulli,
    mle_gaussian,
    newton_root,
    normal_cdf,
    normal_pdf,
    norms,
    projection,
    simpson,
    softmax,
    stable_sigmoid,
    svd,
    trapezoid,
    variance,
)
from research_workbench.math_engine.linear_algebra import (
    determinant,
    distance,
    gram_schmidt,
    inverse,
)
from research_workbench.math_engine.statistics import cohens_d, paired_t_test


def test_derivative_of_square():
    result = Calculus().derivative(lambda x: x**2, point=3)
    assert result.value == pytest.approx(6.0, rel=1e-6)
    assert result.point == 3


def test_second_derivative():
    result = Calculus().second_derivative(lambda x: x**2, point=2)
    assert result.value == pytest.approx(2.0, rel=1e-5)


def test_gradient_of_two_variable_function():
    result = Calculus().gradient(lambda p: p[0] ** 2 + p[1] ** 2, np.array([1.0, 2.0]))
    assert np.allclose(result.gradient, [2.0, 4.0], atol=1e-5)
    assert result.magnitude == pytest.approx(math.sqrt(20.0), rel=1e-5)


def test_jacobian():
    def function(p):
        return np.array([p[0] ** 2, p[0] * p[1]])

    jacobian = Calculus().jacobian(function, np.array([2.0, 3.0]))
    assert np.allclose(jacobian, [[4.0, 0.0], [3.0, 2.0]], atol=1e-5)


def test_hessian_classification():
    calculus = Calculus()
    minimum = calculus.hessian(lambda p: p[0] ** 2 + p[1] ** 2, np.zeros(2))
    assert minimum.classify() == "local minimum"
    saddle = calculus.hessian(lambda p: p[0] ** 2 - p[1] ** 2, np.zeros(2))
    assert saddle.classify() == "saddle point"


def test_finite_difference_methods_agree():
    value_central = central_difference(lambda x: x**3, 2.0)
    assert value_central == pytest.approx(12.0, rel=1e-5)


def test_stable_sigmoid_extremes():
    values = stable_sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert values[0] == 0.0
    assert values[1] == pytest.approx(0.5)
    assert values[2] == 1.0


def test_softmax_rows_sum_to_one():
    logits = np.array([[1000.0, 1001.0, 1002.0], [-1.0, 0.0, 1.0]])
    probabilities = softmax(logits)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(np.isfinite(probabilities))


def test_logsumexp_matches_naive_for_small_values():
    values = np.array([0.5, -1.0, 2.0])
    assert logsumexp(values) == pytest.approx(np.log(np.sum(np.exp(values))))


def test_roots():
    root = bisection(lambda x: x * x - 2, 0.0, 2.0)
    assert root.converged
    assert root.root == pytest.approx(math.sqrt(2), rel=1e-9)
    newton = newton_root(lambda x: math.cos(x) - x, lambda x: -math.sin(x) - 1, 0.5)
    assert newton.converged
    assert newton.root == pytest.approx(0.739085, rel=1e-5)


def test_integration():
    assert trapezoid(lambda x: x * x, 0.0, 1.0, 10_000) == pytest.approx(1 / 3, rel=1e-6)
    assert simpson(lambda x: x * x, 0.0, 1.0, 1000) == pytest.approx(1 / 3, rel=1e-8)


def test_float_info():
    info = float_info()
    assert info["eps"] > 0
    assert info["max"] > 1e300


def test_linear_algebra_basics():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[5.0], [6.0]])
    assert np.allclose(matmul(a, b), [[17.0], [39.0]])
    assert determinant(a) == pytest.approx(-2.0)
    assert np.allclose(inverse(a) @ a, np.eye(2))
    assert norms([3.0, 4.0])["l2"] == pytest.approx(5.0)


def test_svd_rank_and_eigenvalues():
    matrix = np.array([[1.0, 2.0], [2.0, 4.0]])
    decomposition = svd(matrix)
    assert decomposition.rank == 1
    eigenvalues = eigendecomposition(np.array([[2.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(np.sort(eigenvalues.values), [1.0, 2.0])


def test_projection_and_gram_schmidt():
    basis = projection(np.array([1.0, 1.0]), np.array([1.0, 0.0]))
    assert np.allclose(basis, [1.0, 0.0])
    q = gram_schmidt(np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-8)


def test_normal_equation_recovers_linear_parameters():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    weights = np.array([1.5, -2.0, 0.25])
    y = X @ weights + 0.75
    recovered, bias = linear_regression_normal_equation(X, y)
    assert np.allclose(recovered, weights, atol=1e-10)
    assert bias == pytest.approx(0.75)


def test_distance_metrics():
    a, b = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    assert distance(a, b) == pytest.approx(5.0)
    assert distance(a, b, "manhattan") == pytest.approx(7.0)
    assert distance(a, b, "chebyshev") == pytest.approx(4.0)


def test_probability_helpers():
    xs = np.linspace(-10, 10, 20_001)
    density = normal_pdf(xs)
    assert np.all(density >= 0)
    assert trapezoid(lambda x: float(normal_pdf(x)), -10, 10, 20_000) == pytest.approx(
        1.0, rel=1e-6
    )
    assert normal_cdf(0.0) == pytest.approx(0.5)
    assert normal_pdf(0.0) == pytest.approx(1 / math.sqrt(2 * math.pi))
    assert expectation([1, 2, 3], [0.2, 0.3, 0.5]) == pytest.approx(2.3)
    assert variance([1, 2, 3], [0.2, 0.3, 0.5]) == pytest.approx(0.61)
    assert bayes_theorem(0.1, 0.9, 0.2) == pytest.approx(0.45)
    assert mle_bernoulli([1, 0, 1, 1]) == pytest.approx(0.75)
    gaussian = mle_gaussian([1.0, 2.0, 3.0])
    assert gaussian["mean"] == pytest.approx(2.0)
    assert gaussian["variance"] == pytest.approx(2 / 3)


def test_statistics_helpers():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert correlation(x, y) == pytest.approx(1.0)
    assert correlation(x, y, "spearman") == pytest.approx(1.0)
    summary = describe(x)
    assert summary["mean"] == pytest.approx(3.0)
    interval = confidence_interval(x)
    assert interval["lower"] < interval["mean"] < interval["upper"]
    test = paired_t_test([1, 2, 3, 4, 5], [1.1, 2.1, 3.1, 4.1, 5.1])
    assert 0.0 <= test.p_value <= 1.0
    assert cohens_d([1, 2, 3], [4, 5, 6]) < 0


@pytest.mark.parametrize(
    "method", ["gd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"]
)
def test_optimisers_reduce_quadratic_loss(method):
    result = gradient_descent(
        "quadratic",
        initial_point=np.array([3.0, -4.0]),
        learning_rate=0.1,
        iterations=400,
        method=method,
    )
    assert result.losses[-1] < result.losses[0]
    assert np.all(np.isfinite(result.path))


def test_rosenbrock_descent_reduces_loss():
    result = gradient_descent(
        "rosenbrock",
        initial_point=np.array([-1.5, 1.5]),
        learning_rate=0.01,
        iterations=2000,
        method="adam",
    )
    assert result.losses[-1] < 1.0
