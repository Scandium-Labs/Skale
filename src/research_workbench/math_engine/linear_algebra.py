"""Linear algebra helpers with explicit shapes and educational checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..exceptions import NumericalError, ShapeError

__all__ = [
    "as_matrix",
    "as_vector",
    "dot",
    "matmul",
    "transpose",
    "inverse",
    "determinant",
    "eigendecomposition",
    "svd",
    "norms",
    "distance",
    "is_orthogonal",
    "projection",
    "gram_schmidt",
    "solve",
    "linear_regression_normal_equation",
]


def as_matrix(x: np.ndarray, name: str = "X") -> np.ndarray:
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim != 2:
        raise ShapeError(f"{name} must be 2-D, got shape {matrix.shape}")
    return matrix


def as_vector(x: np.ndarray, name: str = "x") -> np.ndarray:
    vector = np.asarray(x, dtype=float)
    if vector.ndim != 1:
        raise ShapeError(f"{name} must be 1-D, got shape {vector.shape}")
    return vector


def dot(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product ``a · b = Σ a_i b_i``."""

    a_vec, b_vec = np.asarray(a, float), np.asarray(b, float)
    if a_vec.shape != b_vec.shape:
        raise ShapeError(f"shapes differ: {a_vec.shape} vs {b_vec.shape}")
    return float(np.dot(a_vec, b_vec))


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix product with a shape check that explains the failure."""

    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    if a_arr.ndim < 2 or b_arr.ndim < 2 or a_arr.shape[-1] != b_arr.shape[-2]:
        raise ShapeError(f"cannot multiply {a_arr.shape} by {b_arr.shape}")
    return a_arr @ b_arr


def transpose(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, float).T


def determinant(a: np.ndarray) -> float:
    matrix = as_matrix(a)
    if matrix.shape[0] != matrix.shape[1]:
        raise ShapeError("determinant requires a square matrix")
    return float(np.linalg.det(matrix))


def inverse(a: np.ndarray) -> np.ndarray:
    matrix = as_matrix(a)
    if matrix.shape[0] != matrix.shape[1]:
        raise ShapeError("inverse requires a square matrix")
    return np.linalg.inv(matrix)


def solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(as_matrix(a), np.asarray(b, float))


@dataclass(slots=True)
class EigenResult:
    values: np.ndarray
    vectors: np.ndarray
    real: bool


def eigendecomposition(a: np.ndarray) -> EigenResult:
    """Eigenvalues/vectors of a square matrix.

    Symmetric matrices are routed through ``eigh`` so eigenvalues are returned in
    ascending order with orthonormal vectors and real values.
    """

    matrix = as_matrix(a)
    if matrix.shape[0] != matrix.shape[1]:
        raise ShapeError("eigendecomposition requires a square matrix")
    if np.allclose(matrix, matrix.T):
        values, vectors = np.linalg.eigh(matrix)
        return EigenResult(values, vectors, True)
    values, vectors = np.linalg.eig(matrix)
    real = bool(np.allclose(values.imag, 0.0))
    return EigenResult(values, vectors, real)


@dataclass(slots=True)
class SVDResult:
    u: np.ndarray
    singular_values: np.ndarray
    vt: np.ndarray
    rank: int


def svd(a: np.ndarray, full_matrices: bool = False, tolerance: float = 1e-10) -> SVDResult:
    """Singular value decomposition with an explicit rank estimate."""

    u, s, vt = np.linalg.svd(as_matrix(a), full_matrices=full_matrices)
    rank = int(np.sum(s > tolerance * (s[0] if s.size else 0.0)))
    return SVDResult(u, s, vt, rank)


def norms(a: np.ndarray, ord: float | Literal["fro", "nuc"] | None = None) -> dict[str, float]:
    """Common vector/matrix norms, keyed by name."""

    array = np.asarray(a, float).ravel()
    result = {
        "l1": float(np.sum(np.abs(array))),
        "l2": float(np.sqrt(np.sum(array * array))),
        "linf": float(np.max(np.abs(array))) if array.size else 0.0,
    }
    if ord is not None:
        result[f"ord={ord}"] = float(np.linalg.norm(np.asarray(a, float), ord=ord))
    return result


def distance(a: np.ndarray, b: np.ndarray, metric: str = "euclidean", p: float = 3.0) -> float:
    """Distance between two vectors."""

    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    if a_arr.shape != b_arr.shape:
        raise ShapeError(f"shapes differ: {a_arr.shape} vs {b_arr.shape}")
    diff = a_arr - b_arr
    if metric == "euclidean":
        return float(np.sqrt(np.sum(diff * diff)))
    if metric == "manhattan":
        return float(np.sum(np.abs(diff)))
    if metric == "chebyshev":
        return float(np.max(np.abs(diff))) if diff.size else 0.0
    if metric == "minkowski":
        return float(np.sum(np.abs(diff) ** p) ** (1.0 / p))
    if metric == "cosine":
        denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        return float(1.0 - np.dot(a_arr, b_arr) / denom) if denom else float("nan")
    raise ValueError(f"unknown metric {metric!r}")


def is_orthogonal(a: np.ndarray, tolerance: float = 1e-8) -> bool:
    matrix = as_matrix(a)
    if matrix.shape[0] != matrix.shape[1]:
        return False
    return bool(np.allclose(matrix.T @ matrix, np.eye(matrix.shape[0]), atol=tolerance))


def projection(v: np.ndarray, onto: np.ndarray) -> np.ndarray:
    """Orthogonal projection of ``v`` onto the span of ``onto``."""

    v_arr, u_arr = np.asarray(v, float), np.asarray(onto, float)
    denominator = np.dot(u_arr, u_arr)
    if denominator == 0:
        raise NumericalError("cannot project onto the zero vector")
    return (np.dot(v_arr, u_arr) / denominator) * u_arr


def gram_schmidt(a: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Orthonormal basis for the columns of ``a`` via modified Gram–Schmidt."""

    matrix = as_matrix(a)
    basis: list[np.ndarray] = []
    for column in matrix.T:
        vector = column.astype(float).copy()
        for existing in basis:
            vector -= np.dot(vector, existing) * existing
        norm = np.linalg.norm(vector)
        if norm > tolerance:
            basis.append(vector / norm)
    if not basis:
        return np.zeros((matrix.shape[0], 0))
    return np.column_stack(basis)


def linear_regression_normal_equation(
    X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form least squares ``w = (XᵀX)^{-1}Xᵀy`` with an intercept.

    Returns ``(weights, bias)``.  A small ridge term is *not* added here; use
    :class:`research_workbench.models.LinearRegression` for regularised fits.
    """

    X_arr = as_matrix(X)
    y_arr = as_vector(y)
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ShapeError("X and y have different numbers of rows")
    design = np.column_stack([np.ones(X_arr.shape[0]), X_arr])
    coefficients, *_ = np.linalg.lstsq(design, y_arr, rcond=None)
    return coefficients[1:], np.array(coefficients[0])
