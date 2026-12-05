"""Computational-graph inspection helpers.

These functions expose the graph that :meth:`Tensor.backward` traverses, which
makes automatic differentiation observable rather than magical.
"""

from __future__ import annotations

from .tensor import Tensor

__all__ = ["topological_order", "graph_description"]


def topological_order(root: Tensor) -> list[Tensor]:
    """Parents before children; reverse this list for the backward pass."""

    order: list[Tensor] = []
    visited: set[int] = set()

    def visit(node: Tensor) -> None:
        if id(node) in visited:
            return
        visited.add(id(node))
        for parent in node._prev:
            visit(parent)
        order.append(node)

    visit(root)
    return order


def graph_description(root: Tensor) -> list[dict[str, object]]:
    """Describe every node in evaluation order (useful for diagrams)."""

    return [
        {
            "id": id(node),
            "operation": node._op or "leaf",
            "shape": node.shape,
            "requires_grad": node.requires_grad,
            "parents": [id(parent) for parent in node._prev],
        }
        for node in topological_order(root)
    ]
