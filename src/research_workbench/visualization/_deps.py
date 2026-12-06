"""Optional visualisation dependency checks with actionable messages."""

from __future__ import annotations

__all__ = ["require_matplotlib", "require_plotly"]

_INSTALL_HINT = 'pip install "ai-research-workbench[visualization]"'


def require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised by optional-dep tests
        raise ImportError(
            f"Matplotlib is required for this visualisation. Install it with: {_INSTALL_HINT}"
        ) from exc
    return plt


def require_plotly():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - exercised by optional-dep tests
        raise ImportError(
            f"Plotly is required for this visualisation. Install it with: {_INSTALL_HINT}"
        ) from exc
    return go
