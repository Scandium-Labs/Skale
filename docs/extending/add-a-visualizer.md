# Add a visualiser

Visualisation is an optional extra. A visualiser must import Matplotlib or Plotly
lazily, accept plain arrays or model objects, return a figure object, and never
mutate model or training state.

## Optional dependency policy

```python
import numpy as np


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError(
            "Visualisation requires Matplotlib. Install with: pip install "
            '"ai-research-workbench[visualization]"'
        ) from exc
    return plt
```

The core package must remain importable without Matplotlib or Plotly.

## Example: residual histogram

```python
import numpy as np


def plot_residual_histogram(y_true, y_pred, ax=None, bins: int = 30, title: str = "Residuals"):
    plt = _pyplot()
    residuals = np.asarray(y_true, dtype=float).ravel() - np.asarray(y_pred, dtype=float).ravel()
    if residuals.size == 0:
        raise ValueError("residuals require at least one sample")
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    ax.hist(residuals, bins=bins, edgecolor="black", alpha=0.8)
    ax.axvline(0.0, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("residual (y_true - y_pred)")
    ax.set_ylabel("count")
    ax.set_title(title)
    return ax.figure
```

## Use it

```python
from research_workbench.models import LinearRegression

model = LinearRegression().fit(train_X, train_y)
figure = plot_residual_histogram(test_y, model.predict(test_X))
figure.savefig("residuals.png", dpi=120, bbox_inches="tight")
```

## Rules

- Import optional libraries inside the function, not at module import time.
- Raise `ImportError` naming the `visualization` extra.
- Do not call `plt.show()` in library code; let the caller decide.
- Do not fit scalers, change weights, or switch training mode.
- Accept an optional `ax` so callers can compose subplots.
- Add a test guarded by `importorskip("matplotlib")`.
- Keep defaults legible for black-and-white printing where practical.
