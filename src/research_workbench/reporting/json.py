"""JSON report rendering.

Non-finite numbers are converted to ``null`` so the output is valid JSON for
strict parsers. Python's default ``json`` module emits ``NaN`` and ``Infinity``
otherwise.
"""

from __future__ import annotations

import json
import math
from typing import Any

__all__ = ["render_json", "to_serialisable"]


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def to_serialisable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return to_serialisable(value.to_dict())
    if isinstance(value, dict):
        return {key: to_serialisable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_serialisable(item) for item in value]
    if isinstance(value, float):
        return _finite(value)
    # NumPy scalar floats are not always instances of ``float``.
    if type(value).__module__ == "numpy" and hasattr(value, "dtype"):
        try:
            if value.dtype.kind == "f":
                return _finite(float(value))
        except (TypeError, ValueError):
            pass
    return value


def render_json(value: Any, indent: int = 2) -> str:
    return json.dumps(
        to_serialisable(value),
        indent=indent,
        default=str,
        sort_keys=True,
        allow_nan=False,
    )
