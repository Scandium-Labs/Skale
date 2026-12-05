"""JSON report rendering."""

from __future__ import annotations

import json
from typing import Any

__all__ = ["render_json", "to_serialisable"]


def to_serialisable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {key: to_serialisable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_serialisable(item) for item in value]
    return value


def render_json(value: Any, indent: int = 2) -> str:
    return json.dumps(to_serialisable(value), indent=indent, default=str, sort_keys=True)
