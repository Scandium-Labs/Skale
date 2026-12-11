"""Generative adapters for prompt-in / text-out models."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from ..exceptions import AdapterError
from .base import BaseAdapter, Capability

__all__ = ["GenerativeAdapter", "LocalGenerativeAdapter"]


def _extract_prompt(case: Any) -> str:
    inputs = case.inputs
    if isinstance(inputs, str):
        return inputs
    if isinstance(inputs, Mapping):
        for key in ("prompt", "text", "input"):
            value = inputs.get(key)
            if isinstance(value, str):
                return value
    raise AdapterError(
        f"case {getattr(case, 'id', '?')!r} inputs must be a string or a mapping with "
        "'prompt'/'text'/'input'"
    )


class GenerativeAdapter(BaseAdapter):
    """Call a text-generation function with declared settings.

    ``generate`` may be provided directly or resolved from ``model.generate``.
    Settings are passed only when the callable accepts them; unsupported
    settings raise instead of being silently ignored.
    """

    name = "generative"

    def __init__(
        self,
        generate: Any = None,
        settings: Mapping[str, Any] | None = None,
        *,
        max_output_chars: int | None = 100_000,
    ) -> None:
        if max_output_chars is not None and max_output_chars < 1:
            raise ValueError("max_output_chars must be positive or None")
        if settings is not None and not isinstance(settings, Mapping):
            raise TypeError("settings must be a mapping")
        self.generate = generate
        self.settings = dict(settings or {})
        self.max_output_chars = max_output_chars

    @property
    def capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.GENERATE})

    def _resolve(self, model: Any) -> Callable[..., Any]:
        generate = self.generate or getattr(model, "generate", None)
        if not callable(generate):
            raise AdapterError("model does not expose a callable generate()")
        return generate

    def run_case(self, model: Any, case: Any, repetition: int, seed: int) -> str:
        generate = self._resolve(model)
        prompt = _extract_prompt(case)
        if not prompt.strip():
            raise AdapterError(f"case {getattr(case, 'id', '?')!r} has an empty prompt")
        parameters: Mapping[str, inspect.Parameter]
        try:
            parameters = inspect.signature(generate).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        if accepts_kwargs:
            kwargs = {**self.settings, "seed": seed}
        else:
            unsupported = sorted(name for name in self.settings if name not in parameters)
            if unsupported:
                raise AdapterError(f"generate() does not accept settings {unsupported}")
            kwargs = {name: value for name, value in self.settings.items() if name in parameters}
            if "seed" in parameters:
                kwargs["seed"] = seed
        try:
            output = generate(prompt, **kwargs)
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(f"{type(exc).__name__}: {exc}") from exc
        if not isinstance(output, str):
            raise AdapterError(f"generate() must return str, got {type(output).__name__}")
        if not output.strip():
            raise AdapterError("generate() returned an empty response")
        if self.max_output_chars is not None and len(output) > self.max_output_chars:
            raise AdapterError(
                f"generate() returned {len(output)} characters, exceeding "
                f"max_output_chars={self.max_output_chars}"
            )
        return output

    def identity(self) -> dict[str, Any]:
        info = super().identity()
        info["settings"] = self.settings
        info["max_output_chars"] = self.max_output_chars
        return info


class LocalGenerativeAdapter(GenerativeAdapter):
    """Generative adapter for an in-process callable."""

    name = "local_generative"
