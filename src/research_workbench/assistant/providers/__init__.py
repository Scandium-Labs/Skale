"""Optional AI providers.

Importing this package never performs network access.  Provider construction is
explicit, and the offline path is always available.
"""

from __future__ import annotations

from ..interface import AIProvider, NullProvider
from .ollama import OllamaProvider
from .openai_compatible import OpenAICompatibleProvider

__all__ = [
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "AIProvider",
    "NullProvider",
    "default_provider",
]


def default_provider() -> AIProvider:
    """Return the first available provider or ``NullProvider``.

    Set ``OPENAI_API_KEY`` for the OpenAI-compatible provider, or run Ollama
    locally.  No network call is made unless a provider is actually available.
    """

    candidate = OpenAICompatibleProvider()
    if candidate.available:
        return candidate
    ollama = OllamaProvider()
    if ollama.available:
        return ollama
    return NullProvider()
