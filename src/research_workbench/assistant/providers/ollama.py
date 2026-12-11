"""Local Ollama provider (no cloud dependency)."""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from typing import Any

from ...exceptions import ProviderError
from ..interface import AIProvider, Message
from ._transport import read_limited, request_json, validate_base_url

__all__ = ["OllamaProvider"]


class OllamaProvider(AIProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        check_availability: bool = True,
        max_retries: int = 1,
        max_response_bytes: int = 2_000_000,
        retry_backoff: float = 0.5,
    ) -> None:
        if timeout <= 0:
            raise ProviderError("timeout must be positive")
        if max_retries < 0:
            raise ProviderError("max_retries must be >= 0")
        if max_response_bytes < 1:
            raise ProviderError("max_response_bytes must be positive")
        self.base_url = validate_base_url(
            base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
        )
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.max_response_bytes = int(max_response_bytes)
        self.retry_backoff = float(retry_backoff)
        self._available = None if check_availability else True
        if check_availability:
            self._available = self._ping()

    def _ping(self) -> bool:
        try:
            # The constructor validates the URL scheme and host.
            with urllib.request.urlopen(  # nosec B310
                f"{self.base_url}/api/tags", timeout=1.5
            ) as response:
                read_limited(response, self.max_response_bytes)
                return response.status == 200
        except (urllib.error.URLError, TimeoutError, OSError, ProviderError):
            return False

    @property
    def available(self) -> bool:
        return bool(self._available)

    def generate(self, messages: list[Message], context: dict[str, Any] | None = None) -> str:
        if not self.available:
            raise ProviderError(f"Ollama is not reachable at {self.base_url}")
        body = {
            "model": self.model,
            "messages": [message.to_dict() for message in messages],
            "stream": False,
        }
        payload = request_json(
            f"{self.base_url}/api/chat",
            body,
            {},
            timeout=self.timeout,
            max_retries=self.max_retries,
            max_response_bytes=self.max_response_bytes,
            provider="Ollama",
            retry_backoff=self.retry_backoff,
        )
        message = payload.get("message", {}) if isinstance(payload, dict) else {}
        content = message.get("content")
        if not isinstance(content, str) or not content:
            raise ProviderError("Ollama response did not contain content")
        return content.strip()
