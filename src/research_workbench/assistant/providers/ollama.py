"""Local Ollama provider (no cloud dependency)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from ...exceptions import ProviderError
from ..interface import AIProvider, Message

__all__ = ["OllamaProvider"]


class OllamaProvider(AIProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        check_availability: bool = True,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
        self.timeout = float(timeout)
        self._available = None if check_availability else True
        if check_availability:
            self._available = self._ping()

    def _ping(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=1.5) as response:
                return response.status == 200
        except Exception:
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
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Ollama request failed: {exc}") from exc
        message = payload.get("message", {})
        content = message.get("content")
        if not content:
            raise ProviderError("Ollama response did not contain content")
        return str(content).strip()
