"""OpenAI-compatible provider using only the standard library.

Any service exposing ``POST /chat/completions`` works: OpenAI, local gateways,
or hosted compatible endpoints.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from ...exceptions import ProviderError
from ..interface import AIProvider, Message

__all__ = ["OpenAICompatibleProvider"]


class OpenAICompatibleProvider(AIProvider):
    name = "openai-compatible"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("RW_API_KEY")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout = float(timeout)

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, messages: list[Message], context: dict[str, Any] | None = None) -> str:
        if not self.available:
            raise ProviderError("no API key configured for the OpenAI-compatible provider")
        body = {
            "model": self.model,
            "messages": [message.to_dict() for message in messages],
            "temperature": float(os.environ.get("RW_TEMPERATURE", "0.2")),
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"provider request failed: {exc}") from exc
        try:
            return payload["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as exc:
            raise ProviderError("provider response did not contain a message") from exc
