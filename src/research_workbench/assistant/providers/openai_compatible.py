"""OpenAI-compatible provider using only the standard library.

Any service exposing ``POST /chat/completions`` works: OpenAI, local gateways,
or hosted compatible endpoints. Base URLs must use HTTPS, except for HTTP on
loopback addresses.
"""

from __future__ import annotations

import os
from typing import Any

from ...exceptions import ProviderError
from ..interface import AIProvider, Message
from ._transport import parse_temperature, request_json, validate_base_url

__all__ = ["OpenAICompatibleProvider"]


class OpenAICompatibleProvider(AIProvider):
    name = "openai-compatible"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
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
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("RW_API_KEY")
        resolved_base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        )
        self.base_url = validate_base_url(resolved_base_url)
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.max_response_bytes = int(max_response_bytes)
        self.retry_backoff = float(retry_backoff)

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, messages: list[Message], context: dict[str, Any] | None = None) -> str:
        if not self.available:
            raise ProviderError("no API key configured for the OpenAI-compatible provider")
        body = {
            "model": self.model,
            "messages": [message.to_dict() for message in messages],
            "temperature": parse_temperature(os.environ.get("RW_TEMPERATURE")),
        }
        payload = request_json(
            f"{self.base_url}/chat/completions",
            body,
            {"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
            max_retries=self.max_retries,
            max_response_bytes=self.max_response_bytes,
            provider="OpenAI-compatible provider",
            retry_backoff=self.retry_backoff,
        )
        try:
            content = payload["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("content is not a string")
            return content.strip()
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError("provider response did not contain a message") from exc
