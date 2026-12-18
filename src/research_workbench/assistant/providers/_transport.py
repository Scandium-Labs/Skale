"""Shared transport helpers for HTTP-based assistant providers."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from ...exceptions import ProviderError

__all__ = [
    "validate_base_url",
    "parse_temperature",
    "request_json",
    "read_limited",
    "open_url",
]

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_DEFAULT_MAX_RESPONSE_BYTES = 2_000_000


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so credentials are never forwarded to another origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def open_url(request: Any, timeout: float):
    """Open a URL without following redirects."""

    return _OPENER.open(request, timeout=timeout)


def validate_base_url(url: str, *, allow_http_localhost: bool = True) -> str:
    """Accept HTTPS hosts, plus HTTP on loopback for local services."""

    if not isinstance(url, str) or not url.strip():
        raise ProviderError("base_url must be a non-empty URL")
    if any(character.isspace() or ord(character) < 32 for character in url):
        raise ProviderError("base_url must not contain whitespace or control characters")
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        raise ProviderError("base_url must not contain credentials")
    if parsed.query or parsed.fragment:
        raise ProviderError("base_url must not contain a query string or fragment")
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https":
        if not host:
            raise ProviderError("base_url must include a hostname")
        return url.rstrip("/")
    if parsed.scheme == "http" and allow_http_localhost and host in _LOCAL_HOSTS:
        return url.rstrip("/")
    raise ProviderError(
        f"unsupported base_url {url!r}: use https, or http on localhost for local services"
    )


def parse_temperature(
    value: str | float | None,
    *,
    default: float = 0.2,
    minimum: float = 0.0,
    maximum: float = 2.0,
) -> float:
    """Parse ``RW_TEMPERATURE`` with a clear configuration error."""

    if value is None or value == "":
        return default
    try:
        temperature = float(value)
    except (TypeError, ValueError) as exc:
        raise ProviderError(f"temperature must be a number, got {value!r}") from exc
    if not math.isfinite(temperature) or not minimum <= temperature <= maximum:
        raise ProviderError(
            f"temperature must be between {minimum} and {maximum}, got {temperature!r}"
        )
    return temperature


def read_limited(response: Any, max_bytes: int) -> bytes:
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ProviderError(f"provider response exceeds the {max_bytes}-byte limit")
    return data


def request_json(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float,
    max_retries: int,
    max_response_bytes: int,
    provider: str,
    retry_backoff: float = 0.5,
) -> Any:
    """POST JSON with bounded retries for transport failures and 429/5xx.

    Request errors such as 400/401/403 are configuration or authorisation
    problems; retrying them only delays the error.
    """

    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    if max_response_bytes < 1:
        raise ValueError("max_response_bytes must be positive")
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            # The URL scheme and host are restricted by validate_base_url; the
            # opener refuses redirects so credentials never cross origins.
            with open_url(request, timeout=timeout) as response:
                data = read_limited(response, max_response_bytes)
            try:
                return json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProviderError(f"{provider} returned invalid JSON") from exc
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_STATUSES or attempt >= max_retries:
                raise ProviderError(f"{provider} request failed with HTTP {exc.code}") from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt >= max_retries:
                raise ProviderError(f"{provider} request failed: {type(exc).__name__}") from exc
            last_error = exc
        time.sleep(min(retry_backoff * (2**attempt), 4.0))
    raise ProviderError(
        f"{provider} request failed after {max_retries + 1} attempt(s): {type(last_error).__name__}"
    )
