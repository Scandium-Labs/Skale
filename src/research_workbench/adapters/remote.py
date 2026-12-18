"""Remote model adapter with explicit opt-in and no secret leakage."""

from __future__ import annotations

import inspect
import random
import time
import urllib.error
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ..exceptions import AdapterError
from .base import BaseAdapter, Capability, ModelDescriptor, capability_names, jsonable

__all__ = ["RemoteAdapter"]


def _redact_url(url: str | None) -> str | None:
    if url is None:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "<redacted>"
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def _default_payload(case: Any) -> dict[str, Any]:
    return {
        "case_id": getattr(case, "id", None),
        "input": jsonable(getattr(case, "inputs", None)),
        "metadata": jsonable(getattr(case, "metadata", {})),
    }


def _default_parser(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, bytes):
        try:
            return response.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AdapterError("remote response is not UTF-8 text") from exc
    if isinstance(response, Mapping):
        for key in ("output", "text", "completion", "content"):
            value = response.get(key)
            if isinstance(value, str):
                return value
    raise AdapterError(
        "remote response must be text or a mapping with output/text/completion/content"
    )


class RemoteAdapter(BaseAdapter):
    """Wrap an explicit transport for a remote model.

    Network access is disabled unless ``allow_network=True``. The adapter sends
    only the payload built from the benchmark case; it never transmits datasets
    implicitly. Credentials are accepted as ``secret`` as a redaction control
    and are excluded from all descriptors and identity records; the transport
    itself is responsible for applying authentication.
    """

    name = "remote"
    version = "1.0.0"

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        transport: Callable[..., Any] | None = None,
        endpoint: str | None = None,
        revision: str | None = None,
        allow_network: bool = False,
        timeout: float = 30.0,
        max_retries: int = 1,
        retry_backoff: float = 0.5,
        secret: str | None = None,
        payload_builder: Callable[[Any], Mapping[str, Any]] | None = None,
        output_parser: Callable[[Any], str] | None = None,
        data_retention: str | None = None,
        capabilities: Any = None,
        max_response_chars: int = 1_000_000,
    ) -> None:
        if not provider or not model:
            raise ValueError("provider and model must be non-empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must be >= 0")
        if max_response_chars < 1:
            raise ValueError("max_response_chars must be positive")
        self.provider = provider
        self.model = model
        self.endpoint = endpoint
        self.revision = revision
        self.allow_network = bool(allow_network)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.secret = secret
        self.transport = transport
        self.payload_builder = payload_builder or _default_payload
        self.output_parser = output_parser or _default_parser
        self.data_retention = data_retention
        self.max_response_chars = int(max_response_chars)
        self._capabilities = (
            capability_names(capabilities)
            if capabilities is not None
            else {Capability.PREDICT.value, Capability.REMOTE.value}
        )

    def capabilities_for(self, model: Any) -> frozenset[str]:
        capabilities = set(self._capabilities)
        if self.allow_network:
            capabilities.add(Capability.NETWORK.value)
        return frozenset(capabilities)

    def describe(self, model: Any) -> ModelDescriptor:
        return ModelDescriptor(
            family="remote",
            name=f"{self.provider}/{self.model}",
            revision=self.revision,
            local=False,
            capabilities=tuple(sorted(self.capabilities_for(model))),
            network_required=self.allow_network,
            data_retention=self.data_retention,
            metadata={"endpoint": _redact_url(self.endpoint), "provider": self.provider},
        )

    def run_case(self, model: Any, case: Any, repetition: int, seed: int) -> str:
        if not self.allow_network:
            raise AdapterError(
                "remote adapter is disabled; pass allow_network=True only for authorised runs"
            )
        if self.transport is None:
            raise AdapterError("remote adapter requires a transport callable")
        if not self._transport_supports_timeout():
            raise AdapterError("remote transport must accept a timeout argument")
        payload = dict(self.payload_builder(case))
        payload.setdefault("repetition", repetition)
        payload.setdefault("seed", seed)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._call_transport(payload)
                output = self.output_parser(response)
                if not isinstance(output, str):
                    raise AdapterError("remote output parser must return str")
                if len(output) > self.max_response_chars:
                    raise AdapterError(
                        f"remote response has {len(output)} characters, exceeding "
                        f"max_response_chars={self.max_response_chars}"
                    )
                return output
            except AdapterError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504}:
                    raise AdapterError(f"remote request failed with HTTP {exc.code}") from exc
                last_error = exc
                if attempt >= self.max_retries:
                    break
            except (TimeoutError, ConnectionError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
            except Exception as exc:
                raise AdapterError(f"remote transport raised {type(exc).__name__}") from exc
            if attempt < self.max_retries:
                delay = min(30.0, (2**attempt) * self.retry_backoff)
                time.sleep(delay * (0.5 + random.random()))
        raise AdapterError(
            f"remote request failed after {self.max_retries + 1} attempt(s): "
            f"{type(last_error).__name__}"
        ) from last_error

    def _transport_supports_timeout(self) -> bool:
        transport = self.transport
        if transport is None:
            return False
        try:
            parameters = inspect.signature(transport).parameters
        except (TypeError, ValueError):
            return False
        return "timeout" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )

    def _call_transport(self, payload: Mapping[str, Any]) -> Any:
        transport = self.transport
        if transport is None:
            raise AdapterError("remote adapter requires a transport callable")
        return transport(payload, timeout=self.timeout)

    def identity(self) -> dict[str, Any]:
        info = super().identity()
        info.update(
            {
                "provider": self.provider,
                "model": self.model,
                "revision": self.revision,
                "endpoint": _redact_url(self.endpoint),
                "allow_network": self.allow_network,
                "timeout": self.timeout,
                "max_retries": self.max_retries,
                "secret": "<redacted>" if self.secret else None,
                "data_retention": self.data_retention,
                "max_response_chars": self.max_response_chars,
            }
        )
        return info
