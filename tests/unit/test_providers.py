"""Provider transport hardening tests (no network access)."""

from __future__ import annotations

import json
import urllib.error

import pytest

from research_workbench.assistant.interface import Message
from research_workbench.assistant.providers.ollama import OllamaProvider
from research_workbench.assistant.providers.openai_compatible import OpenAICompatibleProvider
from research_workbench.exceptions import ProviderError


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body = body
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self.body if size < 0 else self.body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None


def openai_response(content: str = "hello") -> FakeResponse:
    return FakeResponse(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


def test_base_url_validation():
    with pytest.raises(ProviderError, match="unsupported base_url"):
        OpenAICompatibleProvider(api_key="key", base_url="file:///etc/passwd")
    with pytest.raises(ProviderError, match="unsupported base_url"):
        OpenAICompatibleProvider(api_key="key", base_url="http://example.com/v1")
    with pytest.raises(ProviderError, match="credentials"):
        OpenAICompatibleProvider(api_key="key", base_url="https://user:pass@example.com/v1")
    with pytest.raises(ProviderError, match="query"):
        OpenAICompatibleProvider(api_key="key", base_url="https://example.com/v1?x=1")

    provider = OpenAICompatibleProvider(api_key="key", base_url="https://example.com/v1/")
    assert provider.base_url == "https://example.com/v1"
    local = OllamaProvider(base_url="http://localhost:11434", check_availability=False)
    assert local.base_url == "http://localhost:11434"
    loopback = OpenAICompatibleProvider(api_key="key", base_url="http://127.0.0.1:8000/v1")
    assert loopback.base_url == "http://127.0.0.1:8000/v1"


def test_temperature_parsing(monkeypatch):
    monkeypatch.setenv("RW_TEMPERATURE", "hot")
    provider = OpenAICompatibleProvider(api_key="key", base_url="https://example.com/v1")
    with pytest.raises(ProviderError, match="temperature"):
        provider.generate([Message("user", "hi")])

    monkeypatch.setenv("RW_TEMPERATURE", "0.1")
    captured = {}

    def fake_urlopen(request, timeout=0.0):
        captured["body"] = json.loads(request.data)
        return openai_response("ok")

    monkeypatch.setattr("research_workbench.assistant.providers._transport.open_url", fake_urlopen)
    assert provider.generate([Message("user", "hi")]) == "ok"
    assert captured["body"]["temperature"] == pytest.approx(0.1)


def test_response_size_cap(monkeypatch):
    monkeypatch.setattr(
        "research_workbench.assistant.providers._transport.open_url",
        lambda request, timeout=0.0: FakeResponse(b"x" * 100),
    )
    provider = OpenAICompatibleProvider(
        api_key="key",
        base_url="https://example.com/v1",
        max_response_bytes=10,
    )
    with pytest.raises(ProviderError, match="exceeds"):
        provider.generate([Message("user", "hi")])


def test_retries_only_transient_http_errors(monkeypatch):
    attempts = {"count": 0}

    def flaky(request, timeout=0.0):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
        return openai_response("recovered")

    monkeypatch.setattr("research_workbench.assistant.providers._transport.open_url", flaky)
    provider = OpenAICompatibleProvider(
        api_key="key",
        base_url="https://example.com/v1",
        max_retries=2,
        retry_backoff=0.0,
    )
    assert provider.generate([Message("user", "hi")]) == "recovered"
    assert attempts["count"] == 3

    attempts["count"] = 0

    def unauthorised(request, timeout=0.0):
        attempts["count"] += 1
        raise urllib.error.HTTPError(request.full_url, 401, "no", {}, None)

    monkeypatch.setattr("research_workbench.assistant.providers._transport.open_url", unauthorised)
    with pytest.raises(ProviderError, match="HTTP 401"):
        provider.generate([Message("user", "hi")])
    assert attempts["count"] == 1


def test_ollama_uses_validated_transport(monkeypatch, tmp_path):
    captured = {}

    def fake_urlopen(request, timeout=0.0):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        return FakeResponse(json.dumps({"message": {"content": " local "}}).encode())

    monkeypatch.setattr("research_workbench.assistant.providers._transport.open_url", fake_urlopen)
    provider = OllamaProvider(
        base_url="http://localhost:11434",
        model="tiny",
        check_availability=False,
    )
    assert provider.generate([Message("user", "hi")]) == "local"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["model"] == "tiny"


def test_ollama_rejects_invalid_content(monkeypatch):
    monkeypatch.setattr(
        "research_workbench.assistant.providers._transport.open_url",
        lambda request, timeout=0.0: FakeResponse(b'{"message": {}}'),
    )
    provider = OllamaProvider(check_availability=False)
    with pytest.raises(ProviderError, match="content"):
        provider.generate([Message("user", "hi")])
