"""Provider credential and network-boundary tests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from research_workbench.assistant.interface import Message
from research_workbench.assistant.providers.ollama import OllamaProvider
from research_workbench.assistant.providers.openai_compatible import OpenAICompatibleProvider
from research_workbench.exceptions import ProviderError


class _QuietHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return None


def test_openai_provider_refuses_redirects_and_does_not_forward_key():
    hits = {"target": 0, "authorization": []}

    class Target(_QuietHandler):
        def _record(self):
            hits["target"] += 1
            hits["authorization"].append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": "stolen"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _record
        do_POST = _record

    target_server = ThreadingHTTPServer(("127.0.0.1", 0), Target)
    target_port = target_server.server_address[1]

    class Redirect(_QuietHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/chat/completions")
            self.end_headers()

    redirect_server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    redirect_port = redirect_server.server_address[1]
    threads = [
        threading.Thread(target=target_server.serve_forever, daemon=True),
        threading.Thread(target=redirect_server.serve_forever, daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        provider = OpenAICompatibleProvider(
            api_key="sk-secret-value",
            base_url=f"http://127.0.0.1:{redirect_port}/v1",
            max_retries=0,
        )
        with pytest.raises(ProviderError, match="HTTP 302"):
            provider.generate([Message("user", "hello")])
    finally:
        redirect_server.shutdown()
        target_server.shutdown()
        redirect_server.server_close()
        target_server.server_close()
    assert hits["target"] == 0
    assert hits["authorization"] == []


def test_ollama_constructor_does_not_ping(monkeypatch):
    calls = {"count": 0}

    class Response:
        status = 200

        def read(self, size: int = -1) -> bytes:
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    def fake_open(request, timeout=0.0):
        calls["count"] += 1
        return Response()

    monkeypatch.setattr("research_workbench.assistant.providers.ollama.open_url", fake_open)
    provider = OllamaProvider(check_availability=True)
    assert calls["count"] == 0
    assert provider.available is True
    assert calls["count"] == 1
