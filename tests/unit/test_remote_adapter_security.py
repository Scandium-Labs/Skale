"""Remote adapter timeout, redaction and retry-boundary tests."""

from __future__ import annotations

import json

import pytest

from research_workbench.adapters import RemoteAdapter
from research_workbench.benchmarking import BenchmarkCase
from research_workbench.exceptions import AdapterError


def test_remote_adapter_rejects_transport_without_timeout():
    adapter = RemoteAdapter(
        "provider",
        "model",
        transport=lambda payload: "ok",
        allow_network=True,
    )
    with pytest.raises(AdapterError, match="timeout"):
        adapter.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0)


def test_remote_adapter_redacts_endpoint_and_does_not_retry_auth_errors():
    endpoint = "https://user:pw@api.example.com/v1?api_key=sk-LEAK"
    calls = {"count": 0}

    def forbidden(payload, timeout=0.0):
        calls["count"] += 1
        raise PermissionError(f"401 for {endpoint}")

    adapter = RemoteAdapter(
        "provider",
        "model",
        transport=forbidden,
        endpoint=endpoint,
        allow_network=True,
        max_retries=3,
        retry_backoff=0.0,
    )
    identity = adapter.identity()
    assert identity["endpoint"] == "https://api.example.com/v1"
    descriptor = adapter.describe(None).to_dict()
    assert descriptor["metadata"]["endpoint"] == "https://api.example.com/v1"
    rendered = json.dumps({"identity": identity, "descriptor": descriptor})
    for secret in ("pw", "sk-LEAK", "api_key", "user:pw"):
        assert secret not in rendered

    with pytest.raises(AdapterError, match="PermissionError") as excinfo:
        adapter.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0)
    assert calls["count"] == 1
    assert "sk-LEAK" not in str(excinfo.value)
    assert "401" not in str(excinfo.value)
