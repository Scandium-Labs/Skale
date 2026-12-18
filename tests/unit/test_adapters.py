"""Model adapter contract tests (1.14.0)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from research_workbench.adapters import (
    Capability,
    GenerativeAdapter,
    NativePredictionAdapter,
    PredictionAdapter,
    RemoteAdapter,
    SequentialInspectionAdapter,
    SklearnPredictionAdapter,
)
from research_workbench.benchmarking import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    MetricSpec,
    run_suite,
)
from research_workbench.exceptions import AdapterError, CapabilityError
from research_workbench.neural_networks import Dense, ReLU, Sequential


class Estimator:
    name = "estimator"

    def predict(self, X):
        return (np.asarray(X, dtype=float)[:, 0] >= 0).astype(int)

    def predict_proba(self, X):
        positive = (np.asarray(X, dtype=float)[:, 0] >= 0).astype(float)
        return np.column_stack([1.0 - positive, positive])

    def decision_function(self, X):
        return np.asarray(X, dtype=float)[:, 0]


class SpyEstimator(Estimator):
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return super().predict(X)


def make_protocol(**kwargs) -> BenchmarkProtocol:
    return BenchmarkProtocol(
        id="adapter-test",
        version="1.0.0",
        task="binary_classification",
        metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
        **kwargs,
    )


def make_suite(**protocol_kwargs) -> BenchmarkSuite:
    return BenchmarkSuite(
        id="adapter-suite",
        version="1.0.0",
        description="Adapter contract suite.",
        task="binary_classification",
        protocol=make_protocol(**protocol_kwargs),
        cases=(
            BenchmarkCase(id="neg", inputs=[[-1.0]], target=[0]),
            BenchmarkCase(id="pos", inputs=[[1.0]], target=[1]),
        ),
    )


def make_sequential() -> Sequential:
    return Sequential([Dense(2, 3, seed=0), ReLU(), Dense(3, 1, seed=1)])


def test_prediction_adapter_capabilities_and_outputs():
    estimator = Estimator()
    label = PredictionAdapter("label")
    probability = PredictionAdapter("probability")
    decision = PredictionAdapter("decision")
    assert label.capabilities_for(estimator) == {
        "predict",
        "predict_proba",
        "decision_function",
    }
    assert label.run_case(estimator, BenchmarkCase(id="a", inputs=[[1.0]]), 0, 0).tolist() == [1]
    assert probability.run_case(estimator, BenchmarkCase(id="a", inputs=[[1.0]]), 0, 0).shape == (
        1,
        2,
    )
    assert decision.run_case(estimator, BenchmarkCase(id="a", inputs=[[-1.0]]), 0, 0).tolist() == [
        -1.0
    ]


def test_prediction_adapter_rejects_missing_methods():
    class Bare:
        pass

    with pytest.raises(AdapterError, match="predict"):
        PredictionAdapter("label").run_case(Bare(), BenchmarkCase(id="a", inputs=[[1.0]]), 0, 0)
    with pytest.raises(AdapterError, match="predict_proba"):
        PredictionAdapter("probability").run_case(
            Bare(), BenchmarkCase(id="a", inputs=[[1.0]]), 0, 0
        )


def test_native_and_sklearn_adapters_record_identity():
    native = NativePredictionAdapter()
    sklearn = SklearnPredictionAdapter("label")
    assert native.identity()["name"] == "native_prediction"
    assert sklearn.identity()["name"] == "sklearn_prediction"
    assert native.identity()["output"] == "auto"


def test_capability_mismatch_fails_before_execution():
    protocol = make_protocol(required_capabilities=("activations",))
    suite = BenchmarkSuite(
        id="needs-activations",
        version="1.0.0",
        description="d",
        task="binary_classification",
        protocol=protocol,
        cases=(BenchmarkCase(id="a", inputs=[[1.0]], target=[1]),),
    )
    spy = SpyEstimator()
    with pytest.raises(CapabilityError, match="activations"):
        run_suite(suite, spy, adapter=PredictionAdapter())
    assert spy.calls == 0


def test_inspection_adapter_satisfies_capabilities():
    protocol = make_protocol(required_capabilities=("predict", "activations", "gradients"))
    suite = BenchmarkSuite(
        id="inspectable",
        version="1.0.0",
        description="d",
        task="binary_classification",
        protocol=protocol,
        cases=(BenchmarkCase(id="a", inputs=[[0.1, -0.2]], target=[0]),),
    )
    run = run_suite(
        suite,
        make_sequential(),
        adapter=SequentialInspectionAdapter(),
        scorer=lambda case, output: {"exact_match": 1.0},
    )
    assert run.aggregate["_coverage"]["failed"] == 0
    assert "activations" in run.model["capabilities"]


def test_sequential_inspection_metadata_activations_and_gradients():
    model = make_sequential()
    model.train()
    adapter = SequentialInspectionAdapter()
    metadata = adapter.layer_metadata(model)
    assert [item["type"] for item in metadata] == ["Dense", "ReLU", "Dense"]
    assert metadata[0]["n_parameters"] == 2 * 3 + 3

    activations = adapter.activations(model, np.array([[0.5, -0.5]]))
    assert list(activations) == ["0:Dense", "1:ReLU", "2:Dense"]
    assert activations["0:Dense"].shape == (1, 3)
    assert activations["2:Dense"].shape == (1, 1)
    assert model.training is True
    assert model.input_shape_ is None

    for parameter in model.parameters():
        parameter.grad = np.ones_like(parameter.data)
    before = [parameter.data.copy() for parameter in model.parameters()]
    grads = adapter.input_gradients(model, np.array([[0.5, -0.5]]))
    assert grads.shape == (1, 2)
    assert np.all(np.isfinite(grads))
    assert all(
        np.array_equal(a, b)
        for a, b in zip(before, [p.data for p in model.parameters()], strict=False)
    )
    assert all(np.array_equal(p.grad, np.ones_like(p.data)) for p in model.parameters())
    assert model.training is True


def test_inspection_adapter_rejects_non_sequential():
    adapter = SequentialInspectionAdapter()
    with pytest.raises(AdapterError, match="Sequential"):
        adapter.layer_metadata(Estimator())
    assert adapter.capabilities_for(Estimator()) == frozenset()


def test_generative_adapter_prompt_settings_and_seed():
    def generate(prompt, temperature=0.0, seed=None):
        return f"{prompt}|{temperature}|{seed}"

    adapter = GenerativeAdapter(generate=generate, settings={"temperature": 0.2})
    output = adapter.run_case(None, BenchmarkCase(id="g", inputs="hello"), 0, 7)
    assert output == "hello|0.2|7"
    mapped = adapter.run_case(None, BenchmarkCase(id="g", inputs={"prompt": "hi"}), 0, 1)
    assert mapped == "hi|0.2|1"


def test_generative_adapter_validation():
    with pytest.raises(AdapterError, match="empty prompt"):
        GenerativeAdapter(generate=lambda prompt: "x").run_case(
            None, BenchmarkCase(id="g", inputs="  "), 0, 0
        )
    with pytest.raises(AdapterError, match="must return str"):
        GenerativeAdapter(generate=lambda prompt: 123).run_case(
            None, BenchmarkCase(id="g", inputs="hi"), 0, 0
        )
    with pytest.raises(AdapterError, match="max_output_chars"):
        GenerativeAdapter(generate=lambda prompt: "abcdef", max_output_chars=3).run_case(
            None, BenchmarkCase(id="g", inputs="hi"), 0, 0
        )
    with pytest.raises(AdapterError, match="does not accept settings"):
        GenerativeAdapter(generate=lambda prompt: "x", settings={"top_p": 0.9}).run_case(
            None, BenchmarkCase(id="g", inputs="hi"), 0, 0
        )


def test_remote_adapter_requires_explicit_opt_in():
    adapter = RemoteAdapter("provider", "model", transport=lambda payload: "ok")
    with pytest.raises(AdapterError, match="allow_network=True"):
        adapter.run_case(None, BenchmarkCase(id="r", inputs="hello"), 0, 0)
    assert adapter.capabilities_for(None) == frozenset({"predict", "remote"})


def test_remote_adapter_transport_payload_and_secret_redaction():
    calls = []

    def transport(payload, timeout=0.0):
        calls.append((payload, timeout))
        return {"output": "remote-ok"}

    adapter = RemoteAdapter(
        "provider",
        "model",
        transport=transport,
        allow_network=True,
        timeout=5.0,
        revision="r1",
        secret="super-secret-token",
    )
    output = adapter.run_case(None, BenchmarkCase(id="r", inputs={"prompt": "hi"}), 2, 9)
    assert output == "remote-ok"
    assert calls[0][0]["case_id"] == "r"
    assert calls[0][0]["repetition"] == 2
    assert calls[0][0]["seed"] == 9
    assert calls[0][1] == 5.0
    identity = json.dumps(adapter.identity())
    assert "super-secret-token" not in identity
    assert "<redacted>" in identity
    descriptor = adapter.describe(None).to_dict()
    assert descriptor["local"] is False
    assert descriptor["revision"] == "r1"
    assert "network" in descriptor["capabilities"]


def test_remote_adapter_retries_and_normalises_errors():
    attempts = {"count": 0}

    def flaky(payload, timeout=0.0):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("temporary")
        return "ok"

    adapter = RemoteAdapter(
        "provider",
        "model",
        transport=flaky,
        allow_network=True,
        max_retries=2,
        retry_backoff=0.0,
    )
    assert adapter.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0) == "ok"
    assert attempts["count"] == 3

    def broken(payload, timeout=0.0):
        raise ConnectionError("down")

    failing = RemoteAdapter(
        "provider",
        "model",
        transport=broken,
        allow_network=True,
        max_retries=1,
        retry_backoff=0.0,
    )
    with pytest.raises(AdapterError, match="2 attempt"):
        failing.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0)


def test_remote_adapter_does_not_retry_programming_errors():
    calls = {"count": 0}

    def broken(payload, timeout=0.0):
        calls["count"] += 1
        raise RuntimeError("bad transport implementation")

    adapter = RemoteAdapter(
        "provider", "model", transport=broken, allow_network=True, max_retries=3
    )
    with pytest.raises(AdapterError, match="RuntimeError"):
        adapter.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0)
    assert calls["count"] == 1


def test_remote_adapter_rejects_unsupported_response():
    adapter = RemoteAdapter(
        "provider",
        "model",
        transport=lambda payload, timeout=0.0: 42,
        allow_network=True,
    )
    with pytest.raises(AdapterError, match="remote response"):
        adapter.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0)


def test_run_suite_records_adapter_provenance():
    run = run_suite(make_suite(), Estimator(), adapter=NativePredictionAdapter())
    assert run.adapter_info["name"] == "native_prediction"
    assert "predict" in run.adapter_info["capabilities"]
    assert "predict" in run.model["capabilities"]
    restored = run.to_dict()["adapter_info"]
    assert restored["name"] == "native_prediction"


def test_run_suite_records_adapter_descriptor_failure():
    class BrokenDescribeAdapter(PredictionAdapter):
        def describe(self, model):
            raise RuntimeError("descriptor unavailable")

    run = run_suite(make_suite(), Estimator(), adapter=BrokenDescribeAdapter())
    assert run.model["adapter_descriptor_error"] == "RuntimeError"


def test_adapters_import_does_not_load_optional_packages():
    code = """
import sys
import research_workbench.adapters
optional = [name for name in ("matplotlib", "plotly", "streamlit", "sklearn", "torch", "openai") if name in sys.modules]
print(optional)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_capability_enum_values():
    assert Capability.PREDICT.value == "predict"
    assert Capability.GENERATE.value == "generate"


def test_remote_adapter_response_size_and_type_limits():
    large = RemoteAdapter(
        "provider",
        "model",
        transport=lambda payload, timeout=0.0: "abcdef",
        allow_network=True,
        max_response_chars=3,
    )
    with pytest.raises(AdapterError, match="max_response_chars"):
        large.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0)

    wrong_type = RemoteAdapter(
        "provider",
        "model",
        transport=lambda payload, timeout=0.0: "ok",
        allow_network=True,
        output_parser=lambda response: 123,
    )
    with pytest.raises(AdapterError, match="must return str"):
        wrong_type.run_case(None, BenchmarkCase(id="r", inputs="x"), 0, 0)
