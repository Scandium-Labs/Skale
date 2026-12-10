"""Capability-specific model adapters.

Run: ``python examples/model_adapters.py``

Demonstrates prediction, generative, inspectable and remote adapters without
requiring network access or optional frameworks.
"""

from __future__ import annotations

import json

from skale.adapters import (
    GenerativeAdapter,
    NativePredictionAdapter,
    RemoteAdapter,
    SequentialInspectionAdapter,
)
from skale.benchmarking import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    MetricSpec,
    run_suite,
)
from skale.data import make_moons, stratified_split
from skale.models import LogisticRegression
from skale.neural_networks import Dense, ReLU, Sequential


def prediction_demo() -> None:
    data = make_moons(n_samples=160, seed=0)
    train, test = stratified_split(data, test_size=0.25, seed=0)
    model = LogisticRegression(learning_rate=0.3, epochs=200).fit(train.X, train.y)
    protocol = BenchmarkProtocol(
        id="adapter-prediction",
        version="1.0.0",
        task="binary_classification",
        metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
        required_capabilities=("predict",),
        seed=0,
        limitations=("Synthetic smoke suite.",),
    )
    suite = BenchmarkSuite(
        id="adapter-prediction-suite",
        version="1.0.0",
        description="Prediction adapter smoke suite.",
        task="binary_classification",
        protocol=protocol,
        cases=tuple(
            BenchmarkCase(id=f"case-{i}", inputs=test.X[i : i + 1], target=test.y[i : i + 1])
            for i in range(8)
        ),
    )
    run = run_suite(suite, model, adapter=NativePredictionAdapter())
    print("prediction:", run.aggregate["exact_match"]["mean"], run.adapter_info["name"])


def inspection_demo() -> None:
    model = Sequential([Dense(2, 4, seed=0), ReLU(), Dense(4, 1, seed=1)])
    adapter = SequentialInspectionAdapter()
    metadata = adapter.layer_metadata(model)
    activations = adapter.activations(model, [[0.2, -0.1]])
    gradients = adapter.input_gradients(model, [[0.2, -0.1]])
    print("layers:", [item["type"] for item in metadata])
    print("activation keys:", list(activations))
    print("input gradient shape:", gradients.shape)


def generative_demo() -> None:
    def generate(prompt, temperature=0.0, seed=None):
        return f"[{temperature}/{seed}] {prompt.upper()}"

    adapter = GenerativeAdapter(generate=generate, settings={"temperature": 0.1})
    output = adapter.run_case(None, BenchmarkCase(id="g", inputs="hello skale"), 0, 7)
    print("generative:", output)


def remote_demo() -> None:
    def transport(payload, timeout=0.0):
        return {"output": f"remote response for {payload['case_id']} (timeout={timeout})"}

    adapter = RemoteAdapter(
        provider="example",
        model="example-model",
        revision="r1",
        transport=transport,
        allow_network=True,
        timeout=5.0,
        secret="not-a-real-token",
        data_retention="none",
    )
    output = adapter.run_case(None, BenchmarkCase(id="r-1", inputs="hello"), 0, 0)
    print("remote:", output)
    identity = json.dumps(adapter.identity(), sort_keys=True)
    assert "not-a-real-token" not in identity
    print("secret redacted:", "<redacted>" in identity)


def main() -> int:
    prediction_demo()
    inspection_demo()
    generative_demo()
    remote_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
