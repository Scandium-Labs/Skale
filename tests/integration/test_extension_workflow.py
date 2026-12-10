"""Documented extension contracts are executable.

These tests mirror the guides under ``docs/extending`` so the public extension
points cannot silently drift from their documentation.
"""

from __future__ import annotations

import numpy as np

from research_workbench.assistant import AIProvider, Message, ResearchAssistant
from research_workbench.benchmarking import Benchmark
from research_workbench.data import make_blobs
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.diagnostics.base import (
    DiagnosticContext,
    DiagnosticResult,
    DiagnosticThresholds,
    Rule,
    Severity,
)
from research_workbench.evaluation import MetricRecord
from research_workbench.exceptions import DataError, ProviderError
from research_workbench.models.base import BaseModel, ClassifierMixin
from research_workbench.neural_networks import Optimizer, Parameter, Tensor


class NearestCentroid(ClassifierMixin, BaseModel):
    name = "nearest_centroid"

    def __init__(self, shrink: float = 0.0) -> None:
        self.shrink = float(shrink)

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different row counts")
        self.classes_ = np.unique(y_arr)
        self.centroids_ = np.vstack([X_arr[y_arr == label].mean(axis=0) for label in self.classes_])
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        distances = ((X_arr[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(distances, axis=1)]


def test_custom_estimator_and_metric_benchmark():
    data = make_blobs(n_samples=120, n_features=3, centers=3, seed=0)
    metric = lambda y, p: float(np.mean(np.asarray(y).ravel() == np.asarray(p).ravel()))  # noqa: E731
    results = Benchmark(
        data,
        models=[("centroid", NearestCentroid())],
        metrics={"accuracy": metric},
        repetitions=1,
        seed=0,
        measure_memory=False,
    ).run()
    summary = results.aggregate()["centroid"]["accuracy"]
    assert summary["mean"] >= 0.5
    assert summary["n"] == 1


def test_custom_metric_record_semantics():
    record = MetricRecord(
        name="balanced_error",
        value=0.25,
        split="test",
        task="classification",
        higher_is_better=False,
        n_samples=40,
        input_kind="label",
    )
    assert record.finite
    assert record.to_dict()["higher_is_better"] is False


class ShortRunRule(Rule):
    name = "short_run"

    def check(self, context: DiagnosticContext, thresholds: DiagnosticThresholds):
        if context.n_epochs == 0 or context.n_epochs >= thresholds.min_epochs:
            return []
        return [
            DiagnosticResult(
                issue="training_run_too_short",
                severity=Severity.LOW,
                confidence=0.6,
                evidence={"epochs": context.n_epochs, "minimum": thresholds.min_epochs},
                recommendation="Treat convergence claims as provisional.",
                rule=self.name,
                limitations=["A short run can still be adequate for a tiny dataset."],
            )
        ]


def test_custom_diagnostic_rule():
    analysis = ModelDiagnostics(rules=[ShortRunRule()]).analyze(
        train_loss=[1.0, 0.9], val_loss=[1.1, 1.0]
    )
    codes = [result.issue for result in analysis.report.results]
    assert codes == ["training_run_too_short"]
    assert analysis.to_dict()["report"]["results"][0]["code"] == "training_run_too_short"


class SignSGD(Optimizer):
    name = "sign_sgd"

    def __init__(self, parameters, learning_rate: float = 0.01) -> None:
        super().__init__(parameters, learning_rate)
        self.steps = 0

    def step(self) -> None:
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            parameter.data -= self.learning_rate * np.sign(parameter.grad)
        self.steps += 1

    def reset_state(self) -> None:
        self.steps = 0

    def state_dict(self) -> dict:
        return {"steps": self.steps}


def test_custom_optimizer_step_and_state():
    parameter = Parameter(np.array([1.0, -2.0]), name="w")
    optimizer = SignSGD([parameter], learning_rate=0.5)
    parameter.grad = np.array([3.0, -0.25])
    optimizer.step()
    assert np.allclose(parameter.data, [0.5, -1.5])
    assert optimizer.state_dict() == {"steps": 1}
    optimizer.reset_state()
    assert optimizer.steps == 0


class EchoProvider(AIProvider):
    name = "echo"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    @property
    def available(self) -> bool:
        return self.enabled

    def generate(self, messages: list[Message], context: dict | None = None) -> str:
        if not self.enabled:
            raise ProviderError("echo provider is disabled")
        return " | ".join(message.content for message in messages if message.role == "user")


def test_custom_assistant_provider_and_offline_fallback():
    enabled = ResearchAssistant(provider=EchoProvider(enabled=True))
    text = enabled.explain_concept("sigmoid", level="intro")
    assert isinstance(text, str) and text

    disabled = ResearchAssistant(provider=EchoProvider(enabled=False))
    fallback = disabled.explain_concept("sigmoid", level="intro")
    assert isinstance(fallback, str) and fallback


def test_tensor_parameter_contract_used_by_layers():
    parameter = Parameter(np.array([2.0, 3.0]), name="scale")
    x = Tensor(np.array([1.0, 2.0]))
    output = x * parameter
    assert output.data.shape == (2,)
    (output * output).mean().backward()
    assert parameter.grad is not None
    assert np.allclose(parameter.grad, [2.0, 12.0])
