"""Read-only assistant context, structured schemas and provider validation."""

from __future__ import annotations

import json

import pytest

from research_workbench.assistant import (
    AssistantContextBuilder,
    AssistantExplanation,
    AssistantObservation,
    ResearchAssistant,
    build_experiment_context,
    validate_explanation,
)
from research_workbench.assistant.interface import AIProvider, Message
from research_workbench.exceptions import AssistantResponseError, ProviderError
from research_workbench.experiments import Experiment, ExperimentRegistry


def make_experiment() -> Experiment:
    return Experiment.create(
        name="context-demo",
        config={"lr": 0.01, "api_key": "super-secret", "nested": {"token": "abc"}},
        seed=7,
        description="context test",
        dataset_name="moons",
        dataset_hash="abc123",
        model_summary="Model: Sequential\nTotal parameters: 42",
        metrics={"test_accuracy": 0.91, "val_loss": 0.2},
        history={"epochs": [1, 2], "train_loss": [1.0, 0.8], "val_loss": [1.1, 0.9]},
        diagnostics={
            "report": {
                "results": [
                    {
                        "issue": "possible_overfitting",
                        "code": "possible_overfitting",
                        "severity": "high",
                        "confidence": 0.83,
                        "evidence": {"final_train_loss": 0.08},
                        "limitations": ["A single split can be noisy."],
                        "suggested_experiments": ["add dropout"],
                    }
                ]
            },
            "recommendations": [
                {
                    "issue": "possible_overfitting",
                    "experiment": "add dropout",
                    "reason": "validation loss diverges",
                    "expected_observation": "smaller gap",
                }
            ],
        },
        evaluations=[
            {
                "schema_version": 1,
                "task": "classification",
                "split": "validation",
                "n_samples": 100,
                "metrics": {},
            }
        ],
        split_manifest={"seed": 7, "splits": {"train": {"n_samples": 100}}},
        artifacts=[{"path": "outputs/history.npy", "checksum": "deadbeef"}],
        environment={
            "python": "3.11.0",
            "OPENAI_API_KEY": "secret",
            "nested": {"token": "abc"},
        },
        notes=["synthetic"],
    )


def test_default_context_is_bounded_and_excludes_environment():
    experiment = make_experiment()
    context = build_experiment_context(experiment)
    assert context.experiment_id == experiment.id
    assert "environment" not in context.fields
    assert set(context.fields) == {
        "model_summary",
        "training_history",
        "evaluation",
        "diagnostics",
        "configuration",
    }
    assert context["configuration"]["api_key"] == "[redacted]"
    assert context["configuration"]["nested"]["token"] == "[redacted]"
    assert "metric:test_accuracy" in context.evidence_refs
    assert "diagnostic:possible_overfitting" in context.evidence_refs
    assert "artifact:outputs/history.npy" not in context.evidence_refs
    assert context.to_json() == build_experiment_context(experiment).to_json()


def test_environment_can_be_requested_and_is_redacted():
    context = build_experiment_context(make_experiment(), include=["environment"])
    assert context["environment"]["OPENAI_API_KEY"] == "[redacted]"
    assert context["environment"]["nested"]["token"] == "[redacted]"
    assert context["environment"]["python"] == "3.11.0"


def test_unknown_context_field_is_rejected():
    with pytest.raises(ValueError, match="unsupported context fields"):
        build_experiment_context(make_experiment(), include=["raw_weights"])


def test_context_is_truncated_to_max_chars():
    experiment = make_experiment()
    experiment.model_summary = "x" * 50_000
    context = build_experiment_context(
        experiment,
        include=["model_summary", "training_history", "evaluation", "diagnostics", "configuration"],
        max_chars=2000,
    )
    assert context.size_chars <= 2000
    assert context.truncated
    assert context.omitted_fields


def test_context_builder_resolves_experiment_id(tmp_path):
    experiment = make_experiment()
    registry = ExperimentRegistry(tmp_path / "experiments.sqlite")
    registry.log(experiment)
    builder = AssistantContextBuilder(registry)
    context = builder.for_experiment(experiment.id, include=["evaluation"])
    assert context.experiment_id == experiment.id
    with pytest.raises(ValueError):
        AssistantContextBuilder().for_experiment(experiment.id)


def test_offline_structured_explanation_is_validated():
    assistant = ResearchAssistant(use_provider=False)
    explanation = assistant.explain_experiment_structured(make_experiment())
    assert isinstance(explanation, AssistantExplanation)
    assert explanation.observations
    assert explanation.evidence_refs
    assert explanation.limitations
    assert explanation.proposed_experiments
    assert all(proposal.approval_required for proposal in explanation.proposed_experiments)
    assert validation_roundtrip(explanation)


def validation_roundtrip(explanation: AssistantExplanation) -> bool:
    restored = AssistantExplanation.from_dict(explanation.to_dict())
    return restored.to_dict() == explanation.to_dict()


def test_schema_rejects_malformed_payloads():
    with pytest.raises(AssistantResponseError):
        AssistantExplanation.from_dict({})
    with pytest.raises(AssistantResponseError):
        AssistantExplanation.from_dict({"summary": "ok", "unknown": 1})
    with pytest.raises(AssistantResponseError):
        AssistantExplanation.from_dict({"summary": "", "observations": []})
    with pytest.raises(AssistantResponseError):
        AssistantExplanation.from_dict({"summary": "ok", "observations": [{"text": ""}]})
    with pytest.raises(AssistantResponseError):
        AssistantExplanation.from_dict({"summary": "ok", "observations": [1]})


def test_schema_rejects_unsafe_proposal_split():
    payload = {
        "summary": "ok",
        "observations": ["measured"],
        "proposed_experiments": [
            {
                "issue": "x",
                "experiment": "y",
                "reason": "z",
                "expected_observation": "w",
                "evaluation_split": "test",
            }
        ],
    }
    with pytest.raises(AssistantResponseError):
        validate_explanation(payload)


class JsonProvider(AIProvider):
    name = "json"

    def __init__(self, payload: str):
        self.payload = payload
        self.calls: list[list[Message]] = []

    @property
    def available(self) -> bool:
        return True

    def generate(self, messages, context=None):
        self.calls.append(list(messages))
        return self.payload


def valid_payload() -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "summary": "Recorded experiment with one finding.",
            "observations": [
                {"text": "accuracy is 0.91", "evidence_refs": ["metric:test_accuracy"]}
            ],
            "interpretations": ["overfitting is possible"],
            "limitations": ["single split"],
            "evidence_refs": ["metric:test_accuracy"],
            "proposed_experiments": [],
        }
    )


def test_provider_structured_output_is_validated():
    provider = JsonProvider(valid_payload())
    assistant = ResearchAssistant(provider=provider)
    explanation = assistant.explain_experiment_structured(make_experiment())
    assert explanation.summary.startswith("Recorded experiment")
    assert provider.calls
    assert "CONTEXT:" in provider.calls[0][-1].content


def test_invalid_provider_json_is_rejected():
    provider = JsonProvider("not json")
    assistant = ResearchAssistant(provider=provider)
    with pytest.raises(AssistantResponseError, match="invalid JSON"):
        assistant.explain_experiment_structured(make_experiment())


def test_invalid_provider_schema_is_rejected():
    provider = JsonProvider(json.dumps({"summary": "ok", "unexpected": True}))
    assistant = ResearchAssistant(provider=provider)
    with pytest.raises(AssistantResponseError, match="unknown"):
        assistant.explain_experiment_structured(make_experiment())


def test_provider_failure_is_not_hidden():
    class FailingProvider(AIProvider):
        name = "fail"

        @property
        def available(self):
            return True

        def generate(self, messages, context=None):
            raise ProviderError("provider down")

    assistant = ResearchAssistant(provider=FailingProvider())
    with pytest.raises(ProviderError, match="provider down"):
        assistant.explain_experiment_structured(make_experiment())


def test_offline_structured_path_makes_no_network_calls(monkeypatch):
    import socket

    def fail(*args, **kwargs):
        raise AssertionError("network call attempted")

    monkeypatch.setattr(socket, "socket", fail)
    assistant = ResearchAssistant(use_provider=False)
    explanation = assistant.explain_experiment_structured(make_experiment())
    assert isinstance(explanation, AssistantExplanation)


def test_explain_diagnostic_uses_evidence_and_limitations():
    from research_workbench.diagnostics import DiagnosticResult, Severity

    result = DiagnosticResult(
        issue="possible_overfitting",
        severity=Severity.HIGH,
        confidence=0.8,
        evidence={"train_loss": 0.1, "val_loss": 0.6},
        possible_causes=["capacity"],
        suggested_experiments=["add dropout"],
        limitations=["single split"],
    )
    text = ResearchAssistant(use_provider=False).explain_diagnostic(result)
    assert "train_loss=0.1" in text
    assert "Possible causes" in text
    assert "single split" in text
    assert "prediction confidence" in text


def test_observation_schema():
    observation = AssistantObservation("text", ("ref",))
    assert observation.to_dict() == {"text": "text", "evidence_refs": ["ref"]}
    with pytest.raises(AssistantResponseError):
        AssistantObservation("")
