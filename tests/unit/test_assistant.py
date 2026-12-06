"""Unit tests for the optional AI assistant and offline explanations."""

from __future__ import annotations

import pytest

from research_workbench.assistant import (
    ResearchAssistant,
    explain,
    format_proposals,
    list_concepts,
    propose_experiments,
)
from research_workbench.assistant.interface import AIProvider, Message
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.training import History


class FakeProvider(AIProvider):
    name = "fake"

    def __init__(self):
        self.calls = []

    @property
    def available(self):
        return True

    def generate(self, messages, context=None):
        self.calls.append(list(messages))
        return "provider answer grounded in evidence"


def history() -> History:
    return History(
        epochs=list(range(1, 9)),
        train_loss=[1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.15, 0.1],
        val_loss=[1.05, 0.9, 0.8, 0.85, 1.0, 1.2, 1.4, 1.6],
        gradient_norm=[1.0] * 8,
        parameter_norm=[1.0] * 8,
        learning_rate=[0.01] * 8,
        epoch_time=[0.01] * 8,
        metrics={"train_accuracy": [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99]},
    )


def test_offline_concept_explanations():
    assert "sigmoid" in list_concepts()
    text = explain("backpropagation")
    assert "Backpropagation" in text
    assert "chain rule" in text.lower()
    assert "Available topics" in explain("unknown-topic")
    assistant = ResearchAssistant(use_provider=False)
    assert "Adam" in assistant.explain_concept("adam")
    assert "no offline explanation" in assistant.explain_concept("nonsense").lower()


def test_offline_experiment_explanation():
    from research_workbench.experiments import Experiment

    experiment = Experiment.create(
        name="demo",
        config={"lr": 0.01},
        metrics={"accuracy": 0.9},
        dataset_name="moons",
        dataset_hash="deadbeef",
    )
    assistant = ResearchAssistant(use_provider=False)
    text = assistant.explain_experiment(experiment)
    assert "demo" in text
    assert "accuracy" in text
    assert "0.9" in text
    assert "prediction confidence" in text


def test_assistant_analyzes_history_with_diagnostics():
    analysis = ModelDiagnostics().analyze(history())
    assistant = ResearchAssistant(use_provider=False)
    text = assistant.analyze_history(history(), analysis=analysis)
    assert "Training history summary" in text
    assert "possible_overfitting" in text


def test_provider_is_used_when_available():
    provider = FakeProvider()
    assistant = ResearchAssistant(provider=provider)
    result = assistant.explain_concept("adam")
    assert result == "provider answer grounded in evidence"
    assert provider.calls
    system_message = provider.calls[0][0]
    assert system_message.role == "system"
    assert "Never invent metrics" in system_message.content


def test_provider_failure_falls_back_to_offline():
    class FailingProvider(AIProvider):
        name = "failing"

        @property
        def available(self):
            return True

        def generate(self, messages, context=None):
            from research_workbench.exceptions import ProviderError

            raise ProviderError("offline")

    assistant = ResearchAssistant(provider=FailingProvider())
    result = assistant.explain_concept("relu")
    assert "ReLU" in result
    assert "provider unavailable" in result.lower()


def test_proposals_require_approval_and_are_not_applied():
    analysis = ModelDiagnostics().analyze(history())
    proposals = propose_experiments(analysis)
    assert proposals
    assert all(proposal["approval_required"] for proposal in proposals)
    assert all(proposal["status"] == "proposed" for proposal in proposals)
    text = format_proposals(proposals)
    assert "approval required" in text.lower()
    assert "Nothing has been executed" in text


def test_offline_ask_routes_to_concepts():
    assistant = ResearchAssistant(use_provider=False)
    answer = assistant.ask("How does backpropagation work?")
    assert "Backpropagation" in answer
    generic = assistant.ask("what can you do")
    assert "Offline assistant" in generic


def test_null_provider_raises_if_called_directly():
    from research_workbench.assistant import NullProvider

    provider = NullProvider()
    assert provider.available is False
    with pytest.raises(RuntimeError):
        provider.generate([Message("user", "hi")])


def test_openai_provider_without_key_is_unavailable_and_raises(monkeypatch):
    from research_workbench.assistant import OpenAICompatibleProvider
    from research_workbench.exceptions import ProviderError

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RW_API_KEY", raising=False)
    provider = OpenAICompatibleProvider(api_key=None)
    assert provider.available is False
    with pytest.raises(ProviderError, match="no API key"):
        provider.generate([Message("user", "hello")])


def test_failed_provider_does_not_become_offline_silently():
    class FailingProvider(AIProvider):
        name = "failing"

        @property
        def available(self):
            return True

        def generate(self, messages, context=None):
            from research_workbench.exceptions import ProviderError

            raise ProviderError("timeout")

    assistant = ResearchAssistant(provider=FailingProvider())
    answer = assistant.explain_concept("sigmoid")
    assert "provider unavailable" in answer.lower()
    assert "timeout" in answer


def test_proposal_schema_validates_safety_rules():
    from research_workbench.assistant import ExperimentProposal, validate_proposal

    proposal = ExperimentProposal(
        issue="possible_overfitting",
        experiment="increase weight decay",
        reason="validation loss diverges",
        expected_observation="smaller train/validation gap",
        evaluation_metric="val_loss",
    )
    proposal.validate()
    assert proposal.approval_required is True
    assert proposal.status == "proposed"

    with pytest.raises(ValueError):
        validate_proposal(
            ExperimentProposal(
                issue="x",
                experiment="y",
                reason="z",
                expected_observation="w",
                approval_required=False,
            )
        )
    with pytest.raises(ValueError):
        validate_proposal(
            ExperimentProposal(
                issue="x",
                experiment="y",
                reason="z",
                expected_observation="w",
                evaluation_split="test",
            )
        )
    with pytest.raises(ValueError):
        validate_proposal(
            ExperimentProposal(
                issue="x",
                experiment="y",
                reason="z",
                expected_observation="w",
                status="executed",
            )
        )


def test_proposals_from_experiment_are_reviewable():
    from research_workbench.assistant import proposals_from_experiment

    payload = {
        "id": "exp_demo",
        "metrics": {"val_loss": 0.4, "test_accuracy": 0.9},
        "diagnostics": {
            "recommendations": [
                {
                    "issue": "possible_overfitting",
                    "experiment": "add dropout",
                    "reason": "validation loss diverges",
                    "expected_observation": "smaller gap",
                },
                {
                    "issue": "possible_overfitting",
                    "experiment": "add dropout",
                    "reason": "duplicate",
                    "expected_observation": "duplicate",
                },
            ]
        },
    }
    proposals = proposals_from_experiment(payload)
    assert len(proposals) == 1
    assert proposals[0].baseline_experiment_id == "exp_demo"
    assert proposals[0].evaluation_metric == "val_loss"
    assert proposals[0].evaluation_split == "validation"
    assert proposals[0].approval_required is True


def test_proposals_absent_without_diagnostics():
    from research_workbench.assistant import proposals_from_experiment

    assert proposals_from_experiment({"id": "x", "metrics": {}, "diagnostics": {}}) == []
    assert proposals_from_experiment({"id": "x", "metrics": {}}) == []
