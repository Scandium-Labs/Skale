"""Unit tests for the diagnostics engine and rule behaviour."""

from __future__ import annotations

import numpy as np

from research_workbench.diagnostics import (
    ModelDiagnostics,
    Rule,
    Severity,
    diagnose,
)
from research_workbench.diagnostics.base import DiagnosticResult


def issues(analysis) -> set[str]:
    return {result.issue for result in analysis.report.results}


def test_healthy_curves_produce_no_findings():
    analysis = diagnose(
        [1.0, 0.8, 0.6, 0.5, 0.45, 0.42, 0.40, 0.39],
        [1.1, 0.9, 0.7, 0.58, 0.5, 0.46, 0.44, 0.43],
    )
    assert not analysis.report.results
    assert "No diagnostic issues" in analysis.report.summary()


def test_overfitting_detected_with_evidence():
    train = [1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.15, 0.1]
    val = [1.05, 0.9, 0.8, 0.85, 1.0, 1.2, 1.4, 1.6]
    analysis = diagnose(train, val)
    assert "possible_overfitting" in issues(analysis)
    finding = next(
        result for result in analysis.report.results if result.issue == "possible_overfitting"
    )
    assert finding.severity in {Severity.HIGH, Severity.MEDIUM}
    assert finding.evidence["final_val_loss"] > finding.evidence["final_train_loss"]
    assert finding.suggested_experiments
    assert analysis.recommendations
    assert analysis.recommendations[0].score > 0
    assert diagnosis_can_explain(analysis)


def diagnosis_can_explain(analysis) -> bool:
    text = analysis.show()
    return "Ranked recommendations" in text and "possible_overfitting" in text


def test_underfitting_detected():
    train = [1.0, 0.999, 1.0, 0.999, 0.998, 0.999, 0.998]
    val = [1.1, 1.09, 1.1, 1.08, 1.09, 1.08, 1.08]
    analysis = diagnose(train, val)
    assert "possible_underfitting" in issues(analysis)


def test_learning_rate_too_high_detected():
    train = [1.0, 0.7, 1.2, 0.8, 1.3, 0.9, 1.4, 1.1]
    analysis = diagnose(train, [value + 0.1 for value in train])
    assert "learning_rate_likely_too_high" in issues(analysis)


def test_exploding_gradients_detected():
    from research_workbench.training import History

    history = History(
        epochs=list(range(1, 8)),
        train_loss=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        val_loss=[1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
        gradient_norm=[0.1, 0.1, 0.1, 0.1, 5.0, 0.1, 0.1],
        parameter_norm=[1.0] * 7,
        learning_rate=[0.01] * 7,
        epoch_time=[0.01] * 7,
    )
    analysis = ModelDiagnostics().analyze(history)
    assert "possible_exploding_gradients" in issues(analysis)


def test_vanishing_gradients_detected():
    from research_workbench.training import History

    history = History(
        epochs=list(range(1, 12)),
        train_loss=[1.0 - 0.01 * index for index in range(11)],
        val_loss=[1.1 - 0.01 * index for index in range(11)],
        gradient_norm=[1e-7] * 11,
        parameter_norm=[1.0] * 11,
        learning_rate=[0.01] * 11,
        epoch_time=[0.01] * 11,
    )
    analysis = ModelDiagnostics().analyze(history)
    assert "possible_vanishing_gradients" in issues(analysis)


def test_class_imbalance_with_predictions():
    y_true = np.array([0] * 95 + [1] * 5)
    y_pred = np.zeros_like(y_true)
    analysis = diagnose([1.0] * 6, [1.0] * 6, y_true=y_true, y_pred=y_pred)
    assert "class_imbalance" in issues(analysis)
    finding = next(
        result for result in analysis.report.results if result.issue == "class_imbalance"
    )
    assert finding.severity is Severity.HIGH
    assert finding.evidence["minority_recall"] == 0.0


def test_data_leakage_from_gap_and_rows():
    analysis = diagnose([1.0, 0.9, 0.8, 0.7], [0.5, 0.45, 0.4, 0.35])
    assert "possible_data_leakage" in issues(analysis)

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    row_analysis = diagnose(
        [1.0] * 6,
        [1.0] * 6,
        train_X=X,
        test_X=X,
    )
    assert "possible_data_leakage" in issues(row_analysis)


def test_missed_early_stopping():
    val = [1.0, 0.8, 0.6, 0.5, 0.6, 0.7, 0.8]
    analysis = diagnose([1.0 - 0.05 * index for index in range(7)], val)
    assert "best_checkpoint_not_used" in issues(analysis)


def test_dead_activations():
    analysis = ModelDiagnostics().analyze(
        train_loss=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
        val_loss=[1.1, 1.0, 0.9, 0.8, 0.7, 0.6],
        activations={"relu1": {"zero_fraction": 0.8, "saturation_fraction": 0.1}},
    )
    assert "dead_activations" in issues(analysis)


def test_custom_rule_and_sorting():
    class AlwaysRule(Rule):
        name = "always"

        def check(self, context, thresholds):
            return [
                DiagnosticResult(
                    issue="custom_issue",
                    severity=Severity.CRITICAL,
                    confidence=0.9,
                    evidence={"x": 1},
                )
            ]

    engine = ModelDiagnostics(rules=[AlwaysRule()])
    report = engine.analyze([1.0, 0.9, 0.8, 0.7, 0.6]).report
    assert report.results[0].issue == "custom_issue"
    assert report.to_dict()["summary"]["critical"] == 1


def test_broken_rule_does_not_hide_other_evidence():
    class BrokenRule(Rule):
        name = "broken"

        def check(self, context, thresholds):
            raise RuntimeError("boom")

    engine = ModelDiagnostics(rules=[BrokenRule()])
    analysis = engine.analyze([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    assert analysis.report.notes
    assert "broken" in analysis.report.notes[0]


def test_diagnostic_result_validates_confidence_and_severity():
    result = DiagnosticResult(issue="x", severity="high", confidence=2.0, evidence={})
    assert result.confidence == 1.0
    assert result.severity is Severity.HIGH


def test_analysis_serialises_thresholds_and_limitations():
    analysis = diagnose(
        [1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.15, 0.1],
        [1.05, 0.9, 0.8, 0.85, 1.0, 1.2, 1.4, 1.6],
    )
    payload = analysis.to_dict()
    assert payload["thresholds"]["min_epochs"] == 5
    finding = payload["report"]["results"][0]
    assert finding["code"] == finding["issue"]
    assert finding["limitations"]
    assert finding["schema_version"] == 1


def test_gap_only_leakage_is_medium_severity():
    analysis = diagnose([1.0, 0.9, 0.8, 0.7], [0.5, 0.45, 0.4, 0.35])
    finding = next(
        result for result in analysis.report.results if result.issue == "possible_data_leakage"
    )
    assert finding.severity is Severity.MEDIUM
    assert finding.confidence < 0.6
    assert any("not proof" in limitation for limitation in finding.limitations)


def test_overlapping_rows_are_high_severity_leakage():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    analysis = diagnose([1.0] * 6, [1.0] * 6, train_X=X, test_X=X)
    finding = next(
        result for result in analysis.report.results if result.issue == "possible_data_leakage"
    )
    assert finding.severity is Severity.HIGH
    assert finding.confidence >= 0.8


def test_insufficient_history_produces_no_findings():
    analysis = diagnose([1.0, 0.9], [0.95, 0.85])
    assert not analysis.report.results
