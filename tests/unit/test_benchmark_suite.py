"""Benchmark protocol and suite lifecycle tests (1.13.0)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from research_workbench.benchmarking import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    CaseResult,
    MetricSpec,
    exact_match_scorer,
    load_run,
    run_suite,
)
from research_workbench.exceptions import ExperimentError


class ThresholdModel:
    """Predict 1 when the first feature is positive."""

    name = "threshold"

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold

    def predict(self, X):
        return (np.asarray(X, dtype=float)[:, 0] >= self.threshold).astype(int)


class RecordingAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def run_case(self, model, case, repetition, seed):
        self.calls.append((case.id, repetition, seed))
        return model.predict(case.inputs)


def make_protocol() -> BenchmarkProtocol:
    return BenchmarkProtocol(
        id="threshold-accuracy",
        version="1.0.0",
        task="binary_classification",
        description="Does the model classify a simple threshold rule?",
        metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
        repetitions=2,
        seed=11,
        limitations=("Synthetic cases only.",),
    )


def make_suite() -> BenchmarkSuite:
    cases = (
        BenchmarkCase(id="neg", inputs=[[-1.0, 0.0]], target=[0]),
        BenchmarkCase(id="pos", inputs=[[1.0, 0.0]], target=[1]),
        BenchmarkCase(
            id="excluded",
            inputs=[[0.0, 0.0]],
            target=[0],
            excluded=True,
            exclusion_reason="ambiguous boundary case",
        ),
    )
    return BenchmarkSuite(
        id="threshold-suite",
        version="1.0.0",
        description="Tiny deterministic classification suite.",
        task="binary_classification",
        protocol=make_protocol(),
        cases=cases,
        dataset_id="synthetic-threshold",
        dataset_version="1.0.0",
        dataset_hash="abc123",
        license="Apache-2.0",
        limitations=("Not a capability benchmark.",),
    )


def test_protocol_hash_is_stable_and_sensitive():
    first = make_protocol()
    second = BenchmarkProtocol(
        id=first.id,
        version=first.version,
        task=first.task,
        description=first.description,
        metrics=first.metrics,
        repetitions=first.repetitions,
        seed=first.seed,
        limitations=first.limitations,
    )
    assert first.hash == second.hash
    changed = BenchmarkProtocol(
        id=first.id,
        version="1.0.1",
        task=first.task,
        metrics=first.metrics,
    )
    assert changed.hash != first.hash


def test_suite_rejects_duplicate_cases_and_task_mismatch():
    case = BenchmarkCase(id="a", inputs=[[1.0]], target=[1])
    with pytest.raises(ValueError, match="duplicate case ids"):
        BenchmarkSuite(
            id="s",
            version="1.0.0",
            description="d",
            task="binary_classification",
            protocol=make_protocol(),
            cases=(case, case),
        )
    other = BenchmarkProtocol(id="p", version="1.0.0", task="regression", metrics=())
    with pytest.raises(ValueError, match="task must match"):
        BenchmarkSuite(
            id="s",
            version="1.0.0",
            description="d",
            task="binary_classification",
            protocol=other,
            cases=(case,),
        )


def test_suite_and_protocol_roundtrip():
    suite = make_suite()
    restored = BenchmarkSuite.from_dict(suite.to_dict())
    assert restored.id == suite.id
    assert restored.hash == suite.hash
    assert restored.protocol.hash == suite.protocol.hash
    assert [case.id for case in restored.cases] == [case.id for case in suite.cases]


def test_run_suite_records_every_case_and_repetition():
    adapter = RecordingAdapter()
    run = run_suite(make_suite(), ThresholdModel(), adapter=adapter)
    assert run.repetitions == 2
    assert len(run.case_results) == 6  # 3 cases x 2 repetitions
    assert run.aggregate["exact_match"]["n"] == 4
    assert run.aggregate["exact_match"]["mean"] == 1.0
    assert run.aggregate["_coverage"]["successful"] == 4
    assert run.aggregate["_coverage"]["excluded"] == 2
    assert [call[0] for call in adapter.calls] == ["neg", "pos", "neg", "pos"]
    assert [call[2] for call in adapter.calls] == [11, 11, 12, 12]
    assert run.adapter.endswith("RecordingAdapter")
    assert run.model["name"] == "threshold"


def test_excluded_cases_are_not_executed():
    run = run_suite(make_suite(), ThresholdModel(), repetitions=1)
    excluded = [result for result in run.case_results if result.excluded]
    assert len(excluded) == 1
    assert excluded[0].case_id == "excluded"
    assert excluded[0].exclusion_reason == "ambiguous boundary case"


def test_case_errors_are_captured_and_optional_raise():
    suite = make_suite()
    run = run_suite(suite, ThresholdModel(threshold=10.0), repetitions=1)
    assert any(result.error is None for result in run.case_results)
    assert run.aggregate["_coverage"]["failed"] == 0

    class Broken:
        def predict(self, X):
            raise RuntimeError("model exploded")

    broken = run_suite(suite, Broken(), repetitions=1)
    assert broken.aggregate["_coverage"]["failed"] == 2
    assert all(
        "model exploded" in (result.error or "")
        for result in broken.case_results
        if not result.excluded
    )
    with pytest.raises(RuntimeError, match="model exploded"):
        run_suite(suite, Broken(), repetitions=1, raise_on_error=True)


def test_missing_declared_metric_is_a_case_error():
    suite = BenchmarkSuite(
        id="needs-f1",
        version="1.0.0",
        description="d",
        task="binary_classification",
        protocol=BenchmarkProtocol(
            id="p",
            version="1.0.0",
            task="binary_classification",
            metrics=(MetricSpec("f1", direction="higher", input_kind="label"),),
        ),
        cases=(BenchmarkCase(id="a", inputs=[[1.0]], target=[1]),),
    )
    run = run_suite(suite, ThresholdModel(), repetitions=1)
    assert "did not return declared metrics" in run.case_results[0].error


def test_default_scorer_rejects_missing_target():
    suite = BenchmarkSuite(
        id="no-target",
        version="1.0.0",
        description="d",
        task="binary_classification",
        protocol=make_protocol(),
        cases=(BenchmarkCase(id="a", inputs=[[1.0]]),),
    )
    run = run_suite(suite, ThresholdModel(), repetitions=1)
    assert "no target" in run.case_results[0].error


def test_save_and_load_run_roundtrip(tmp_path):
    run = run_suite(make_suite(), ThresholdModel(), repetitions=1)
    directory = run.save(tmp_path / "run")
    assert (directory / "manifest.json").exists()
    assert (directory / "cases.jsonl").exists()
    assert (directory / "checksums.json").exists()
    restored = load_run(directory)
    assert restored.run_id == run.run_id
    assert restored.suite.id == run.suite.id
    assert restored.aggregate["exact_match"]["n"] == 2
    assert len(restored.case_results) == 3
    assert restored.to_markdown() == run.to_markdown()


def test_load_run_detects_tampering(tmp_path):
    run = run_suite(make_suite(), ThresholdModel(), repetitions=1)
    directory = run.save(tmp_path / "run")
    cases = directory / "cases.jsonl"
    cases.write_text(cases.read_text().replace("neg", "tampered"))
    with pytest.raises(ExperimentError, match="checksum mismatch"):
        load_run(directory)


def test_load_run_rejects_unknown_schema(tmp_path):
    run = run_suite(make_suite(), ThresholdModel(), repetitions=1)
    directory = run.save(tmp_path / "run")
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["schema_version"] = 99
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ExperimentError, match="unsupported run schema"):
        load_run(directory, verify_checksums=False)


def test_report_contains_provenance_and_limitations():
    run = run_suite(make_suite(), ThresholdModel(), repetitions=1)
    report = run.to_markdown()
    assert "threshold-suite" in report
    assert "Synthetic cases only." in report
    assert "Not a capability benchmark." in report
    assert "certification" in report
    assert "Excluded cases" in report


def test_case_result_roundtrip_handles_nan_metrics():
    result = CaseResult(case_id="a", repetition=0, metrics={"x": float("nan")})
    restored = CaseResult.from_dict(result.to_dict())
    assert np.isnan(restored.metrics["x"])


def test_benchmarking_import_does_not_load_optional_packages():
    code = """
import sys
import research_workbench.benchmarking
optional = [name for name in ("matplotlib", "plotly", "streamlit", "sklearn", "torch") if name in sys.modules]
print(optional)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_exact_match_scorer_requires_alignment():
    with pytest.raises(ValueError, match="shape mismatch"):
        exact_match_scorer(BenchmarkCase(id="a", inputs=[[1.0]], target=[1, 0]), [1])
