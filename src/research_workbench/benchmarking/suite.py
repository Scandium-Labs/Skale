"""Versioned benchmark protocols, suites and per-case runs.

This module extends the existing :class:`~research_workbench.benchmarking.Benchmark`
runner rather than replacing it. ``Benchmark`` answers "which model scores higher
on a fixed split?". The protocol layer answers the reproducibility questions a
research benchmark needs:

* what exactly was evaluated (protocol id, version and hash);
* which cases ran and what each produced;
* which cases failed or were excluded, and why;
* how per-case scores aggregate;
* what artifact and environment evidence was recorded.

The implementation is deliberately small and data-only. It uses JSON-compatible
records and never pickles model outputs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..exceptions import CapabilityError, ExperimentError

__all__ = [
    "MetricSpec",
    "BenchmarkProtocol",
    "BenchmarkCase",
    "BenchmarkSuite",
    "CaseResult",
    "SuiteRun",
    "run_suite",
    "load_run",
    "exact_match_scorer",
    "label_accuracy_scorer",
    "describe_model",
]

_DIRECTIONS = {"higher", "lower"}
_INPUT_KINDS = {"label", "probability", "continuous", "text", "structured", "unknown"}


# --------------------------------------------------------------------- helpers
def _jsonable(value: Any) -> Any:
    """Convert a value into JSON-compatible data without pickling."""

    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, str | int | bool) or value is None:
        return value
    return {
        "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value)[:500],
    }


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_text(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _require_version(value: str, label: str) -> None:
    _require_text(value, label)
    parts = value.split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"{label} must look like a version such as '1.0.0'")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_model(model: Any) -> dict[str, Any]:
    """Return a JSON-compatible model descriptor for provenance."""

    info: dict[str, Any] = {
        "type": f"{type(model).__module__}.{type(model).__qualname__}",
    }
    for attribute in ("name", "version", "revision", "seed"):
        if hasattr(model, attribute):
            info[attribute] = _jsonable(getattr(model, attribute))
    if hasattr(model, "get_params") and callable(model.get_params):
        try:
            info["params"] = _jsonable(model.get_params())
        except Exception:  # pragma: no cover - intentional: user model.get_params defensive check
            info["params"] = "unavailable"
    if hasattr(model, "n_parameters"):
        try:
            info["n_parameters"] = int(model.n_parameters)
        except Exception:  # pragma: no cover - intentional: user model.n_parameters defensive check
            pass
    return info


# ------------------------------------------------------------------- protocol
@dataclass(frozen=True, slots=True)
class MetricSpec:
    """A declared metric and its semantics."""

    name: str
    direction: str = "higher"
    input_kind: str = "unknown"
    description: str = ""

    def __post_init__(self) -> None:
        _require_text(self.name, "metric name")
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"metric direction must be one of {sorted(_DIRECTIONS)}")
        if self.input_kind not in _INPUT_KINDS:
            raise ValueError(f"metric input_kind must be one of {sorted(_INPUT_KINDS)}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "direction": self.direction,
            "input_kind": self.input_kind,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MetricSpec:
        return cls(
            name=payload["name"],
            direction=payload.get("direction", "higher"),
            input_kind=payload.get("input_kind", "unknown"),
            description=payload.get("description", ""),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkProtocol:
    """A versioned evaluation procedure.

    The protocol describes *how* cases are scored and repeated. Dataset and case
    content belong to the suite so the same protocol can be reused.
    """

    id: str
    version: str
    task: str
    description: str = ""
    metrics: tuple[MetricSpec, ...] = ()
    repetitions: int = 1
    seed: int = 0
    split: str = "test"
    prompt_template_version: str | None = None
    timeout_seconds: float | None = None
    required_capabilities: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.id, "protocol id")
        _require_version(self.version, "protocol version")
        _require_text(self.task, "protocol task")
        if not isinstance(self.repetitions, int) or self.repetitions < 1:
            raise ValueError("repetitions must be an integer >= 1")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive or None")
        for capability in self.required_capabilities:
            if not isinstance(capability, str) or not capability.strip():
                raise ValueError("required_capabilities must contain non-empty strings")
        names = [metric.name for metric in self.metrics]
        if len(set(names)) != len(names):
            raise ValueError("metric names must be unique")

    @property
    def hash(self) -> str:
        return _canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "task": self.task,
            "description": self.description,
            "metrics": [metric.to_dict() for metric in self.metrics],
            "repetitions": self.repetitions,
            "seed": self.seed,
            "split": self.split,
            "prompt_template_version": self.prompt_template_version,
            "timeout_seconds": self.timeout_seconds,
            "required_capabilities": list(self.required_capabilities),
            "limitations": list(self.limitations),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BenchmarkProtocol:
        return cls(
            id=payload["id"],
            version=payload["version"],
            task=payload["task"],
            description=payload.get("description", ""),
            metrics=tuple(MetricSpec.from_dict(item) for item in payload.get("metrics", [])),
            repetitions=int(payload.get("repetitions", 1)),
            seed=int(payload.get("seed", 0)),
            split=payload.get("split", "test"),
            prompt_template_version=payload.get("prompt_template_version"),
            timeout_seconds=payload.get("timeout_seconds"),
            required_capabilities=tuple(payload.get("required_capabilities", [])),
            limitations=tuple(payload.get("limitations", [])),
        )


# ---------------------------------------------------------------------- cases
@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """One evaluation case.

    ``inputs`` is passed to the model or adapter. ``target`` is available to the
    scorer. Both are data-only for reproducibility; do not put credentials here.
    """

    id: str
    inputs: Any
    target: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    weight: float = 1.0
    excluded: bool = False
    exclusion_reason: str = ""

    def __post_init__(self) -> None:
        _require_text(self.id, "case id")
        if self.weight <= 0:
            raise ValueError(f"case {self.id!r} weight must be positive")
        if self.excluded and not self.exclusion_reason:
            raise ValueError(f"case {self.id!r} is excluded without a reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "inputs": _jsonable(self.inputs),
            "target": _jsonable(self.target),
            "metadata": _jsonable(self.metadata),
            "tags": list(self.tags),
            "weight": float(self.weight),
            "excluded": self.excluded,
            "exclusion_reason": self.exclusion_reason,
        }


# ---------------------------------------------------------------------- suite
@dataclass(frozen=True, slots=True)
class BenchmarkSuite:
    """A versioned collection of cases evaluated under one protocol."""

    id: str
    version: str
    description: str
    task: str
    protocol: BenchmarkProtocol
    cases: tuple[BenchmarkCase, ...]
    dataset_id: str | None = None
    dataset_version: str | None = None
    dataset_hash: str | None = None
    license: str | None = None
    limitations: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.id, "suite id")
        _require_version(self.version, "suite version")
        _require_text(self.description, "suite description")
        _require_text(self.task, "suite task")
        if not isinstance(self.protocol, BenchmarkProtocol):
            raise TypeError("protocol must be a BenchmarkProtocol")
        if self.protocol.task != self.task:
            raise ValueError("suite task must match protocol task")
        if not self.cases:
            raise ValueError("a suite requires at least one case")
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
            raise ValueError(f"duplicate case ids: {duplicates}")
        if len({case.id for case in self.cases if not case.excluded}) == 0:
            raise ValueError("a suite requires at least one non-excluded case")
        self.validate()

    def validate(self) -> None:
        """Validate the suite before an expensive run."""

        if self.dataset_version is not None and self.dataset_id is None:
            raise ValueError("dataset_version requires dataset_id")
        if self.dataset_hash is not None and self.dataset_id is None:
            raise ValueError("dataset_hash requires dataset_id")
        if self.metadata is None or not isinstance(self.metadata, Mapping):
            raise ValueError("suite metadata must be a mapping")

    @property
    def hash(self) -> str:
        return _canonical_hash(
            {
                "suite": self.to_dict(),
                "protocol_hash": self.protocol.hash,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "description": self.description,
            "task": self.task,
            "protocol": self.protocol.to_dict(),
            "cases": [case.to_dict() for case in self.cases],
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "dataset_hash": self.dataset_hash,
            "license": self.license,
            "limitations": list(self.limitations),
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BenchmarkSuite:
        return cls(
            id=payload["id"],
            version=payload["version"],
            description=payload["description"],
            task=payload["task"],
            protocol=BenchmarkProtocol.from_dict(payload["protocol"]),
            cases=tuple(
                BenchmarkCase(
                    id=case["id"],
                    inputs=case.get("inputs"),
                    target=case.get("target"),
                    metadata=case.get("metadata", {}),
                    tags=tuple(case.get("tags", [])),
                    weight=float(case.get("weight", 1.0)),
                    excluded=bool(case.get("excluded", False)),
                    exclusion_reason=case.get("exclusion_reason", ""),
                )
                for case in payload.get("cases", [])
            ),
            dataset_id=payload.get("dataset_id"),
            dataset_version=payload.get("dataset_version"),
            dataset_hash=payload.get("dataset_hash"),
            license=payload.get("license"),
            limitations=tuple(payload.get("limitations", [])),
            metadata=payload.get("metadata", {}),
        )


# --------------------------------------------------------------------- scorer
def exact_match_scorer(case: BenchmarkCase, output: Any) -> dict[str, float]:
    """Score per-case exact match between output and target."""

    if case.target is None:
        raise ValueError(f"case {case.id!r} has no target for exact-match scoring")
    predicted = np.asarray(output).ravel()
    target = np.asarray(case.target).ravel()
    if predicted.shape != target.shape:
        raise ValueError(f"shape mismatch: output {predicted.shape} vs target {target.shape}")
    if predicted.size == 0:
        raise ValueError("cannot score an empty output")
    return {"exact_match": float(np.mean(predicted == target))}


def label_accuracy_scorer(case: BenchmarkCase, output: Any) -> dict[str, float]:
    """Alias kept for benchmark authors who prefer explicit naming."""

    return exact_match_scorer(case, output)


# --------------------------------------------------------------------- results
@dataclass(slots=True)
class CaseResult:
    case_id: str
    repetition: int
    metrics: dict[str, float]
    output: Any = None
    error: str | None = None
    excluded: bool = False
    exclusion_reason: str = ""
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None and not self.excluded

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "repetition": self.repetition,
            "metrics": {name: _jsonable(value) for name, value in self.metrics.items()},
            "output": _jsonable(self.output),
            "error": self.error,
            "excluded": self.excluded,
            "exclusion_reason": self.exclusion_reason,
            "duration_ms": float(self.duration_ms),
            "metadata": _jsonable(self.metadata),
            "ok": self.ok,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CaseResult:
        return cls(
            case_id=payload["case_id"],
            repetition=int(payload["repetition"]),
            metrics={
                name: (float(value) if value is not None else float("nan"))
                for name, value in payload.get("metrics", {}).items()
            },
            output=payload.get("output"),
            error=payload.get("error"),
            excluded=bool(payload.get("excluded", False)),
            exclusion_reason=payload.get("exclusion_reason", ""),
            duration_ms=float(payload.get("duration_ms", 0.0)),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class SuiteRun:
    """A concrete run of one suite against one model."""

    run_id: str
    suite: BenchmarkSuite
    model: dict[str, Any]
    adapter: str
    random_state: int
    repetitions: int
    case_results: list[CaseResult]
    aggregate: dict[str, dict[str, Any]]
    timing: dict[str, float]
    environment: dict[str, Any]
    adapter_info: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    notes: list[str] = field(default_factory=list)

    @property
    def protocol_hash(self) -> str:
        return self.suite.protocol.hash

    @property
    def suite_hash(self) -> str:
        return self.suite.hash

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "run_id": self.run_id,
            "suite": self.suite.to_dict(),
            "suite_id": self.suite.id,
            "suite_version": self.suite.version,
            "suite_hash": self.suite_hash,
            "protocol_hash": self.protocol_hash,
            "model": _jsonable(self.model),
            "adapter": self.adapter,
            "adapter_info": _jsonable(self.adapter_info),
            "random_state": int(self.random_state),
            "repetitions": int(self.repetitions),
            "created_at": self.created_at,
            "package_version": __version__,
            "environment": _jsonable(self.environment),
            "case_results": [result.to_dict() for result in self.case_results],
            "aggregate": _jsonable(self.aggregate),
            "timing": _jsonable(self.timing),
            "limitations": list(self.suite.limitations) + list(self.suite.protocol.limitations),
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)

    def to_markdown(self) -> str:
        primary = _primary_metric(self.suite.protocol)
        lines = [
            f"# SKALE benchmark run: {self.suite.id} v{self.suite.version}",
            "",
            "## Provenance",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Run ID | `{self.run_id}` |",
            f"| Suite | `{self.suite.id}` v{self.suite.version} |",
            f"| Suite hash | `{self.suite_hash[:16]}…` |",
            f"| Protocol hash | `{self.protocol_hash[:16]}…` |",
            f"| Model | `{self.model.get('type')}` |",
            f"| Adapter | `{self.adapter}` |",
            f"| Adapter capabilities | "
            f"{', '.join(self.adapter_info.get('capabilities', [])) or 'unspecified'} |",
            f"| SKALE version | {__version__} |",
            f"| Repetitions | {self.repetitions} |",
            f"| Random state | {self.random_state} |",
            f"| Created | {self.created_at} |",
        ]
        if self.suite.dataset_id:
            lines.append(
                f"| Dataset | `{self.suite.dataset_id}` "
                f"v{self.suite.dataset_version or 'unversioned'} |"
            )
        lines += [
            "",
            "## Aggregate metrics",
            "",
            "| Metric | Mean | Std | Min | Max | N |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in _ordered_metrics(self.suite.protocol, self.aggregate):
            entry = self.aggregate[name]
            direction = " (higher is better)" if entry.get("direction") == "higher" else ""
            lines.append(
                f"| {name}{direction} | {_fmt(entry.get('mean'))} | {_fmt(entry.get('std'))} | "
                f"{_fmt(entry.get('min'))} | {_fmt(entry.get('max'))} | {entry.get('n', 0)} |"
            )
        total = len(self.case_results)
        failed = sum(1 for result in self.case_results if result.error)
        excluded = sum(1 for result in self.case_results if result.excluded)
        lines += [
            "",
            "## Coverage",
            "",
            f"- Case executions: {total}",
            f"- Failed executions: {failed}",
            f"- Excluded cases: {excluded}",
            f"- Primary metric: `{primary.name}` ({primary.direction} is better)",
            "",
        ]
        failures = [result for result in self.case_results if result.error]
        if failures:
            lines += ["## Failures", ""]
            for result in failures[:20]:
                lines.append(f"- `{result.case_id}` (rep {result.repetition}): {result.error}")
            if len(failures) > 20:
                lines.append(f"- … {len(failures) - 20} more")
            lines.append("")
        limitations = list(self.suite.limitations) + list(self.suite.protocol.limitations)
        if limitations:
            lines += ["## Known limitations", ""]
            lines += [f"- {item}" for item in limitations]
            lines.append("")
        lines += [
            "## Interpretation",
            "",
            "- These are observed results under the recorded protocol, not a certification.",
            "- Per-case outputs and scores are preserved for inspection.",
            "- A single metric does not establish general capability, safety or alignment.",
            "",
        ]
        return "\n".join(lines)

    def save(self, directory: str | Path) -> Path:
        """Write a data-only run directory with a checksum manifest."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        manifest = self.to_dict()
        manifest["case_results_file"] = "cases.jsonl"
        manifest.pop("case_results")
        (path / "manifest.json").write_text(
            json.dumps(_jsonable(manifest), indent=2, sort_keys=True, allow_nan=False)
        )
        with (path / "cases.jsonl").open("w") as handle:
            for result in self.case_results:
                handle.write(json.dumps(result.to_dict(), sort_keys=True, allow_nan=False) + "\n")
        checksums = {
            "algorithm": "sha256",
            "files": {
                "manifest.json": _sha256_file(path / "manifest.json"),
                "cases.jsonl": _sha256_file(path / "cases.jsonl"),
            },
        }
        (path / "checksums.json").write_text(json.dumps(checksums, indent=2, sort_keys=True))
        return path


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _primary_metric(protocol: BenchmarkProtocol) -> MetricSpec:
    if protocol.metrics:
        return protocol.metrics[0]
    return MetricSpec(name="exact_match", direction="higher", input_kind="label")


def _ordered_metrics(
    protocol: BenchmarkProtocol, aggregate: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    declared = [metric.name for metric in protocol.metrics if metric.name in aggregate]
    extras = sorted(name for name in aggregate if name not in declared and not name.startswith("_"))
    return declared + extras


def _aggregate(
    protocol: BenchmarkProtocol, results: Sequence[CaseResult]
) -> dict[str, dict[str, Any]]:
    names: list[str] = [metric.name for metric in protocol.metrics]
    for result in results:
        for name in result.metrics:
            if name not in names:
                names.append(name)
    directions = {metric.name: metric.direction for metric in protocol.metrics}
    aggregate: dict[str, dict[str, Any]] = {}
    for name in names:
        values = [
            float(result.metrics[name])
            for result in results
            if result.ok and name in result.metrics and np.isfinite(result.metrics[name])
        ]
        array = np.asarray(values, dtype=float)
        aggregate[name] = {
            "mean": float(np.mean(array)) if array.size else None,
            "std": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
            "min": float(np.min(array)) if array.size else None,
            "max": float(np.max(array)) if array.size else None,
            "n": int(array.size),
            "direction": directions.get(name, "higher"),
        }
    successful = sum(1 for result in results if result.ok)
    aggregate["_coverage"] = {
        "executions": len(results),
        "successful": successful,
        "failed": sum(1 for result in results if result.error),
        "excluded": sum(1 for result in results if result.excluded),
    }
    return aggregate


# ---------------------------------------------------------------------- runner
def _capability_values(values: Any) -> set[str]:
    names: set[str] = set()
    for value in values or ():
        if hasattr(value, "value"):
            names.add(str(value.value))
        else:
            names.add(str(value))
    return names


def _available_capabilities(adapter: Any, model: Any) -> set[str]:
    if adapter is not None:
        if hasattr(adapter, "capabilities_for"):
            try:
                return _capability_values(adapter.capabilities_for(model))
            except Exception:  # intentional: user adapter.capabilities_for probe failure
                return set()
        if hasattr(adapter, "capabilities"):
            return _capability_values(adapter.capabilities)
    names: set[str] = set()
    if hasattr(model, "predict"):
        names.add("predict")
    if hasattr(model, "predict_proba"):
        names.add("predict_proba")
    if hasattr(model, "decision_function"):
        names.add("decision_function")
    if hasattr(model, "generate"):
        names.add("generate")
    return names


def _adapter_info(adapter: Any, available: set[str]) -> dict[str, Any]:
    if adapter is not None and hasattr(adapter, "identity"):
        try:
            info = dict(adapter.identity())
        except Exception as exc:  # intentional: user adapter.identity() probe failure
            info = {
                "name": _adapter_name(adapter),
                "type": _adapter_name(adapter),
                "identity_error": f"{type(exc).__name__}: {exc}",
            }
    else:
        info = {"name": _adapter_name(adapter), "type": _adapter_name(adapter)}
    info["capabilities"] = sorted(available)
    return _jsonable(info)


def _environment() -> dict[str, Any]:
    import scipy

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _adapter_name(adapter: Any) -> str:
    target = adapter
    if target is None:
        return "default"
    if hasattr(target, "__qualname__"):
        return f"{getattr(target, '__module__', '')}.{target.__qualname__}".lstrip(".")
    return f"{type(target).__module__}.{type(target).__qualname__}"


def _invoke(adapter: Any, model: Any, case: BenchmarkCase, repetition: int, seed: int) -> Any:
    if adapter is not None:
        if hasattr(adapter, "run_case"):
            return adapter.run_case(model, case, repetition=repetition, seed=seed)
        if hasattr(adapter, "predict"):
            return adapter.predict(model, case)
        if callable(adapter):
            return adapter(model, case)
        raise TypeError("adapter must be callable or expose run_case/predict")
    if hasattr(model, "predict"):
        return model.predict(case.inputs)
    if callable(model):
        return model(case.inputs)
    raise TypeError("model must expose predict() or be callable")


def _check_metrics(protocol: BenchmarkProtocol, case: BenchmarkCase, metrics: Mapping[str, Any]):
    if not isinstance(metrics, Mapping):
        raise TypeError("scorer must return a mapping of metric name to value")
    numeric: dict[str, float] = {}
    for name, value in metrics.items():
        try:
            numeric[str(name)] = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metric {name!r} is not numeric") from exc
    required = [metric.name for metric in protocol.metrics]
    missing = [name for name in required if name not in numeric]
    if missing:
        raise ValueError(f"scorer did not return declared metrics {missing} for case {case.id!r}")
    return numeric


def run_suite(
    suite: BenchmarkSuite,
    model: Any,
    *,
    adapter: Any = None,
    scorer: Callable[[BenchmarkCase, Any], Mapping[str, float]] | None = None,
    repetitions: int | None = None,
    random_state: int | None = None,
    model_id: str | None = None,
    capture_output: bool = True,
    raise_on_error: bool = False,
) -> SuiteRun:
    """Run a validated suite against a model and return per-case evidence.

    ``adapter`` lets different model families expose a common invocation path.
    A full adapter registry is a later release; this release supports
    ``adapter.run_case(model, case, repetition=..., seed=...)``,
    ``adapter.predict(model, case)`` and plain callables.
    """

    suite.validate()
    reps = suite.protocol.repetitions if repetitions is None else int(repetitions)
    if reps < 1:
        raise ValueError("repetitions must be >= 1")
    seed = suite.protocol.seed if random_state is None else int(random_state)
    if seed < 0:
        raise ValueError("random_state must be >= 0")
    scorer = scorer or exact_match_scorer
    if not callable(scorer):
        raise TypeError("scorer must be callable")
    available = _available_capabilities(adapter, model)
    required = _capability_values(suite.protocol.required_capabilities)
    missing = sorted(required - available)
    if missing:
        raise CapabilityError(
            f"suite {suite.id!r} requires capabilities {missing}, "
            f"but the adapter provides {sorted(available)}"
        )
    descriptor = describe_model(model)
    descriptor["capabilities"] = sorted(available)
    if hasattr(adapter, "describe"):
        try:
            descriptor["adapter_descriptor"] = adapter.describe(model).to_dict()
        except Exception as exc:  # intentional: user adapter.describe failure
            descriptor["adapter_descriptor_error"] = f"{type(exc).__name__}: {exc}"
    if model_id is not None:
        descriptor["id"] = model_id
    started = time.perf_counter()
    results: list[CaseResult] = []
    for repetition in range(reps):
        repetition_seed = seed + repetition
        for case in suite.cases:
            if case.excluded:
                results.append(
                    CaseResult(
                        case_id=case.id,
                        repetition=repetition,
                        metrics={},
                        excluded=True,
                        exclusion_reason=case.exclusion_reason,
                        metadata=_jsonable(case.metadata),
                    )
                )
                continue
            case_started = time.perf_counter()
            try:
                output = _invoke(adapter, model, case, repetition, repetition_seed)
                metrics = _check_metrics(suite.protocol, case, scorer(case, output))
                result = CaseResult(
                    case_id=case.id,
                    repetition=repetition,
                    metrics=metrics,
                    output=_jsonable(output) if capture_output else None,
                    duration_ms=(time.perf_counter() - case_started) * 1000.0,
                    metadata=_jsonable(case.metadata),
                )
            except Exception as exc:
                if raise_on_error:
                    raise
                result = CaseResult(
                    case_id=case.id,
                    repetition=repetition,
                    metrics={},
                    error=f"{type(exc).__name__}: {exc}",
                    duration_ms=(time.perf_counter() - case_started) * 1000.0,
                    metadata=_jsonable(case.metadata),
                )
            results.append(result)
    elapsed = time.perf_counter() - started
    aggregate = _aggregate(suite.protocol, results)
    timing = {
        "total_seconds": float(elapsed),
        "mean_case_ms": float(np.mean([result.duration_ms for result in results]))
        if results
        else 0.0,
    }
    return SuiteRun(
        run_id=f"run_{uuid.uuid4().hex[:12]}",
        suite=suite,
        model=descriptor,
        adapter=_adapter_name(adapter),
        random_state=seed,
        repetitions=reps,
        case_results=results,
        aggregate=aggregate,
        timing=timing,
        environment=_environment(),
        adapter_info=_adapter_info(adapter, available),
    )


def load_run(directory: str | Path, verify_checksums: bool = True) -> SuiteRun:
    """Load a saved run directory and optionally verify file checksums."""

    path = Path(directory)
    manifest_path = path / "manifest.json"
    cases_path = path / "cases.jsonl"
    checksums_path = path / "checksums.json"
    for required in (manifest_path, cases_path, checksums_path):
        if not required.exists():
            raise ExperimentError(f"run artifact missing: {required.name}")
    if verify_checksums:
        checksums = json.loads(checksums_path.read_text())
        if checksums.get("algorithm") != "sha256":
            raise ExperimentError("unsupported checksum algorithm")
        for name, digest in checksums.get("files", {}).items():
            artifact = path / name
            if not artifact.exists():
                raise ExperimentError(f"checksummed file missing: {name}")
            if _sha256_file(artifact) != digest:
                raise ExperimentError(f"checksum mismatch for {name}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1:
        raise ExperimentError(f"unsupported run schema: {manifest.get('schema_version')}")
    suite = BenchmarkSuite.from_dict(manifest["suite"])
    results = [
        CaseResult.from_dict(json.loads(line))
        for line in cases_path.read_text().splitlines()
        if line.strip()
    ]
    aggregate = _aggregate(suite.protocol, results)
    return SuiteRun(
        run_id=manifest["run_id"],
        suite=suite,
        model=dict(manifest.get("model", {})),
        adapter=manifest.get("adapter", "default"),
        random_state=int(manifest.get("random_state", 0)),
        repetitions=int(manifest.get("repetitions", 1)),
        case_results=results,
        aggregate=aggregate,
        timing=dict(manifest.get("timing", {})),
        environment=dict(manifest.get("environment", {})),
        adapter_info=dict(manifest.get("adapter_info", {})),
        created_at=manifest.get("created_at", ""),
        notes=list(manifest.get("notes", [])),
    )
