"""Fair benchmarking across models, seeds and metrics.

Protocol guarantees:

* one train/test split is created and reused by every model and repetition;
* each repetition uses a recorded seed;
* training and inference are timed separately;
* timing runs include an optional warm-up that is not reported;
* results report mean and standard deviation, never a single lucky run.
"""

from __future__ import annotations

import copy
import inspect
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import environment_snapshot
from ..data.dataset import Dataset
from ..data.splitting import stratified_split, train_test_split
from ..evaluation.classification import accuracy_score, f1_score
from ..evaluation.regression import mean_squared_error, r2_score
from ..experiments.reproducibility import dataset_hash

__all__ = ["Benchmark", "BenchmarkResults", "ModelRun", "default_metrics"]


@dataclass(slots=True)
class ModelRun:
    model: str
    repetition: int
    seed: int
    metrics: dict[str, float]
    train_seconds: float
    predict_seconds: float
    peak_memory_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "repetition": self.repetition,
            "seed": self.seed,
            "metrics": self.metrics,
            "train_seconds": self.train_seconds,
            "predict_seconds": self.predict_seconds,
            "peak_memory_mb": self.peak_memory_mb,
        }


@dataclass(slots=True)
class BenchmarkResults:
    runs: list[ModelRun]
    metric_names: list[str]
    dataset_name: str
    repetitions: int
    protocol: dict[str, Any] = field(default_factory=dict)

    def aggregate(self) -> dict[str, dict[str, dict[str, float]]]:
        summary: dict[str, dict[str, dict[str, float]]] = {}
        for run in self.runs:
            model_summary = summary.setdefault(run.model, {})
            for name, value in run.metrics.items():
                entry = model_summary.setdefault(name, {"values": []})
                entry["values"].append(value)
        for model_summary in summary.values():
            for entry in model_summary.values():
                values = np.asarray(entry.pop("values"), dtype=float)
                entry["mean"] = float(np.mean(values))
                entry["std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
                entry["min"] = float(np.min(values))
                entry["max"] = float(np.max(values))
                entry["n"] = int(values.size)
        return summary

    def timing(self) -> dict[str, dict[str, float]]:
        timing: dict[str, dict[str, float]] = {}
        for run in self.runs:
            entry = timing.setdefault(
                run.model, {"train_seconds": [], "predict_seconds": [], "peak_memory_mb": []}
            )
            entry["train_seconds"].append(run.train_seconds)
            entry["predict_seconds"].append(run.predict_seconds)
            if run.peak_memory_mb is not None:
                entry["peak_memory_mb"].append(run.peak_memory_mb)
        return {
            model: {
                key: float(np.mean(values)) if values else float("nan")
                for key, values in metrics.items()
            }
            for model, metrics in timing.items()
        }

    def timing_summary(self) -> dict[str, dict[str, float]]:
        """Distribution summaries for fitting and inference time (milliseconds)."""

        summary: dict[str, dict[str, float]] = {}
        for model in sorted({run.model for run in self.runs}):
            rows = [run for run in self.runs if run.model == model]
            train = np.array([run.train_seconds for run in rows], dtype=float) * 1000
            predict = np.array([run.predict_seconds for run in rows], dtype=float) * 1000
            memory = np.array(
                [run.peak_memory_mb for run in rows if run.peak_memory_mb is not None],
                dtype=float,
            )
            summary[model] = {
                "train_mean_ms": float(np.mean(train)),
                "train_median_ms": float(np.median(train)),
                "train_p95_ms": float(np.quantile(train, 0.95)),
                "predict_mean_ms": float(np.mean(predict)),
                "predict_median_ms": float(np.median(predict)),
                "predict_p95_ms": float(np.quantile(predict, 0.95)),
                "peak_memory_mb": float(np.mean(memory)) if memory.size else float("nan"),
                "n_runs": float(len(rows)),
            }
        return summary

    def statistical_compare(
        self,
        baseline_model: str,
        metrics: list[str] | None = None,
        alpha: float = 0.05,
        correction: str = "holm",
        bootstrap_repetitions: int = 5000,
        seed: int | None = 0,
    ):
        """Paired comparisons against a baseline model, corrected per metric."""

        from .statistics import compare_models

        return compare_models(
            self,
            baseline_model=baseline_model,
            metrics=metrics,
            alpha=alpha,
            correction=correction,
            bootstrap_repetitions=bootstrap_repetitions,
            seed=seed,
        )

    def compare(self) -> str:
        """Plain-text comparison table: ``mean ± std`` per metric."""

        aggregate = self.aggregate()
        models = sorted(aggregate)
        if not models:
            return "No benchmark runs."
        lines = [f"Benchmark: {self.dataset_name} ({self.repetitions} repetitions)", ""]
        header = f"{'model':<22}" + "".join(f"{name:>20}" for name in self.metric_names)
        lines.extend([header, "-" * len(header)])
        for model in models:
            row = f"{model:<22}"
            for name in self.metric_names:
                entry = aggregate[model].get(name, {})
                row += f"{entry.get('mean', float('nan')):>12.4f} ± {entry.get('std', 0.0):<5.3f}"
            lines.append(row)
        lines.append("")
        timing = self.timing_summary()
        for model in models:
            values = timing[model]
            memory_text = (
                f"{values['peak_memory_mb']:.1f} MB"
                if np.isfinite(values["peak_memory_mb"])
                else "not measured"
            )
            lines.append(
                f"  {model}: train median {values['train_median_ms']:.1f} ms "
                f"(p95 {values['train_p95_ms']:.1f}), "
                f"predict median {values['predict_median_ms']:.2f} ms "
                f"(p95 {values['predict_p95_ms']:.2f}), peak {memory_text}"
            )
        return "\n".join(lines)

    def plot(self):
        import matplotlib.pyplot as plt

        aggregate = self.aggregate()
        models = sorted(aggregate)
        metrics = [name for name in self.metric_names if all(name in aggregate[m] for m in models)]
        fig, axes = plt.subplots(
            1, max(1, len(metrics)), figsize=(4.2 * max(1, len(metrics)), 3.8), squeeze=False
        )
        for axis, metric in zip(axes.ravel(), metrics, strict=False):
            means = [aggregate[model][metric]["mean"] for model in models]
            stds = [aggregate[model][metric]["std"] for model in models]
            axis.bar(models, means, yerr=stds, capsize=5, color="#1f4e94", alpha=0.85)
            axis.set_title(metric)
            axis.tick_params(axis="x", rotation=30)
            axis.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        return fig

    def report(
        self,
        path: str | Path = "benchmark_report.html",
        fmt: str | None = None,
        baseline_model: str | None = None,
        metrics: list[str] | None = None,
        alpha: float = 0.05,
    ) -> Path:
        from .reports import render_html, render_markdown

        statistical = (
            self.statistical_compare(baseline_model, metrics=metrics, alpha=alpha)
            if baseline_model is not None
            else None
        )
        path = Path(path)
        fmt = fmt or path.suffix.lstrip(".").lower() or "html"
        if fmt in {"md", "markdown"}:
            text = render_markdown(self, statistical=statistical)
        elif fmt == "html":
            text = render_html(self, statistical=statistical)
        else:
            raise ValueError(f"unsupported report format {fmt!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "dataset": self.dataset_name,
            "repetitions": self.repetitions,
            "protocol": self.protocol,
            "runs": [run.to_dict() for run in self.runs],
            "aggregate": self.aggregate(),
            "timing": self.timing_summary(),
        }


def default_metrics(y: np.ndarray) -> dict[str, Callable]:
    values = np.asarray(y)
    unique = np.unique(values)
    if values.dtype.kind in "iu" or unique.size <= 10:
        return {
            "accuracy": accuracy_score,
            "macro_f1": lambda a, b: f1_score(a, b, average="macro"),
        }
    return {
        "rmse": lambda a, b: float(np.sqrt(mean_squared_error(a, b))),
        "r2": r2_score,
    }


class Benchmark:
    """Run a model comparison with a controlled protocol."""

    def __init__(
        self,
        dataset: Dataset | tuple[np.ndarray, np.ndarray],
        models: list[tuple[str, Any]],
        metrics: dict[str, Callable] | None = None,
        repetitions: int = 5,
        test_size: float = 0.2,
        seed: int = 42,
        warmup: int = 1,
        measure_memory: bool = True,
        verbose: bool = False,
    ) -> None:
        if repetitions < 1:
            raise ValueError("repetitions must be >= 1")
        if isinstance(dataset, Dataset):
            self.dataset = dataset
        else:
            X, y = dataset
            self.dataset = Dataset(np.asarray(X, dtype=float), np.asarray(y), name="array-dataset")
        if self.dataset.y is None:
            raise ValueError("benchmarking requires a target y")
        self.models = list(models)
        if not self.models:
            raise ValueError("provide at least one model")
        self.metrics = metrics or default_metrics(self.dataset.y)
        self.repetitions = int(repetitions)
        self.test_size = float(test_size)
        self.seed = int(seed)
        self.warmup = int(warmup)
        self.measure_memory = bool(measure_memory)
        self.verbose = verbose

        is_classification = (
            np.unique(self.dataset.y).size <= 10 and np.asarray(self.dataset.y).dtype.kind in "iub"
        )
        if is_classification:
            self.train_set, self.test_set = stratified_split(self.dataset, self.test_size, seed)
        else:
            self.train_set, self.test_set = train_test_split(self.dataset, self.test_size, seed)

    def run(self) -> BenchmarkResults:
        runs: list[ModelRun] = []
        for name, factory in self.models:
            for repetition in range(self.repetitions):
                run_seed = self.seed + repetition
                for _ in range(self.warmup):
                    self._fit_once(factory, run_seed)
                result = self._fit_once(factory, run_seed)
                model, train_seconds, predict_seconds, peak_mb = result
                predictions = np.asarray(model.predict(self.test_set.X))
                values: dict[str, float] = {}
                for metric_name, metric in self.metrics.items():
                    try:
                        values[metric_name] = float(metric(self.test_set.y, predictions))
                    except Exception as exc:
                        values[metric_name] = float("nan")
                        if self.verbose:
                            print(f"metric {metric_name} failed for {name}: {exc}")
                runs.append(
                    ModelRun(
                        model=name,
                        repetition=repetition,
                        seed=run_seed,
                        metrics=values,
                        train_seconds=train_seconds,
                        predict_seconds=predict_seconds,
                        peak_memory_mb=peak_mb,
                    )
                )
                if self.verbose:
                    metrics_text = ", ".join(f"{key}={value:.4f}" for key, value in values.items())
                    print(f"{name} rep {repetition + 1}/{self.repetitions}: {metrics_text}")
        return BenchmarkResults(
            runs=runs,
            metric_names=list(self.metrics),
            dataset_name=self.dataset.name,
            repetitions=self.repetitions,
            protocol={
                "test_size": self.test_size,
                "seed": self.seed,
                "warmup": self.warmup,
                "n_train": self.train_set.n_samples,
                "n_test": self.test_set.n_samples,
                "same_split_for_all_models": True,
                "train_dataset_hash": dataset_hash(self.train_set.X, self.train_set.y),
                "test_dataset_hash": dataset_hash(self.test_set.X, self.test_set.y),
                "environment": environment_snapshot(),
                "metric_definitions": {
                    name: getattr(metric, "__name__", repr(metric))
                    for name, metric in self.metrics.items()
                },
            },
        )

    def _fit_once(self, factory, seed: int):
        estimator = self._make_estimator(factory, seed)
        peak_mb: float | None = None
        if self.measure_memory:
            tracemalloc.start()
        started = time.perf_counter()
        estimator.fit(self.train_set.X, self.train_set.y)
        train_seconds = time.perf_counter() - started
        if self.measure_memory:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak / (1024 * 1024)
        started = time.perf_counter()
        estimator.predict(self.test_set.X)
        predict_seconds = time.perf_counter() - started
        return estimator, train_seconds, predict_seconds, peak_mb

    @staticmethod
    def _make_estimator(factory, seed: int):
        if callable(factory) and not hasattr(factory, "fit"):
            try:
                parameters = inspect.signature(factory).parameters
            except (TypeError, ValueError):
                parameters = {}
            if "seed" in parameters:
                return factory(seed=seed)
            return factory()
        estimator = copy.deepcopy(factory)
        if hasattr(estimator, "seed"):
            estimator.seed = seed
        return estimator
