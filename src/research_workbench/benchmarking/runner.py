"""Fair benchmarking across models, seeds and metrics.

Protocol guarantees:

* every model sees the same split within a repetition;
* the split is fixed by default and can be resampled or k-fold per repetition;
* each repetition uses a recorded seed;
* training and inference are timed separately, without memory tracing;
* timing runs include an optional warm-up that is not reported;
* results report mean and standard deviation, never a single lucky run.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import time
import tracemalloc
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..config import environment_snapshot
from ..data.dataset import Dataset
from ..data.splitting import KFold, stratified_split, train_test_split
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
    n_train: int | None = None
    n_test: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "repetition": self.repetition,
            "seed": self.seed,
            "metrics": self.metrics,
            "train_seconds": self.train_seconds,
            "predict_seconds": self.predict_seconds,
            "peak_memory_mb": self.peak_memory_mb,
            "n_train": self.n_train,
            "n_test": self.n_test,
        }


@dataclass(slots=True)
class BenchmarkResults:
    runs: list[ModelRun]
    metric_names: list[str]
    dataset_name: str
    repetitions: int
    protocol: dict[str, Any] = field(default_factory=dict)

    def aggregate(self) -> dict[str, dict[str, dict[str, float]]]:
        raw: dict[str, dict[str, list[float]]] = {}
        for run in self.runs:
            model_summary = raw.setdefault(run.model, {})
            for name, value in run.metrics.items():
                model_summary.setdefault(name, []).append(value)
        summary: dict[str, dict[str, dict[str, float]]] = {}
        for model, model_summary in raw.items():
            summary[model] = {}
            for name, collected in model_summary.items():
                values = np.asarray(collected, dtype=float)
                summary[model][name] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "n": int(values.size),
                }
        return summary

    def timing(self) -> dict[str, dict[str, float]]:
        timing: dict[str, dict[str, list[float]]] = {}
        for run in self.runs:
            entry = timing.setdefault(
                run.model,
                {"train_seconds": [], "predict_seconds": [], "peak_memory_mb": []},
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
        family: str = "all",
        variance_correction: str = "auto",
        nan_policy: str = "raise",
        min_pairs: int = 5,
    ):
        """Paired comparisons against a baseline model.

        By default Holm correction covers the full metric x candidate family.
        """

        from .statistics import compare_models

        return compare_models(
            self,
            baseline_model=baseline_model,
            metrics=metrics,
            alpha=alpha,
            correction=correction,
            bootstrap_repetitions=bootstrap_repetitions,
            seed=seed,
            family=family,
            variance_correction=variance_correction,
            nan_policy=nan_policy,
            min_pairs=min_pairs,
        )

    def compare(self) -> str:
        """Plain-text comparison table: ``mean ± std`` per metric."""

        aggregate = self.aggregate()
        models = sorted(aggregate)
        if not models:
            return "No benchmark runs."
        lines = [f"Benchmark: {self.dataset_name} ({self.repetitions} repetitions)", ""]
        split_strategy = self.protocol.get("split_strategy", "fixed")
        lines.append(f"Split strategy: {split_strategy}")
        lines.append("")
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
        insensitive = sorted(
            model
            for model, flag in self.protocol.get("seed_sensitive", {}).items()
            if flag is False
        )
        if insensitive:
            lines.append("")
            lines.append(
                "Seed-insensitive models (identical predictions across repetitions): "
                + ", ".join(insensitive)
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
        from ..reporting.json import to_serialisable

        return to_serialisable(
            {
                "schema_version": 1,
                "dataset": self.dataset_name,
                "repetitions": self.repetitions,
                "protocol": self.protocol,
                "runs": [run.to_dict() for run in self.runs],
                "aggregate": self.aggregate(),
                "timing": self.timing_summary(),
            }
        )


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
        task: Literal["classification", "regression"] | None = None,
        split_strategy: str = "fixed",
        n_splits: int = 5,
        on_metric_error: str = "raise",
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
        if task not in {None, "classification", "regression"}:
            raise ValueError("task must be 'classification', 'regression' or None")
        if split_strategy not in {"fixed", "resample", "kfold"}:
            raise ValueError("split_strategy must be 'fixed', 'resample' or 'kfold'")
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if on_metric_error not in {"raise", "nan"}:
            raise ValueError("on_metric_error must be 'raise' or 'nan'")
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
        self.split_strategy = split_strategy
        self.n_splits = int(n_splits)
        self.on_metric_error = on_metric_error

        if task is None:
            is_classification = (
                np.unique(self.dataset.y).size <= 10
                and np.asarray(self.dataset.y).dtype.kind in "iub"
            )
            self.task = "classification" if is_classification else "regression"
            warnings.warn(
                f"task inferred as {self.task!r} from the target; pass task=... to "
                "make the benchmark protocol explicit.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            self.task = task

        if self.split_strategy == "fixed":
            self._fixed_split = self._make_split(self.seed)
        else:
            self._fixed_split = self._split_for(0)
        self.train_set, self.test_set = self._fixed_split

    def _make_split(self, seed: int) -> tuple[Dataset, Dataset]:
        if self.task == "classification":
            return stratified_split(self.dataset, self.test_size, seed)
        return train_test_split(self.dataset, self.test_size, seed)

    def _split_for(self, repetition: int) -> tuple[Dataset, Dataset]:
        if self.split_strategy == "fixed":
            return self._fixed_split
        if self.split_strategy == "resample":
            return self._make_split(self.seed + repetition)
        cycle, fold = divmod(repetition, self.n_splits)
        folds = list(
            KFold(
                n_splits=self.n_splits,
                shuffle=True,
                seed=self.seed + cycle,
            ).split(self.dataset)
        )
        return folds[fold]

    def run(self) -> BenchmarkResults:
        runs: list[ModelRun] = []
        prediction_digests: dict[str, set[str]] = {}
        for name, factory in self.models:
            if not self._supports_seed(factory):
                detail = (
                    " and the fixed split is reused, so repetitions may be identical"
                    if self.split_strategy == "fixed"
                    else ""
                )
                warnings.warn(
                    f"model {name!r} does not accept a seed; the benchmark seed is "
                    f"ignored for this model{detail}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            for repetition in range(self.repetitions):
                run_seed = self.seed + repetition
                train_set, test_set = self._split_for(repetition)
                for _ in range(self.warmup):
                    self._fit_once(factory, run_seed, train_set, test_set)
                model, train_seconds, predict_seconds = self._fit_once(
                    factory, run_seed, train_set, test_set
                )
                peak_mb = (
                    self._peak_memory_mb(factory, run_seed, train_set)
                    if self.measure_memory
                    else None
                )
                predictions = np.asarray(model.predict(test_set.X))
                prediction_digests.setdefault(name, set()).add(
                    hashlib.sha256(np.ascontiguousarray(predictions).tobytes()).hexdigest()
                )
                values: dict[str, float] = {}
                for metric_name, metric in self.metrics.items():
                    try:
                        values[metric_name] = float(metric(test_set.y, predictions))
                    except Exception as exc:
                        if self.on_metric_error == "raise":
                            raise
                        warnings.warn(
                            f"metric {metric_name} failed for {name}: {exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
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
                        n_train=train_set.n_samples,
                        n_test=test_set.n_samples,
                    )
                )
                if self.verbose:
                    metrics_text = ", ".join(f"{key}={value:.4f}" for key, value in values.items())
                    print(f"{name} rep {repetition + 1}/{self.repetitions}: {metrics_text}")
        seed_sensitive: dict[str, bool | None] = {}
        for name, digests in prediction_digests.items():
            if self.split_strategy != "fixed" or self.repetitions < 2:
                seed_sensitive[name] = None
            else:
                seed_sensitive[name] = len(digests) > 1
        return BenchmarkResults(
            runs=runs,
            metric_names=list(self.metrics),
            dataset_name=self.dataset.name,
            repetitions=self.repetitions,
            protocol={
                "test_size": self.test_size,
                "seed": self.seed,
                "warmup": self.warmup,
                "task": self.task,
                "split_strategy": self.split_strategy,
                "n_splits": self.n_splits if self.split_strategy == "kfold" else None,
                "n_train": self.train_set.n_samples,
                "n_test": self.test_set.n_samples,
                "same_split_for_all_models": True,
                "split_reused_across_repetitions": self.split_strategy == "fixed",
                "seed_sensitive": seed_sensitive,
                "train_dataset_hash": dataset_hash(self.train_set.X, self.train_set.y),
                "test_dataset_hash": dataset_hash(self.test_set.X, self.test_set.y),
                "environment": environment_snapshot(),
                "metric_definitions": {
                    name: getattr(metric, "__name__", repr(metric))
                    for name, metric in self.metrics.items()
                },
            },
        )

    def _fit_once(self, factory, seed: int, train_set=None, test_set=None):
        """Fit and predict without tracing, so timing measures the estimator only."""

        train = train_set if train_set is not None else self.train_set
        test = test_set if test_set is not None else self.test_set
        estimator = self._make_estimator(factory, seed)
        started = time.perf_counter()
        estimator.fit(train.X, train.y)
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        estimator.predict(test.X)
        predict_seconds = time.perf_counter() - started
        return estimator, train_seconds, predict_seconds

    def _peak_memory_mb(self, factory, seed: int, train_set=None) -> float:
        """Measure fit memory in a separate, untimed pass."""

        train = train_set if train_set is not None else self.train_set
        estimator = self._make_estimator(factory, seed)
        tracemalloc.start()
        try:
            estimator.fit(train.X, train.y)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak / (1024 * 1024)

    @staticmethod
    def _is_factory(factory) -> bool:
        """Classes and bare callables are model factories, not estimator instances."""

        return inspect.isclass(factory) or (callable(factory) and not hasattr(factory, "fit"))

    @classmethod
    def _supports_seed(cls, factory) -> bool:
        """Whether the model construction path consumes the benchmark seed."""

        if cls._is_factory(factory):
            try:
                parameters = inspect.signature(factory).parameters
            except (TypeError, ValueError):
                return False
            return "seed" in parameters
        return hasattr(factory, "seed")

    @classmethod
    def _make_estimator(cls, factory, seed: int):
        if cls._is_factory(factory):
            if cls._supports_seed(factory):
                return factory(seed=seed)
            return factory()
        estimator = copy.deepcopy(factory)
        if hasattr(estimator, "seed"):
            estimator.seed = seed
        return estimator
