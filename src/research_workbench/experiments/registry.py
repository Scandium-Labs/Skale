"""Experiment registry: querying, comparison and ablation grids."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ..exceptions import ExperimentError
from .experiment import Experiment
from .tracker import ExperimentTracker

__all__ = ["ExperimentRegistry", "ablation_grid"]


def ablation_grid(parameters: dict[str, Iterable[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of configuration values.

    Example: ``{"dropout": [0.0, 0.2], "weight_decay": [0.0, 0.01]}`` produces
    four configurations.  One-factor-at-a-time studies are a subset of this and
    can be built by varying one key at a time.
    """

    keys = list(parameters)
    values = [list(parameters[key]) for key in keys]
    return [dict(zip(keys, combination, strict=True)) for combination in itertools.product(*values)]


class ExperimentRegistry(ExperimentTracker):
    def compare(
        self,
        experiment_ids: list[str],
        metrics: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compare recorded experiments on shared metrics.

        Returns a dictionary with per-experiment values plus mean/std across the
        selected experiments.  Missing metrics are reported as ``None`` rather
        than silently omitted.
        """

        experiments = [self.get(experiment_id) for experiment_id in experiment_ids]
        if not experiments:
            raise ExperimentError("no experiments to compare")
        metric_names = metrics or sorted(
            {name for experiment in experiments for name in experiment.metrics}
        )
        table: dict[str, dict[str, float | None]] = {}
        for experiment in experiments:
            table[experiment.id] = {name: experiment.metrics.get(name) for name in metric_names}
        aggregate: dict[str, dict[str, float | None]] = {}
        for name in metric_names:
            values = [
                experiment.metrics[name]
                for experiment in experiments
                if name in experiment.metrics and np.isfinite(experiment.metrics[name])
            ]
            aggregate[name] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0
                if values
                else None,
                "n": float(len(values)),
            }
        return {
            "experiment_ids": [experiment.id for experiment in experiments],
            "metrics": metric_names,
            "table": table,
            "aggregate": aggregate,
            "names": {experiment.id: experiment.name for experiment in experiments},
        }

    def compare_text(self, experiment_ids: list[str], metrics: list[str] | None = None) -> str:
        comparison = self.compare(experiment_ids, metrics)
        names = comparison["names"]
        metric_names = comparison["metrics"]
        header = f"{'experiment':<24}" + "".join(f"{name:>18}" for name in metric_names)
        lines = [header, "-" * len(header)]
        for experiment_id in comparison["experiment_ids"]:
            row = f"{names[experiment_id][:22]:<24}"
            for name in metric_names:
                value = comparison["table"][experiment_id][name]
                row += f"{value:>18.4f}" if value is not None else f"{'—':>18}"
            lines.append(row)
        return "\n".join(lines)

    def best(self, metric: str, mode: str = "max", name: str | None = None) -> Experiment:
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")
        candidates = [
            experiment
            for experiment in self.list(limit=1000, name=name)
            if metric in experiment.metrics
        ]
        if not candidates:
            raise ExperimentError(f"no experiment records metric {metric!r}")
        key = (
            (lambda experiment: experiment.metrics[metric])
            if mode == "max"
            else (lambda experiment: -experiment.metrics[metric])
        )
        return max(candidates, key=key)

    def summary_table(self, limit: int = 20) -> str:
        experiments = self.list(limit=limit)
        if not experiments:
            return "No experiments recorded."
        lines = [f"{'id':<18}{'name':<24}{'status':<12}{'seed':>6}  created"]
        lines.append("-" * 90)
        for experiment in experiments:
            lines.append(
                f"{experiment.id:<18}{experiment.name[:22]:<24}{experiment.status:<12}"
                f"{experiment.seed:>6}  {experiment.created_at}"
            )
        return "\n".join(lines)

    def run_ablation(
        self,
        base_config: dict[str, Any],
        parameters: dict[str, Iterable[Any]],
        run_fn: Callable[[str, dict[str, Any]], Experiment],
        name_prefix: str = "ablation",
    ) -> list[Experiment]:
        """Execute every configuration and log the resulting experiments."""

        configs = ablation_grid(parameters)
        experiments: list[Experiment] = []
        for index, override in enumerate(configs, start=1):
            config = {**base_config, **override}
            experiment = run_fn(f"{name_prefix}_{index:02d}", config)
            self.log(experiment)
            experiments.append(experiment)
        return experiments
