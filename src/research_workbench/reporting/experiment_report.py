"""Combine an experiment, diagnostics and benchmarking into one report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..experiments.experiment import Experiment
from .html import render_experiment_html
from .json import render_json
from .markdown import render_experiment_markdown

__all__ = ["ExperimentReport", "build_report"]


@dataclass(slots=True)
class ExperimentReport:
    experiment: Experiment
    diagnostics: Any = None
    benchmark: Any = None
    notes: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        return render_experiment_markdown(self)

    def to_html(self) -> str:
        return render_experiment_html(self)

    def to_json(self) -> str:
        return render_json(self)

    def to_dict(self) -> dict:
        return {
            "experiment": self.experiment.to_dict(),
            "diagnostics": None if self.diagnostics is None else self.diagnostics.to_dict(),
            "benchmark": None if self.benchmark is None else self.benchmark.to_dict(),
            "notes": list(self.notes),
        }

    def save(self, path: str | Path, fmt: str | None = None) -> Path:
        path = Path(path)
        fmt = fmt or path.suffix.lstrip(".").lower() or "html"
        if fmt in {"md", "markdown"}:
            text = self.to_markdown()
        elif fmt == "html":
            text = self.to_html()
        elif fmt == "json":
            text = self.to_json()
        else:
            raise ValueError(f"unsupported report format {fmt!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def show(self) -> str:
        text = self.to_markdown()
        print(text)
        return text


def build_report(
    experiment: Experiment, diagnostics=None, benchmark=None, notes=None
) -> ExperimentReport:
    return ExperimentReport(
        experiment=experiment,
        diagnostics=diagnostics,
        benchmark=benchmark,
        notes=list(notes or []),
    )
