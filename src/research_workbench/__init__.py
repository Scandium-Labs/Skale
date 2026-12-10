"""AI Research and Experimentation Workbench.

A transparent, from-scratch environment for learning, implementing,
visualising, evaluating and diagnosing machine learning models.

Quick start::

    from research_workbench.data import make_moons, stratified_split
    from research_workbench.models import LogisticRegression
    from research_workbench.evaluation import accuracy_score
    from research_workbench.diagnostics import diagnose

    data = make_moons(n_samples=300, noise=0.15, seed=7)
    train, test = stratified_split(data, seed=7)
    model = LogisticRegression(learning_rate=0.3, epochs=500).fit(train.X, train.y)
    print("accuracy:", accuracy_score(test.y, model.predict(test.X)))
"""

from __future__ import annotations

# Import the stable public surface lazily-adjacent modules.  These imports are
# intentionally explicit: they are the API contract.
from . import (
    adapters,
    assistant,
    benchmarking,
    data,
    diagnostics,
    evaluation,
    experiments,
    interpretability,
    math_engine,
    neural_networks,
    reporting,
    rl,
    serialization,
    training,
    visualization,
)
from ._version import __version__
from .assistant import ResearchAssistant
from .config import WorkbenchConfig, environment_snapshot, set_seed
from .diagnostics import ModelDiagnostics, diagnose
from .exceptions import (
    AdapterError,
    AssistantResponseError,
    CapabilityError,
    DataError,
    DiagnosticError,
    ExperimentError,
    NumericalError,
    ProviderError,
    ShapeError,
    WorkbenchError,
)
from .experiments import Experiment, ExperimentRegistry, ExperimentTracker
from .math_engine import Calculus, gradient_descent
from .models import PCA, KMeans, LinearRegression, LogisticRegression
from .neural_networks import Sequential, Tensor
from .reporting import ExperimentReport, build_report

__all__ = [
    "__version__",
    "WorkbenchConfig",
    "environment_snapshot",
    "set_seed",
    "AdapterError",
    "AssistantResponseError",
    "CapabilityError",
    "DataError",
    "DiagnosticError",
    "ExperimentError",
    "NumericalError",
    "ProviderError",
    "ShapeError",
    "WorkbenchError",
    "adapters",
    "assistant",
    "benchmarking",
    "data",
    "diagnostics",
    "evaluation",
    "experiments",
    "interpretability",
    "math_engine",
    "neural_networks",
    "reporting",
    "rl",
    "serialization",
    "training",
    "visualization",
    "ResearchAssistant",
    "ModelDiagnostics",
    "diagnose",
    "Experiment",
    "ExperimentRegistry",
    "ExperimentTracker",
    "Calculus",
    "gradient_descent",
    "KMeans",
    "LinearRegression",
    "LogisticRegression",
    "PCA",
    "Sequential",
    "Tensor",
    "ExperimentReport",
    "build_report",
]
