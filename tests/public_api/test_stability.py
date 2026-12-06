"""The 1.0 stable inventory must remain importable."""

from __future__ import annotations

import importlib

STABLE = {
    "research_workbench": ["__version__", "set_seed", "environment_snapshot"],
    "research_workbench.math_engine": ["Calculus", "gradient_descent", "stable_sigmoid"],
    "research_workbench.data": ["Dataset", "make_moons", "stratified_split", "StandardScaler"],
    "research_workbench.models": [
        "LinearRegression",
        "LogisticRegression",
        "KMeans",
        "PCA",
        "KNeighborsClassifier",
        "GaussianNB",
        "DecisionTreeClassifier",
        "RandomForestClassifier",
    ],
    "research_workbench.neural_networks": [
        "Tensor",
        "Parameter",
        "Module",
        "Sequential",
        "Dense",
        "Embedding",
        "Conv2D",
        "MaxPool2D",
        "MultiHeadAttention",
        "Adam",
        "BCEWithLogitsLoss",
    ],
    "research_workbench.training": [
        "Trainer",
        "History",
        "EarlyStopping",
        "EventStream",
        "RecordingPolicy",
        "SnapshotStore",
    ],
    "research_workbench.evaluation": [
        "EvaluationResult",
        "MetricRecord",
        "ClassificationEvaluator",
        "RegressionEvaluator",
        "ClusteringEvaluator",
    ],
    "research_workbench.diagnostics": ["ModelDiagnostics", "DiagnosticResult", "Rule"],
    "research_workbench.experiments": ["Experiment", "ExperimentRegistry", "split_manifest"],
    "research_workbench.benchmarking": ["Benchmark", "StatisticalComparison"],
    "research_workbench.reporting": ["build_report", "ExperimentReport"],
}


def test_stable_inventory_is_importable():
    for module_name, names in STABLE.items():
        module = importlib.import_module(module_name)
        for name in names:
            assert hasattr(module, name), f"{module_name}.{name} is missing"
