"""SKALE primary namespace and 1.x compatibility shim."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import subprocess
import sys

import research_workbench
import skale


def test_skale_is_the_primary_namespace_with_matching_version():
    assert skale.__version__ == research_workbench.__version__
    assert skale.__version__ == metadata.version("skale.ai")


def test_top_level_objects_are_shared():
    assert skale.LogisticRegression is research_workbench.LogisticRegression
    assert skale.Sequential is research_workbench.Sequential
    assert skale.__all__ == research_workbench.__all__


def test_submodule_aliases_resolve_to_the_same_modules():
    assert importlib.import_module("skale.models") is research_workbench.models
    assert importlib.import_module("skale.benchmarking") is research_workbench.benchmarking
    assert importlib.import_module("skale.adapters") is research_workbench.adapters
    assert (
        importlib.import_module("skale.benchmarking.suite") is research_workbench.benchmarking.suite
    )


def test_from_skale_imports():
    from skale.adapters import PredictionAdapter
    from skale.benchmarking import BenchmarkSuite, run_suite
    from skale.models import LogisticRegression
    from skale.serialization import load_model, save_model

    assert PredictionAdapter is not None
    assert BenchmarkSuite is not None
    assert run_suite is not None
    assert LogisticRegression is not None
    assert save_model is not None and load_model is not None


def test_console_scripts_include_rw_and_skale():
    entry_points = metadata.distribution("skale.ai").entry_points
    names = {entry.name for entry in entry_points if entry.group == "console_scripts"}
    assert {"rw", "skale"} <= names


def test_importing_skale_does_not_load_optional_packages():
    code = """
import sys
import skale
optional = [
    name
    for name in ("matplotlib", "plotly", "streamlit", "sklearn", "torch", "openai")
    if name in sys.modules
]
print(optional)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_distribution_name_is_skale_ai():
    package = metadata.metadata("skale.ai")
    assert package["Name"].lower() in {"skale.ai", "skale-ai"}
