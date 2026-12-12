"""Public import contract and optional-dependency isolation.

The core package must import without Streamlit, Matplotlib, Plotly, an LLM SDK or
network access.  These tests run in subprocesses so the test suite's own imports
cannot mask a violation.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_isolated(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_core_import_works_with_optional_packages_blocked():
    code = """
import sys

BLOCKED = {"matplotlib", "plotly", "streamlit", "openai", "anthropic", "ollama"}

class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked optional package: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())

import research_workbench
from research_workbench import (
    data, diagnostics, evaluation, experiments, math_engine,
    models, neural_networks, reporting, training, visualization,
)
from research_workbench.neural_networks import Tensor

assert research_workbench.__version__
x = Tensor([2.0], requires_grad=True)
(x * x).sum().backward()
assert x.grad.tolist() == [4.0]
assert "matplotlib" not in sys.modules
assert "plotly" not in sys.modules
assert "streamlit" not in sys.modules
print("core import isolated OK")
"""
    result = run_isolated(code)
    assert result.returncode == 0, result.stderr
    assert "core import isolated OK" in result.stdout


def test_visualisation_raises_actionable_error_without_matplotlib():
    code = """
import sys

class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "matplotlib":
            raise ImportError("blocked")
        return None

sys.meta_path.insert(0, Blocker())
from research_workbench.visualization import plot_function
try:
    plot_function(lambda x: x * x)
except ImportError as exc:
    message = str(exc)
    assert "visualization" in message
    assert "matplotlib" in message.lower()
    print("actionable visualization error OK")
else:
    raise AssertionError("expected ImportError")
"""
    result = run_isolated(code)
    assert result.returncode == 0, result.stderr


def test_plotly_surface_raises_actionable_error_without_plotly():
    code = """
import sys

class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "plotly":
            raise ImportError("blocked")
        return None

sys.meta_path.insert(0, Blocker())
from research_workbench.visualization import plot_surface_3d
try:
    plot_surface_3d(lambda x, y: x + y)
except ImportError as exc:
    message = str(exc)
    assert "visualization" in message
    assert "plotly" in message.lower()
    print("actionable plotly error OK")
else:
    raise AssertionError("expected ImportError")
"""
    result = run_isolated(code)
    assert result.returncode == 0, result.stderr


def test_canonical_namespace_is_the_primary_contract():
    code = """
import skale
import research_workbench
from skale.data import make_moons
from skale.models import LogisticRegression
from skale.neural_networks import Tensor as SkaleTensor
from research_workbench.neural_networks import Tensor as LegacyTensor

assert skale.__version__ == research_workbench.__version__
assert SkaleTensor is LegacyTensor

dataset = make_moons(n_samples=100, seed=42)
model = LogisticRegression().fit(dataset.X, dataset.y)
assert model.predict(dataset.X).shape == dataset.y.shape
print("canonical namespace OK")
"""
    result = run_isolated(code)
    assert result.returncode == 0, result.stderr
    assert "canonical namespace OK" in result.stdout


def test_documented_modules_import():
    modules = [
        "skale",
        "skale.math_engine",
        "skale.data",
        "skale.models",
        "skale.neural_networks",
        "skale.training",
        "skale.evaluation",
        "skale.diagnostics",
        "skale.experiments",
        "skale.benchmarking",
        "skale.assistant",
        "skale.reporting",
        "research_workbench",
        "research_workbench.math_engine",
        "research_workbench.data",
        "research_workbench.models",
        "research_workbench.neural_networks",
        "research_workbench.training",
        "research_workbench.evaluation",
        "research_workbench.diagnostics",
        "research_workbench.experiments",
        "research_workbench.benchmarking",
        "research_workbench.assistant",
        "research_workbench.reporting",
    ]
    for name in modules:
        assert importlib.import_module(name) is not None


def test_core_metadata_excludes_optional_visual_dependencies():
    import importlib.metadata as metadata

    package = metadata.metadata("skale.ai")
    requirements = package.get_all("Requires-Dist") or []
    core = [requirement for requirement in requirements if "extra ==" not in requirement]
    joined = " ".join(core).lower()
    for forbidden in ("matplotlib", "plotly", "streamlit", "openai", "torch", "scikit-learn"):
        assert forbidden not in joined, f"{forbidden} must not be a core dependency"
    assert any("visualization" in requirement for requirement in requirements)
    assert any("dashboard" in requirement for requirement in requirements)


def test_optional_visualization_imports_lazily_in_process():
    result = run_isolated(
        "import sys; import research_workbench; "
        "print('matplotlib' in sys.modules, 'plotly' in sys.modules, "
        "'streamlit' in sys.modules)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False False"


def test_runtime_version_matches_distribution_metadata():
    import importlib.metadata as metadata

    import research_workbench

    package_version = metadata.version("skale.ai")
    assert research_workbench.__version__ == package_version


def test_optimization_spelling_alias():
    from research_workbench.math_engine.optimisation import gradient_descent as legacy
    from skale.math_engine.optimisation import gradient_descent as canonical
    from skale.math_engine.optimization import gradient_descent as alias

    assert alias is canonical
    assert legacy is canonical
