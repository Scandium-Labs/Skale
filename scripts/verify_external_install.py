"""Prove that an external user can install and use the built wheel.

This script is intentionally independent of the source checkout at runtime:

1. build a wheel (unless ``--skip-build`` is given);
2. create a fresh virtual environment;
3. install only that wheel (plus its declared dependencies);
4. run a canonical workflow using documented public imports;
5. confirm optional packages were not imported.

Run:

    python scripts/verify_external_install.py
    python scripts/verify_external_install.py --skip-build --wheel dist/xxx.whl
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

WORKFLOW = r"""
import json
import sys

import numpy as np

import research_workbench
import skale
from research_workbench import environment_snapshot
from research_workbench.benchmarking import (
    Benchmark,
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    MetricSpec,
    run_suite,
)
from research_workbench.data import StandardScaler, make_moons, stratified_split
from research_workbench.diagnostics import ModelDiagnostics
from research_workbench.evaluation import ClassificationEvaluator, accuracy_score
from research_workbench.math_engine import stable_sigmoid
from research_workbench.models import LogisticRegression
from research_workbench.neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
from research_workbench.reporting import build_report
from research_workbench.experiments import Experiment, dataset_hash, split_manifest
from research_workbench.serialization import load_model, save_model
from research_workbench.training import Trainer

optional = ("matplotlib", "plotly", "streamlit", "sklearn", "torch", "openai")
loaded = sorted(name for name in optional if name in sys.modules)
assert not loaded, f"optional packages imported in core workflow: {loaded}"

seed = 7
dataset = make_moons(n_samples=240, noise=0.15, seed=seed)
train_part, test = stratified_split(dataset, test_size=0.25, seed=seed)
train, validation = stratified_split(train_part, test_size=0.25, seed=seed)

scaler = StandardScaler().fit(train.X)
train_X = scaler.transform(train.X)
validation_X = scaler.transform(validation.X)
test_X = scaler.transform(test.X)

model = Sequential([Dense(2, 12, seed=seed), ReLU(), Dense(12, 1, seed=seed + 1)])
trainer = Trainer(
    model,
    Adam(model.parameters(), 0.02),
    BCEWithLogitsLoss(),
    metrics={"accuracy": lambda y, p: accuracy_score(y.ravel(), (stable_sigmoid(p).ravel() >= 0.5).astype(int))},
    seed=seed,
)
history = trainer.fit(
    train_X,
    train.y.astype(float),
    validation_data=(validation_X, validation.y.astype(float)),
    epochs=20,
    batch_size=32,
)

probabilities = stable_sigmoid(model.predict(test_X).ravel())
evaluation = ClassificationEvaluator().evaluate(test.y, probabilities, split="test")
assert 0.0 <= evaluation["accuracy"] <= 1.0

analysis = ModelDiagnostics().analyze(
    history,
    y_true=validation.y,
    y_pred=(stable_sigmoid(model.predict(validation_X).ravel()) >= 0.5).astype(int),
    y_prob=stable_sigmoid(model.predict(validation_X).ravel()),
)

bench = Benchmark(
    dataset,
    models=[("logistic", LogisticRegression(learning_rate=0.3, epochs=200))],
    metrics={"accuracy": lambda y, p: accuracy_score(np.asarray(y).ravel(), np.asarray(p).ravel())},
    repetitions=1,
    seed=seed,
    measure_memory=False,
)
bench_results = bench.run()
assert bench_results.aggregate()

experiment = Experiment.create(
    name="external-install-smoke",
    config={"model": "mlp", "layers": [2, 12, 1]},
    seed=seed,
    dataset_name=dataset.name,
    dataset_hash=dataset_hash(dataset.X, dataset.y),
    metrics={"test_accuracy": float(evaluation["accuracy"])},
    split_manifest=split_manifest({"train": (train_X, train.y), "test": (test_X, test.y)}, seed),
    notes=["external-install verification"],
)
report = build_report(experiment, diagnostics=analysis)
assert report.to_markdown()
assert report.to_json()

archive = save_model(
    model,
    "external-model.rwmodel",
    metadata={"experiment": experiment.id},
    class_labels=[0, 1],
)
restored = load_model(archive)
assert np.allclose(model.predict(test_X), restored.predict(test_X))
assert restored.archive_metadata["experiment"] == experiment.id

logistic = LogisticRegression(learning_rate=0.3, epochs=200).fit(train_X, train.y)
suite_cases = tuple(
    BenchmarkCase(
        id=f"case-{index:03d}",
        inputs=test_X[index : index + 1],
        target=test.y[index : index + 1],
    )
    for index in range(5)
)
suite_protocol = BenchmarkProtocol(
    id="external-suite",
    version="1.0.0",
    task="binary_classification",
    metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
    repetitions=2,
    seed=seed,
    limitations=("External-install smoke suite; not a capability claim.",),
)
suite = BenchmarkSuite(
    id="external-install",
    version="1.0.0",
    description="External-install benchmark lifecycle smoke test.",
    task="binary_classification",
    protocol=suite_protocol,
    cases=suite_cases,
    dataset_id="make_moons",
    dataset_version="1.0.0",
    license="synthetic",
)
suite_run = run_suite(suite, logistic)
assert suite_run.aggregate["exact_match"]["n"] == 10
assert suite_run.suite_hash == suite.hash
assert suite_run.protocol_hash == suite_protocol.hash

snapshot = environment_snapshot()
print(json.dumps({
    "version": skale.__version__,
    "accuracy": float(evaluation["accuracy"]),
    "benchmark_models": sorted({run.model for run in bench_results.runs}),
    "archive_bytes": archive.stat().st_size,
    "suite_hash": suite_run.suite_hash[:16],
    "suite_executions": suite_run.aggregate["_coverage"]["executions"],
    "optional_imports": loaded,
    "python": sys.version.split()[0],
    "platform": snapshot.get("platform", "unknown"),
}, sort_keys=True))
"""


def build_wheel(outdir: Path) -> Path:
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(outdir)],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = sorted(outdir.glob("*.whl"))
    if not wheels:
        raise SystemExit("build produced no wheel")
    return wheels[-1]


def find_wheel(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"wheel not found: {path}")
        return path
    wheels = sorted(Path("dist").glob("*.whl"))
    if not wheels:
        raise SystemExit("no wheel in dist/; run python -m build first or omit --skip-build")
    return wheels[-1]


def run_in_venv(python: Path, wheel: Path, workdir: Path) -> dict:
    subprocess.run(
        [str(python), "-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", str(wheel)],
        check=True,
        capture_output=True,
        text=True,
    )
    import importlib.metadata

    version = importlib.metadata.version("skale.ai")
    check = subprocess.run(
        [str(python), "-c", "import skale; print(skale.__version__)"],
        check=True,
        capture_output=True,
        text=True,
    )
    runtime = check.stdout.strip()
    if runtime != version:
        raise SystemExit(f"runtime version {runtime} != metadata {version}")

    for executable in ("skale", "rw"):
        cli_path = python.parent / executable
        if not cli_path.exists():
            cli_path = python.parent / "Scripts" / f"{executable}.exe"
        cli = subprocess.run(
            [str(cli_path), "version"]
            if cli_path.exists()
            else [str(python), "-m", "research_workbench.cli.main", "version"],
            capture_output=True,
            text=True,
        )
        if cli.returncode != 0 or version not in cli.stdout:
            raise SystemExit(f"{executable} CLI version check failed: {cli.stdout} {cli.stderr}")

    script = workdir / "workflow.py"
    script.write_text(WORKFLOW)
    result = subprocess.run(
        [str(python), str(script)],
        capture_output=True,
        text=True,
        cwd=workdir,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"external workflow failed\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    payload = result.stdout.strip().splitlines()[-1]
    return {"version": version, "runtime": runtime, "workflow": payload}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true", help="use an existing wheel")
    parser.add_argument("--wheel", help="explicit wheel path")
    parser.add_argument("--keep", action="store_true", help="keep the temporary environment")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="skale-external-") as tmp:
        workdir = Path(tmp)
        if args.skip_build:
            wheel = find_wheel(args.wheel)
        else:
            wheel = build_wheel(workdir / "dist")
        print(f"wheel: {wheel}")
        venv_dir = workdir / "venv"
        venv.EnvBuilder(with_pip=True, clear=True).create(venv_dir)
        python = venv_dir / "bin" / "python"
        if not python.exists():  # pragma: no cover - Windows layout
            python = venv_dir / "Scripts" / "python.exe"
        summary = run_in_venv(python, wheel, workdir)
        print("metadata version:", summary["version"])
        print("runtime version: ", summary["runtime"])
        print("workflow:", summary["workflow"])
        if args.keep:
            print(f"environment kept: {venv_dir}")
        else:
            print("external install OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
