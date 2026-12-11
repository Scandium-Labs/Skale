"""Command-line interface for the research workbench."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from .. import __version__

app = typer.Typer(
    help="SKALE by Scandium Labs — AI benchmarking, evaluation and research.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"skale.ai {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version_flag: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the installed version and exit.",
    ),
) -> None:
    """SKALE command line."""


@app.command()
def version() -> None:
    """Print the installed version."""

    typer.echo(f"skale.ai {__version__}")


@app.command()
def doctor() -> None:
    """Check optional and required dependencies."""

    from ..config import environment_snapshot

    snapshot = environment_snapshot()
    for key in (
        "python",
        "platform",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "plotly",
        "sklearn",
        "torch",
    ):
        typer.echo(f"{key:<12} {snapshot.get(key)}")
    typer.echo(f"{'cuda':<12} {snapshot.get('cuda_available')}")


@app.command()
def explain(topic: str, level: str = "intro") -> None:
    """Explain a machine learning concept offline."""

    from ..assistant import ResearchAssistant, list_concepts

    assistant = ResearchAssistant(use_provider=False)
    text = assistant.explain_concept(topic, level=level)
    if topic not in list_concepts():
        typer.echo(text)
    else:
        typer.echo(text)


@app.command()
def diagnose(
    train: str = typer.Option(..., help="Comma-separated training losses or a CSV/TXT file path."),
    val: str = typer.Option("", help="Comma-separated validation losses or a CSV/TXT file path."),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Diagnose a pair of training/validation loss curves."""

    from ..diagnostics import ModelDiagnostics

    train_losses = _parse_series(train)
    val_losses = _parse_series(val) if val else []
    analysis = ModelDiagnostics().analyze(train_loss=train_losses, val_loss=val_losses)
    if json_output:
        typer.echo(json.dumps(analysis.to_dict(), indent=2, default=str))
    else:
        typer.echo(analysis.show())


@app.command()
def demo(
    output: Path = typer.Option(
        Path("outputs/demo"), help="Directory for report and experiment database."
    ),
    epochs: int = typer.Option(80, help="Training epochs."),
    seed: int = typer.Option(42, help="Random seed."),
) -> None:
    """Run a complete end-to-end demonstration on synthetic moons data."""

    from ..config import set_seed
    from ..data import StandardScaler, make_moons, stratified_split
    from ..diagnostics import ModelDiagnostics
    from ..evaluation import accuracy_score, roc_auc_score
    from ..experiments import Experiment, ExperimentRegistry, dataset_hash
    from ..math_engine import stable_sigmoid
    from ..neural_networks import Adam, BCEWithLogitsLoss, Dense, ReLU, Sequential
    from ..reporting import build_report
    from ..training import Trainer

    set_seed(seed)
    output.mkdir(parents=True, exist_ok=True)

    dataset = make_moons(n_samples=500, noise=0.2, seed=seed)
    train_plus_val, test_set = stratified_split(dataset, test_size=0.2, seed=seed)
    train_set, validation_set = stratified_split(train_plus_val, test_size=0.25, seed=seed)
    if train_set.y is None or validation_set.y is None or test_set.y is None:
        raise RuntimeError("demo requires classification targets")
    train_y = train_set.y
    validation_y = validation_set.y
    test_y = test_set.y
    scaler = StandardScaler().fit(train_set.X)
    train_X = scaler.transform(train_set.X)
    validation_X = scaler.transform(validation_set.X)
    test_X = scaler.transform(test_set.X)

    model = Sequential(
        [
            Dense(2, 16, seed=seed),
            ReLU(),
            Dense(16, 16, seed=seed + 1),
            ReLU(),
            Dense(16, 1, seed=seed + 2),
        ]
    )
    trainer = Trainer(
        model=model,
        optimizer=Adam(model.parameters(), learning_rate=0.01),
        loss=BCEWithLogitsLoss(),
        metrics={
            "accuracy": lambda y, p: accuracy_score(
                np.asarray(y).ravel(),
                (np.asarray(stable_sigmoid(p)).ravel() >= 0.5).astype(int),
            )
        },
        seed=seed,
    )
    history = trainer.fit(
        train_X,
        train_y.astype(float),
        validation_data=(validation_X, validation_y.astype(float)),
        epochs=epochs,
        batch_size=32,
        verbose=0,
    )

    probabilities = np.asarray(stable_sigmoid(model.predict(test_X))).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(test_y, predictions),
        "roc_auc": roc_auc_score(test_y, probabilities),
    }
    analysis = ModelDiagnostics().analyze(
        history,
        y_true=test_y,
        y_pred=predictions,
        y_prob=probabilities,
        train_X=train_X,
        test_X=validation_X,
        config={"model": "mlp", "epochs": epochs, "seed": seed},
    )

    experiment = Experiment.create(
        name="demo_mlp_moons",
        config={"model": "mlp", "layers": [2, 16, 16, 1], "epochs": epochs, "batch_size": 32},
        seed=seed,
        description="End-to-end demo: synthetic moons, MLP, evaluation, diagnostics.",
        dataset_name=dataset.name,
        dataset_hash=dataset_hash(dataset.X, dataset.y),
        model_summary=model.summary(input_shape=(None, 2)),
        metrics=metrics,
        history=history.to_dict(),
        diagnostics=analysis.to_dict(),
        notes=["Synthetic demonstration; metrics do not generalise."],
    )
    registry = ExperimentRegistry(output / "experiments.sqlite")
    registry.log(experiment)
    report = build_report(experiment, diagnostics=analysis)
    report_path = output / "report.html"
    report.save(report_path)

    typer.echo(history.summary())
    typer.echo("")
    typer.echo(f"test accuracy: {metrics['accuracy']:.4f}")
    typer.echo(f"test ROC AUC:  {metrics['roc_auc']:.4f}")
    typer.echo("")
    typer.echo(analysis.show())
    typer.echo("")
    typer.echo(f"experiment id: {experiment.id}")
    typer.echo(f"report:        {report_path}")


@app.command()
def benchmark(
    repetitions: int = typer.Option(3, help="Repetitions per model."),
    seed: int = typer.Option(42, help="Base seed."),
) -> None:
    """Benchmark closed-form and gradient-descent linear regression."""

    from ..benchmarking import Benchmark
    from ..config import set_seed
    from ..data import make_regression
    from ..models import LinearRegression

    set_seed(seed)
    dataset = make_regression(n_samples=300, n_features=3, noise=0.4, seed=seed)
    comparison = Benchmark(
        dataset=dataset,
        models=[
            ("ols-closed-form", lambda: LinearRegression(method="closed_form")),
            (
                "ols-gradient-descent",
                lambda: LinearRegression(method="gd", learning_rate=0.05, epochs=600),
            ),
        ],
        repetitions=repetitions,
        seed=seed,
    )
    results = comparison.run()
    typer.echo(results.compare())


def _parse_series(value: str) -> list[float]:
    path = Path(value)
    if path.exists():
        text = path.read_text(encoding="utf-8")
        tokens = text.replace(",", " ").split()
    else:
        tokens = value.replace(",", " ").split()
    try:
        return [float(token) for token in tokens]
    except ValueError as exc:
        raise typer.BadParameter(f"could not parse numbers from {value!r}") from exc


if __name__ == "__main__":  # pragma: no cover
    app()
