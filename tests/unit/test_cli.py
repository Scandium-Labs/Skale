"""CLI smoke tests using Typer's runner."""

from __future__ import annotations

from typer.testing import CliRunner

from research_workbench import __version__
from research_workbench.cli.main import app

runner = CliRunner()


def test_version_command():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_version_flag():
    for flag in ("--version", "-V"):
        result = runner.invoke(app, [flag])
        assert result.exit_code == 0
        assert __version__ in result.stdout
        assert "skale.ai" in result.stdout


def test_doctor_command():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "numpy" in result.stdout


def test_explain_command():
    result = runner.invoke(app, ["explain", "sigmoid"])
    assert result.exit_code == 0
    assert "Sigmoid" in result.stdout


def test_diagnose_command_text_and_json():
    text = runner.invoke(
        app,
        ["diagnose", "--train", "1.0,0.8,0.6,0.45,0.3,0.2", "--val", "1.05,0.9,0.8,0.85,1.0,1.2"],
    )
    assert text.exit_code == 0
    assert "Diagnostics" in text.stdout
    json_result = runner.invoke(
        app,
        [
            "diagnose",
            "--train",
            "1.0,0.8,0.6,0.45,0.3,0.2",
            "--val",
            "1.05,0.9,0.8,0.85,1.0,1.2",
            "--json",
        ],
    )
    assert json_result.exit_code == 0
    assert '"results"' in json_result.stdout


def test_diagnose_rejects_bad_numbers():
    result = runner.invoke(app, ["diagnose", "--train", "not,numbers"])
    assert result.exit_code != 0


def test_demo_command_success(tmp_path):
    out_dir = tmp_path / "demo_out"
    result = runner.invoke(app, ["demo", "--output", str(out_dir), "--epochs", "2", "--seed", "42"])
    assert result.exit_code == 0
    assert (out_dir / "report.html").exists()
    assert (out_dir / "experiments.sqlite").exists()
    assert "experiment id:" in result.stdout
    assert "report:" in result.stdout


def test_demo_command_invalid_options(tmp_path):
    bad_epochs = runner.invoke(app, ["demo", "--epochs", "notanint"])
    assert bad_epochs.exit_code != 0

    # Unwritable path: pass a file as output directory
    dummy_file = tmp_path / "file.txt"
    dummy_file.write_text("blocked", encoding="utf-8")
    blocked = runner.invoke(app, ["demo", "--output", str(dummy_file / "sub")])
    assert blocked.exit_code != 0


def test_benchmark_command_success():
    result = runner.invoke(app, ["benchmark", "--repetitions", "1", "--seed", "42"])
    assert result.exit_code == 0
    assert "ols-closed-form" in result.stdout


def test_benchmark_command_invalid_options():
    result = runner.invoke(app, ["benchmark", "--repetitions", "notanint"])
    assert result.exit_code != 0

