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
