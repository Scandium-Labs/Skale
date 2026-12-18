"""Environment evidence should describe the running package, not the caller CWD."""

from __future__ import annotations

from pathlib import Path

import research_workbench.config as config


def test_git_commit_uses_package_checkout_not_caller_cwd(monkeypatch, tmp_path):
    calls = []

    class Result:
        returncode = 0
        stdout = "abc1234\n"

    def fake_run(*args, **kwargs):
        calls.append(kwargs)
        return Result()

    monkeypatch.setattr(config.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    snapshot = config.environment_snapshot()
    assert snapshot["git_commit"] == "abc1234"
    assert calls
    assert calls[-1]["cwd"] == Path(config.__file__).resolve().parents[2]
