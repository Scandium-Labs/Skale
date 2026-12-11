"""Secret scanner fallback tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "scan_secrets.py"


def run_scanner(directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_scanner_works_without_git(tmp_path):
    (tmp_path / "clean.txt").write_text("nothing to see here")
    result = run_scanner(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No obvious secrets" in result.stdout

    (tmp_path / "leak.txt").write_text("OPENAI_KEY=sk-" + "a" * 24)
    result = run_scanner(tmp_path)
    assert result.returncode == 1
    assert "OpenAI-style key" in result.stdout
