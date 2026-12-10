"""External-user installation test.

This test is opt-in because it builds a wheel and creates a virtual environment.

    SKALE_RUN_EXTERNAL_INSTALL=1 python -m pytest tests/integration/test_external_install.py -q

It proves the built distribution — not the source checkout — can be installed
and used through documented public imports.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.environ.get("SKALE_RUN_EXTERNAL_INSTALL") != "1",
    reason="set SKALE_RUN_EXTERNAL_INSTALL=1 to build a wheel and install it in a fresh venv",
)
def test_external_install(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_external_install.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "external install OK" in result.stdout
