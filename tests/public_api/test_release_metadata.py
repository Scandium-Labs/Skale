"""Release metadata consistency checks.

These tests exist because the licence and version were previously declared in
several places that could drift apart: ``pyproject.toml``, the ``LICENSE`` file,
``_version.py``, the README and the product site. A mismatch between the grant
on PyPI and the grant on the website is a legal ambiguity, so it is pinned here
rather than left to review attention.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"
LICENSE = ROOT / "LICENSE"

EXPECTED_LICENSE = "Apache-2.0"


@pytest.fixture(scope="module")
def project() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def test_license_is_a_spdx_expression(project):
    # PEP 639: a plain SPDX string, not the deprecated {text = ...} table.
    assert project["license"] == EXPECTED_LICENSE
    assert isinstance(project["license"], str)
    assert project["license-files"] == ["LICENSE"]


def test_license_file_matches_declared_license():
    text = LICENSE.read_text(encoding="utf-8")
    assert "Apache License" in text
    assert "Version 2.0, January 2004" in text
    assert "MIT License" not in text


def test_no_deprecated_license_classifier(project):
    # PEP 639 deprecates License :: trove classifiers; the SPDX field replaces them.
    license_classifiers = [c for c in project["classifiers"] if c.startswith("License ::")]
    assert license_classifiers == []


def test_version_matches_runtime_and_metadata(project):
    from research_workbench._version import __version__ as runtime_version

    assert project["version"] == runtime_version


def test_version_matches_installed_distribution(project):
    import importlib.metadata as metadata

    assert metadata.version("skale.ai") == project["version"]


def test_project_urls_are_populated(project):
    urls = project["urls"]
    for key in ("Homepage", "Documentation", "Repository", "Changelog", "Bug Tracker"):
        assert urls.get(key), f"missing project URL: {key}"

    # PyPI derives docs_url from the Documentation key; a README anchor is not docs.
    docs_url = urls["Documentation"].rstrip("/")
    assert docs_url.startswith("https://")
    assert docs_url == "https://scandium-labs.github.io/Skale" or docs_url.endswith(
        ("skale-docs", "docs")
    )
