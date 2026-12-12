"""Keep release version strings and support claims synchronized."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_version_file() -> str:
    text = (ROOT / "src" / "research_workbench" / "_version.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not match:
        raise SystemExit("could not read __version__ from _version.py")
    return match.group(1)


def read_pyproject_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def read_readme_version() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"\*\*Current release:\s*([0-9]+\.[0-9]+\.[0-9]+)\.\*\*", text)
    if not match:
        raise SystemExit("could not read the current release from README.md")
    return match.group(1)


def read_citation_version() -> str:
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(r'^version:\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise SystemExit("could not read the version from CITATION.cff")
    return match.group(1)


def read_changelog_version() -> str:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        match = re.match(r"## ([0-9]+\.[0-9]+\.[0-9]+)\b", line)
        if match:
            return match.group(1)
    raise SystemExit("could not read the latest version from CHANGELOG.md")


def read_supported_minor() -> str:
    text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    match = re.search(r"\| ([0-9]+\.[0-9]+)\.x \| Yes \|", text)
    if not match:
        raise SystemExit("could not read the supported minor line from SECURITY.md")
    return match.group(1)


def main() -> int:
    versions = {
        "_version.py": read_version_file(),
        "pyproject.toml": read_pyproject_version(),
        "README.md": read_readme_version(),
        "CHANGELOG.md": read_changelog_version(),
        "CITATION.cff": read_citation_version(),
    }
    unique = set(versions.values())
    if len(unique) != 1:
        print("Version mismatch:")
        for source, version in versions.items():
            print(f"  {source}: {version}")
        return 1
    version = unique.pop()
    supported_minor = read_supported_minor()
    expected_minor = ".".join(version.split(".")[:2])
    if supported_minor != expected_minor:
        print(
            f"SECURITY.md supports {supported_minor}.x, but the current release is "
            f"{version} ({expected_minor}.x)"
        )
        return 1
    print(
        f"Version {version} is consistent across release files; SECURITY.md supports {supported_minor}.x."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
