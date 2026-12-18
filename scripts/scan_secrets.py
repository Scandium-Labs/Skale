"""Fail if obvious credentials appear in tracked files.

This is a heuristic guard, not a substitute for a dedicated secret scanner.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

PATTERNS = {
    "OpenAI-style key": re.compile(r"sk-[A-Za-z0-9]{20,}"),
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "Private key block": re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "Cloudflare token": re.compile(
        r"(?i)cloudflare[_-]?api[_-]?token\s*=\s*['\"]?[A-Za-z0-9_-]{20,}"
    ),
    "Generic bearer": re.compile(r"(?i)authorization\s*:\s*bearer\s+[A-Za-z0-9._-]{20,}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
    "Slack token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "Google API key": re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    "Stripe secret key": re.compile(r"sk_live_[0-9a-zA-Z]{24,}"),
    "JSON Web Token": re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
}


_EXCLUDED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "build",
    "dist",
    "site",
    "node_modules",
    "htmlcov",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".hypothesis",
}
_SKIPPED_SUFFIXES = {
    ".png",
    ".gif",
    ".jpg",
    ".jpeg",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".whl",
    ".npy",
    ".npz",
    ".sqlite",
    ".db",
    ".ipynb",
}


def _walk_files() -> list[Path]:
    files: list[Path] = []
    for root, directories, filenames in os.walk(Path.cwd()):
        directories[:] = sorted(
            directory for directory in directories if directory not in _EXCLUDED_DIRECTORIES
        )
        files.extend(Path(root) / filename for filename in sorted(filenames))
    return files


def tracked_files() -> list[Path]:
    """Use ``git ls-files`` when available, otherwise walk the working tree.

    The fallback keeps the check usable from an sdist, a source archive or any
    other non-git checkout.
    """

    try:
        result = subprocess.run(
            ["git", "ls-files"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        return _walk_files()
    paths = [Path(line) for line in result.stdout.splitlines() if line.strip()]
    return paths or _walk_files()


def main() -> int:
    findings: list[str] = []
    for path in tracked_files():
        if path.suffix.lower() in _SKIPPED_SUFFIXES:
            continue
        try:
            if path.stat().st_size > 5_000_000:
                continue
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{path}:{line}: {name}")
    if findings:
        print("Potential secrets found:")
        print("\n".join(findings))
        return 1
    print("No obvious secrets found in tracked files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
