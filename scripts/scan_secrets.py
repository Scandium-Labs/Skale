"""Fail if obvious credentials appear in tracked files.

This is a heuristic guard, not a substitute for a dedicated secret scanner.
"""

from __future__ import annotations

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
}


def tracked_files() -> list[Path]:
    result = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    return [Path(line) for line in result.stdout.splitlines() if line.strip()]


def main() -> int:
    findings: list[str] = []
    for path in tracked_files():
        if path.suffix in {".png", ".gif", ".jpg", ".npy", ".npz", ".sqlite", ".ipynb"}:
            continue
        try:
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
