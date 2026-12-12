"""Check relative links in README and documentation Markdown files."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
REFERENCE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)")
SKIP_PREFIXES = ("http://", "https://", "mailto:", "#", "tel:", "data:")


def iter_links(path: Path):
    in_fence = False
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in LINK.finditer(line):
            yield line_number, match.group(1)
        reference = REFERENCE.match(line)
        if reference:
            yield line_number, reference.group(1)


def resolve(path: Path, target: str) -> Path:
    target = target.split("#", 1)[0].split("?", 1)[0].strip("<>")
    if target.startswith("/"):
        return ROOT / target.lstrip("/")
    return (path.parent / target).resolve()


def main() -> int:
    failures: list[str] = []
    checked = 0
    for path in SOURCE_FILES:
        if not path.exists():
            continue
        for line_number, target in iter_links(path):
            if not target or target.startswith(SKIP_PREFIXES):
                continue
            if target.startswith("{{") or target.startswith("$"):
                continue
            resolved = resolve(path, target)
            checked += 1
            if not resolved.exists():
                relative = path.relative_to(ROOT)
                failures.append(f"{relative}:{line_number}: missing link target {target!r}")
    if failures:
        print(f"Broken relative links ({len(failures)} of {checked}):")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(f"Checked {checked} relative links; no broken targets.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
