"""Verify built distributions against PyPI checksums and attestation endpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

PYPI_JSON = "https://pypi.org/pypi/{project}/{version}/json"
PYPI_PROVENANCE = "https://pypi.org/integrity/{project}/{version}/{filename}/provenance"
DEFAULT_PROJECT = "skale.ai"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
        return json.loads(response.read().decode("utf-8"))


def probe_provenance(url: str, timeout: float = 30.0) -> int:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.pypi.integrity.v1+json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            response.read(1)
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def verify_release(
    version: str,
    dist_dir: str | Path,
    *,
    project: str = DEFAULT_PROJECT,
    fetch: Callable[[str], dict[str, Any]] = fetch_json,
    probe: Callable[[str], int] = probe_provenance,
) -> dict[str, Any]:
    """Verify local artifacts match PyPI digests and report attestation status."""

    dist = Path(dist_dir)
    artifacts = sorted(
        path
        for path in dist.iterdir()
        if path.is_file() and (path.suffix == ".whl" or path.name.endswith(".tar.gz"))
    )
    if not artifacts:
        raise ValueError(f"no wheel or sdist files found in {dist}")
    metadata = fetch(PYPI_JSON.format(project=project, version=version))
    published = {
        item["filename"]: str(item.get("digests", {}).get("sha256", ""))
        for item in metadata.get("urls", [])
    }
    if not published:
        raise ValueError(f"PyPI has no files for {project} {version}")
    verified: dict[str, Any] = {}
    for artifact in artifacts:
        expected = published.get(artifact.name)
        if expected is None:
            raise ValueError(f"{artifact.name} is not published for {project} {version}")
        actual = sha256_file(artifact)
        if actual != expected:
            raise ValueError(
                f"digest mismatch for {artifact.name}: local {actual}, PyPI {expected}"
            )
        provenance_url = PYPI_PROVENANCE.format(
            project=project,
            version=version,
            filename=artifact.name,
        )
        status = probe(provenance_url)
        if status != 200:
            raise ValueError(
                f"provenance attestation unavailable for {artifact.name} (HTTP {status})"
            )
        verified[artifact.name] = {
            "sha256": actual,
            "provenance": provenance_url,
            "provenance_status": status,
        }
    return {"project": project, "version": version, "artifacts": verified}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    args = parser.parse_args()
    try:
        result = verify_release(args.version, args.dist_dir, project=args.project)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
