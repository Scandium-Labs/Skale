"""Release artifact digest and attestation verification tests."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify_release_artifacts.py"
SPEC = importlib.util.spec_from_file_location("verify_release_artifacts", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def fake_pypi(artifacts):
    return {
        "urls": [
            {
                "filename": path.name,
                "digests": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            }
            for path in artifacts
        ]
    }


def test_verify_release_checks_digests_and_attestations(tmp_path):
    wheel = tmp_path / "skale_ai-1.1.4-py3-none-any.whl"
    sdist = tmp_path / "skale_ai-1.1.4.tar.gz"
    wheel.write_bytes(b"wheel")
    sdist.write_bytes(b"sdist")
    artifacts = [wheel, sdist]
    result = release.verify_release(
        "1.1.4",
        tmp_path,
        fetch=lambda url: fake_pypi(artifacts),
        probe=lambda url: 200,
    )
    assert set(result["artifacts"]) == {wheel.name, sdist.name}
    assert all(item["provenance_status"] == 200 for item in result["artifacts"].values())


def test_verify_release_rejects_digest_mismatch(tmp_path):
    wheel = tmp_path / "skale_ai-1.1.4-py3-none-any.whl"
    wheel.write_bytes(b"local")
    metadata = fake_pypi([wheel])
    metadata["urls"][0]["digests"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        release.verify_release(
            "1.1.4",
            tmp_path,
            fetch=lambda url: metadata,
            probe=lambda url: 200,
        )


def test_verify_release_rejects_missing_attestation(tmp_path):
    wheel = tmp_path / "skale_ai-1.1.4-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    metadata = fake_pypi([wheel])
    with pytest.raises(ValueError, match="provenance attestation unavailable"):
        release.verify_release(
            "1.1.4",
            tmp_path,
            fetch=lambda url: metadata,
            probe=lambda url: 404,
        )


def test_verify_release_rejects_unpublished_local_file(tmp_path):
    wheel = tmp_path / "skale_ai-1.1.4-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    metadata = {
        "urls": [
            {
                "filename": "other-1.1.4-py3-none-any.whl",
                "digests": {"sha256": "0" * 64},
            }
        ]
    }
    with pytest.raises(ValueError, match="not published"):
        release.verify_release(
            "1.1.4",
            tmp_path,
            fetch=lambda url: metadata,
            probe=lambda url: 200,
        )
