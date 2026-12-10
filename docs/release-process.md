# Release process

SKALE releases are evidence-backed. A version is published only after the wheel
and source distribution pass installation and smoke tests in clean environments.

## Versioning

- The version lives in one authoritative place: `src/research_workbench/_version.py`.
- `pyproject.toml` must match it. `tests/public_api/test_import_contract.py`
  enforces that runtime and installed metadata agree.
- Follow semantic versioning. Breaking public API changes require a major bump
  and a migration note.

## Prepare

1. Create a release branch.
2. Update `_version.py`, `pyproject.toml`, `CHANGELOG.md`, `README.md` and
   `docs/api/public_api.md`.
3. Add `docs/release-evidence/release-<version>.md` describing scope, evidence,
   verification and limitations.
4. Confirm optional extras still install independently.

## Verify

```bash
python -m pytest
ruff check .
ruff format --check src tests examples scripts app
python -m compileall -q src tests examples
python scripts/scan_secrets.py
python -m build
python -m twine check dist/*
sha256sum dist/*
```

## Clean-environment install

```bash
python -m venv /tmp/skale-release
source /tmp/skale-release/bin/activate
python -m pip install --upgrade pip
python -m pip install dist/*.whl
python -c "import research_workbench; print(research_workbench.__version__)"
python scripts/verify_external_install.py --skip-build
deactivate
```

The external-install script builds its own wheel unless `--skip-build` is passed,
creates a fresh virtual environment, installs only the wheel, imports documented
symbols, runs the canonical workflow, exercises diagnostics, a benchmark, model
archives and reports, and checks that optional packages were not imported.

## Publish

1. Tag the approved commit: `git tag -a v<version> -m "SKALE <version>"`.
2. Push the tag: `git push origin v<version>`.
3. The release workflow builds, validates and publishes from the tag only.
4. Confirm the published artifact checksums match the release evidence.

Do not publish from an unapproved feature branch. Use a release-candidate stage
for larger changes.

## After publishing

- Verify `pip install ai-research-workbench==<version>` in a new environment.
- Confirm the CLI `rw` and the import `research_workbench` work.
- Archive the release evidence and checksums.
- Record known limitations and any deferred work.
