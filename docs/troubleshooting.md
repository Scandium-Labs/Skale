# Troubleshooting

## Installation

### `pip install skale.ai` cannot find the package

The distribution is `skale.ai`; package indexes normalise it to `skale-ai`.
Until the first public release is published, install from a wheel or source
distribution:

```bash
python -m pip install dist/skale_ai-1.0.0-py3-none-any.whl
```

### Wrong Python version

SKALE requires Python 3.11 or newer. Check with `python --version` and create a
virtual environment with the intended interpreter.

### Import fails after installation

```bash
python -c "import skale; print(skale.__version__)"
skale --version
skale --version
```

If this fails, confirm the active environment is the one where the wheel was
installed. Do not rely on an editable checkout shadowing the wheel.

## Imports and compatibility

- Primary: `import skale`
- Compatibility: `import research_workbench`
- Both resolve to the same modules and version.

If a submodule behaves differently, verify you are not mixing an old installed
`ai-research-workbench` with a new `skale.ai` in the same environment.

## Optional dependencies

`ImportError` naming the `visualization` extra means Matplotlib/Plotly are not
installed:

```bash
python -m pip install "skale.ai[visualization]"
```

Dashboard and reference integrations are separate extras. Core use never
requires them.

## CLI

- `skale --version` and `skale --version` print the installed version.
- `skale doctor` shows dependency and hardware availability.
- Unknown commands exit non-zero; run `skale --help`.

## Evaluation and metrics

### Shape mismatch

Metric functions require matching arrays after raveling. Check
`y_true.shape`, `y_pred.shape` and whether the model returns labels or
probabilities.

### Single-class data

Binary precision/recall/F1 require two classes or an explicit positive label.
Single-class evaluation should use a metric that is defined for that case.

### Test-set leakage warning

Fit scalers, select features, tune thresholds and calibrate on training or
validation data only. The test split is for final estimation.

## Benchmark suites

### `CapabilityError`

The protocol declares `required_capabilities` that the adapter does not
provide. Use an adapter that supports them, or remove the requirement if the
evaluation does not need it.

### Cases fail with a model error

Per-case failures are recorded in `cases.jsonl` and the aggregate `_coverage`
counts. Inspect the `error` field. Use `raise_on_error=True` while debugging.

### Aggregate `mean` is `null`

No finite successful values were available. Check failures, exclusions and
non-finite outputs.

### `timeout_seconds` does not stop a run

In 1.x it is recorded metadata, not enforced cancellation. Remote adapters
apply their own transport timeout; local calls are not killed.

## Model archives

### `ModelArchiveError: checksum mismatch`

The archive or its checksum file was modified. Do not load it. Re-create the
archive from a trusted source.

### `unsupported archive version`

The archive was written by a future or incompatible schema. Use a compatible
SKALE version; do not edit the manifest to bypass validation.

### Unsupported model family

`.rwmodel` currently supports `Sequential` models built from the documented
operation subset. Classical estimators and convolutional/recurrent/attention
stacks are not yet serializable.

### Non-floating parameter dtype

Archives containing complex, integer or object parameter arrays are rejected.
Export model parameters as floating-point arrays.

## Remote adapters

### `remote adapter is disabled`

Pass `allow_network=True` explicitly. Only do this for authorised runs.

### Timeouts or retries exhausted

The request failed after `max_retries + 1` attempts. Check the transport,
provider status, timeout and rate limits. Adapter errors do not include the
secret.

### Response rejected

Responses must be text or a mapping with `output`, `text`, `completion` or
`content`, and must not exceed `max_response_chars`.

## Serialization security

- Never load archives from untrusted sources without review.
- Checksums detect corruption, not authorship.
- Do not embed credentials or private data in benchmark suites or captured
  outputs.
