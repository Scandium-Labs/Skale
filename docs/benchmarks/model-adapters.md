# Model adapters

A benchmark protocol describes *what* to measure. An adapter describes *how* to
invoke a model and *what the model can do*. Adapters let one suite evaluate a
native estimator, a local transformer, an inspectable network or a remote API
without coupling the suite to one framework.

## Capabilities

| Capability | Meaning |
| --- | --- |
| `predict` | Return labels or point predictions |
| `predict_proba` | Return class probabilities |
| `decision_function` | Return decision scores |
| `generate` | Prompt-in / text-out generation |
| `activations` | Capture intermediate activations |
| `gradients` | Compute input gradients |
| `layers` | Describe layer metadata |
| `intervene` | Controlled intervention support |
| `remote` | Executes outside the process |
| `network` | Requires network access |

`run_suite` checks `protocol.required_capabilities` against the adapter before
executing any case. A suite that requires activations is rejected for a
black-box adapter instead of silently skipping the evaluation.

```python
from skale.benchmarking import BenchmarkProtocol, MetricSpec

protocol = BenchmarkProtocol(
    id="activation-sanity",
    version="1.0.0",
    task="binary_classification",
    metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
    required_capabilities=("predict", "activations"),
)
```

## Prediction adapters

```python
from skale.adapters import NativePredictionAdapter, PredictionAdapter

# Label output (model.predict)
adapter = PredictionAdapter("label")

# Probability output (model.predict_proba, or decision_function as fallback)
adapter = PredictionAdapter("probability")

# Native estimator convenience name
adapter = NativePredictionAdapter()
```

`SklearnPredictionAdapter` uses the same `predict`/`predict_proba` contract and
requires no scikit-learn import. It works for any compatible estimator.

## Generative adapters

```python
from skale.adapters import GenerativeAdapter

def generate(prompt, temperature=0.0, seed=None):
    return f"{prompt} (t={temperature}, seed={seed})"

adapter = GenerativeAdapter(
    generate=generate,
    settings={"temperature": 0.2},
    max_output_chars=100_000,
)
```

`case.inputs` must be a string or a mapping with `prompt`, `text` or `input`.
Unsupported settings raise instead of being silently dropped. Empty or
non-string outputs raise `AdapterError`.

## Inspectable adapters

`SequentialInspectionAdapter` works with SKALE `Sequential` models and exposes:

- `layer_metadata(model)`;
- `activations(model, inputs)`;
- `input_gradients(model, inputs, target=None)`.

It restores training mode, recorded shapes and parameter gradients after each
call. `input_gradients` evaluates in inference mode so dropout does not make the
gradient stochastic.

```python
from skale.adapters import SequentialInspectionAdapter
from skale.neural_networks import Dense, ReLU, Sequential

model = Sequential([Dense(2, 4, seed=0), ReLU(), Dense(4, 1, seed=1)])
adapter = SequentialInspectionAdapter()
metadata = adapter.layer_metadata(model)
gradients = adapter.input_gradients(model, [[0.2, -0.1]])
```

## Remote adapters

Remote execution is disabled unless `allow_network=True` is passed explicitly.

```python
from skale.adapters import RemoteAdapter

def transport(payload, timeout=30.0):
    return {"output": "..."}  # your HTTP/SDK call

adapter = RemoteAdapter(
    provider="example",
    model="example-model",
    revision="2026-01-01",
    transport=transport,
    allow_network=True,
    timeout=15.0,
    max_retries=1,
    secret="provider-key",
    data_retention="provider policy: 30 days",
)
```

The adapter sends only the case-derived payload. It never transmits datasets
implicitly. `secret` is excluded from `identity()` and from run provenance.
Checksums and identities do not authenticate the provider; record the provider,
model, revision and request date.

## Error handling

Adapters normalise failures to `AdapterError` (or `CapabilityError` for missing
capabilities). `run_suite` records a case error and continues unless
`raise_on_error=True`.

## Optional dependencies

The adapter package imports only NumPy and the SKALE core. Framework-specific
adapters remain optional extras and must not become core dependencies. Remote
transport implementations belong to the caller or an optional extra.
