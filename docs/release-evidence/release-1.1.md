# Release evidence — 1.1.0

Date: 2026-12-06  
Branch: `feat/assistant-context-api`  
Baseline: `dff8ca4` (1.0.0, 297 tests)

## Verification summary

| Check | Result |
| --- | --- |
| `python -m pytest` | **312 passed** |
| `ruff check .` | clean |
| `ruff format --check` | clean |
| Compile | clean |
| Secret scan | clean |
| `examples/assistant_context.py` | executes offline |
| Wheel + sdist | built |
| Clean venv install | version 1.1.0, context API runs without optional packages |
| Optional packages absent | Streamlit, Matplotlib, Plotly, Torch, sklearn |
| Core network calls | none |

## Read-only context

- `build_experiment_context` selects only requested fields.
- Default fields: model summary, training history, evaluation, diagnostics,
  configuration.
- Environment, paths/artifacts and split manifest are opt-in.
- Sensitive-looking keys are redacted.
- Raw datasets, tensors and weights are never included.
- `max_chars` is enforced with explicit truncation/omission metadata.
- Output is deterministic for identical stored evidence.
- Evidence references identify metrics, diagnostics, artifacts and experiment.

## Structured output

- `AssistantExplanation.from_dict` rejects unknown keys, missing summary, wrong
  types, malformed observations and invalid proposals.
- Invalid provider JSON raises `AssistantResponseError`.
- Provider transport failures raise `ProviderError`.
- Offline mode produces a deterministic validated explanation.
- Proposed experiments require approval and cannot use the test split for
  selection.

## Tests added

| File | Tests |
| --- | ---: |
| `tests/unit/test_assistant_context.py` | 15 |
| **Total suite** | **312** |

## Test distribution

| Area | Tests |
| --- | ---: |
| Math | 27 |
| Data | 11 |
| Models | 18 |
| Tensor/autograd | 23 |
| Numerical/optimisers/reference | 36 |
| Training | 15 |
| Evaluation | 18 |
| Diagnostics | 17 |
| Experiments | 13 |
| Benchmarking | 13 |
| Assistant | 28 |
| Visualisation | 11 |
| CLI | 5 |
| Shape policy | 23 |
| Properties | 5 |
| Facade | 6 |
| Events/recording | 14 |
| Public API/compatibility/stability | 17 |
| Integration | 2 |
| AppTest | 10 |
| **Total** | **312** |

## Known limitations

- External provider adapters remain experimental; no hosted provider is called in
  tests.
- Context supports stored experiment fields, not arbitrary artifact contents.
- Assistant proposals are advisory and never executed automatically.
- Dashboard integrations still use the simpler text explanation path.

## Build and clean-install evidence

```text
dist/ai_research_workbench-1.1.0-py3-none-any.whl   183 KB
dist/ai_research_workbench-1.1.0.tar.gz             135 KB

version: 1.1.0
streamlit: False
matplotlib: False
plotly: False
torch: False
sklearn: False
assistant context example: completed
redacted config field: [redacted]
```
