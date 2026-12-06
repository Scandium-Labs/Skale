# Roadmap completion audit — 1.6.0

This audit maps the library roadmap to implemented releases and evidence.

| Capability | Release | Evidence |
| --- | --- | --- |
| Baseline audit, optional dependency boundary, quickstart, public API inventory | 0.3.0 | `release-0.3.md`, `docs/api/public_api.md` |
| Typed evaluation, split identity, experiment manifests, artifacts | 0.4.0 | `release-0.4.md`, `docs/experiments.md` |
| Paired benchmark statistics, confidence intervals, effect size, Holm correction | 0.5.0 | `release-0.5.md`, `docs/benchmarking.md` |
| Read-only assistant context, structured output validation, privacy | 1.1.0 | `release-1.1.md`, `docs/security-and-privacy.md` |
| Linear SVM, regression tree, gradient-boosting regression | 1.2.0 | `release-1.2.md`, `docs/algorithms/classical_completion.md` |
| Positional encoding, feed-forward, transformer encoder | 1.3.0 | `release-1.3.md`, `docs/neural_networks/transformer_blocks.md` |
| Cross-validation, permutation importance, partial dependence, noise robustness, tabular RL | 1.4.0 | `release-1.4.md`, `docs/research_workflow.md`, `docs/rl.md` |
| RNN/GRU/LSTM, decoder/cross-attention, grid/random search, missing/shift robustness | 1.5.0 | `release-1.5.md`, `docs/neural_networks/recurrent_layers.md` |
| Model cards, split-manifest comparison | 1.6.0 | `release-1.6.md`, `docs/model_cards.md` |

## Cross-cutting requirements

| Requirement | Status |
| --- | --- |
| Python-first package, no dashboard/LLM dependency | ✅ |
| Core dependencies limited to NumPy/SciPy/Pandas/Typer | ✅ |
| Finite-difference gradients and stable losses | ✅ |
| Typed, split-labelled evaluation | ✅ |
| Evidence-based diagnostics with limitations | ✅ |
| Reproducible manifests, hashes and artifacts | ✅ |
| Statistical benchmark comparisons | ✅ |
| Programmatic visualisation and optional extras | ✅ |
| Optional, validated, read-only assistant | ✅ |
| Classical breadth (KNN/NB/trees/forest/SVM/boosting) | ✅ |
| Neural breadth (dense/conv/pool/embedding/attention/transformer/recurrent) | ✅ |
| Hyperparameter search and cross-validation | ✅ |
| Interpretability and robustness screens | ✅ |
| Tabular RL foundations | ✅ |
| Tests, lint, packaging, clean install, release evidence | ✅ |

## Explicit non-goals / future work

These are outside the first-generation library completion criteria:

- distributed or GPU training infrastructure;
- a production replacement for PyTorch/scikit-learn;
- pretrained model hub or tokenisers for large language models;
- deep RL, replay buffers and continuous-action agents;
- adversarial attacks without a formal threat model;
- SHAP/integrated-gradients implementations (optional adapters later);
- multi-user hosted experiment service, authentication or job queues;
- a redesigned dashboard or drag-and-drop architecture editor;
- arbitrary code execution by the assistant.

## Verification at completion

- 357 tests pass.
- Ruff, formatting, compilation and secret scan pass.
- Base wheel installs without optional packages.
- Wheel and sdist pass `twine check`.
- Quickstart, recurrent, transformer, research-workflow, RL, classical and
  assistant examples execute.
- Core version 1.6.0.
