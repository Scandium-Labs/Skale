# SKALE product positioning

**SKALE** is the product name for the AI Benchmarking & Evaluation Library by
Scandium Labs.

## Installation and import

```bash
pip install ai-research-workbench
```

```python
import research_workbench
```

CLI: `rw`.

The distribution name, import namespace and CLI are intentionally unchanged in
1.x. A rename would be a planned breaking migration.

## What SKALE is

A Python library for:

- reproducible benchmark protocols and comparisons;
- typed evaluation with explicit split and metric semantics;
- group-aware, time-aware and nested evaluation;
- calibration and validation-only threshold selection;
- attribution and robustness analysis;
- diagnostics and experiment evidence;
- transparent from-scratch mathematical, classical and neural implementations;
- optional visualization, dashboard and assistant integrations.

## What it is not

- Not a dashboard-first product.
- Not a replacement for PyTorch or scikit-learn.
- Not a safety, alignment or security certification system.
- Not a claim that a benchmark score implies general capability or safety.
- Not a hosted multi-user experiment service.

## Claim discipline

Attribution is baseline-relative, not causal. Robustness results apply to the
tested perturbations. Diagnostic findings are evidence-backed heuristics. Model
cards and reports record evidence; they do not certify models.

## Relationship to other projects

SKALE remains independent from `sk-autod`, AI Maths Labs / `from_zero` and
`arams`. Optional adapters may consume them, but they are not merged into SKALE
or required by the core package.
