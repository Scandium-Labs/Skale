# SKALE

**AI Benchmarking & Evaluation Library by Scandium Labs**

A Python library for reproducible benchmarking, evaluation, attribution, robustness analysis and research evidence.

> Distribution: `skale.ai` · Import: `skale` · CLI: `skale` (and `rw`)
>
> The historical `research_workbench` namespace and `rw` command remain available for 1.x compatibility.

This documentation explains the mathematics, the implementation, the evaluation protocol, and the diagnostics behind the library.

## Start here

- [Getting started](getting_started.md) — install, first model, first diagnosis.
- [Quickstart](quickstart.md) — one complete Python-only workflow.
- [Architecture](architecture.md) — subsystems and dependency rules.
- [Mathematical foundations](mathematical_foundations.md) — the equations the code implements.
- [Logistic regression](algorithms/logistic_regression.md) — the full learning structure.
- [Autodiff and MLPs](neural_networks/autodiff_and_mlp.md) — how the engine works.
- [Diagnostics](diagnostics.md) — evidence, severity, confidence and recommendations.
- [Benchmarking](benchmarking.md) — fair comparison protocol.
- [AI assistant](assistant.md) — optional, grounded, offline-capable.
- [API reference](api.md) — public surface.

## Design in one sentence

Every number the library reports can be traced to a visible computation, and every recommendation can be traced to measured evidence.
