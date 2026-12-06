# Model cards

A model card summarises recorded evidence; it does not compute new metrics.

```python
from research_workbench.reporting import save_model_card

save_model_card("outputs/model_card.md", experiment, evaluation=result)
```

The generated Markdown includes:

- experiment identity, status, package/code versions and seed;
- intended use;
- dataset name and hash, and whether a split manifest is recorded;
- model summary and configuration;
- recorded metrics (plus typed evaluation values, prefixed by split);
- diagnostic findings with severity, confidence and limitations;
- artifacts and checksums;
- reproducibility notes and limitations.

## Split comparison

```python
from research_workbench.experiments import compare_split_manifests

comparison = compare_split_manifests(manifest_a, manifest_b)
if not comparison["compatible"]:
    ...
```

The comparison reports differences in split hash, sample count and class counts.
Incompatible splits must not be placed in one leaderboard.

## Limits

- The card is only as complete as the recorded experiment.
- Missing diagnostics/metrics are reported as missing, not inferred.
- A model card does not establish fairness, safety or generalisation.
- No metric is recalculated during rendering.
