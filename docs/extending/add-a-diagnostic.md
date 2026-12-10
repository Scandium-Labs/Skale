# Add a diagnostic rule

A diagnostic rule inspects recorded evidence and emits zero or more
`DiagnosticResult` findings. Rules must tolerate missing evidence and must not
guess.

## Contract

| Member | Requirement |
| --- | --- |
| `check(context, thresholds)` | Return `list[DiagnosticResult]`; return `[]` when evidence is insufficient |
| `name` | Stable identifier recorded in evidence |
| Evidence | Plain, JSON-safe values that justify the finding |
| Confidence | Confidence in the diagnosis, not a probability of model failure |
| Limitations | State what the rule cannot conclude |

## Example: short-run warning

```python
from research_workbench.diagnostics.base import (
    DiagnosticContext,
    DiagnosticResult,
    DiagnosticThresholds,
    Rule,
    Severity,
)


class ShortRunRule(Rule):
    name = "short_run"

    def check(self, context: DiagnosticContext, thresholds: DiagnosticThresholds):
        if context.n_epochs == 0:
            return []
        if context.n_epochs >= thresholds.min_epochs:
            return []
        return [
            DiagnosticResult(
                issue="training_run_too_short",
                severity=Severity.LOW,
                confidence=0.6,
                evidence={"epochs": context.n_epochs, "minimum": thresholds.min_epochs},
                possible_causes=["early stop", "interrupted run", "smoke test"],
                suggested_experiments=["repeat with a longer schedule and compare validation loss"],
                recommendation="Treat convergence claims as provisional.",
                rule=self.name,
                limitations=["A short run can still be adequate for a tiny dataset."],
            )
        ]
```

## Register it

```python
from research_workbench.diagnostics import ModelDiagnostics

engine = ModelDiagnostics(rules=[ShortRunRule()])
analysis = engine.analyze(train_loss=[0.9, 0.7, 0.6], val_loss=[0.95, 0.8, 0.75])
print(analysis.to_dict())
```

## Rules

- Return nothing when the required evidence is absent.
- Prefer relative comparisons over absolute thresholds where possible.
- Record the threshold values used in `evidence`.
- Do not describe a finding as proof or causation.
- Add tests for trigger, no-trigger and insufficient-evidence cases.
- Keep severity and confidence separate.
