# Diagnostics

The diagnostics engine turns recorded training evidence into **candidate problems**, each with measured evidence, possible causes, and experiments that could confirm or refute the finding.

It never changes your model.

## Result structure

```python
DiagnosticResult(
    issue="possible_overfitting",
    severity=Severity.HIGH,
    confidence=0.83,
    evidence={
        "final_train_loss": 0.08,
        "final_val_loss": 0.64,
        "gap_ratio": 0.875,
        "best_val_epoch": 4,
    },
    possible_causes=[...],
    suggested_experiments=[...],
    recommendation="...",
)
```

`confidence` is confidence in the **diagnosis**, not in the model's predictions.

## Rules (default set)

| Rule | What it measures | Typical trigger |
| --- | --- | --- |
| `overfitting` | train/validation divergence | validation loss rises while training loss falls |
| `underfitting` | absolute loss and slope | both losses plateau high with little improvement |
| `learning_rate_high` | sign flips in smoothed loss | oscillation without a downward trend |
| `learning_rate_low` | relative improvement | monotone but very slow progress while loss stays high |
| `exploding_gradients` | gradient norms and loss spikes | max/median gradient ratio > 10 or non-finite values |
| `vanishing_gradients` | gradient norm trend | median norm ≤ 1e-6 or late/early ratio < 0.01 |
| `data_leakage` | split overlap or val < train | identical rows or a persistent negative gap |
| `class_imbalance` | class prior and recall | minority fraction < 15%, especially with low recall |
| `noisy_training` | delta volatility | high variance with frequent sign flips but overall improvement |
| `training_stalled` | recent improvement | flat window while loss is still high relative to the start |
| `best_checkpoint_not_used` | validation minimum | final val loss > best by > 5% |
| `dead_activations` | activation statistics | > 50% exact zeros in a layer |

Thresholds live in `DiagnosticThresholds` and are data-scale dependent. Override them per task; do not treat defaults as ground truth.

## Usage

```python
from research_workbench.diagnostics import ModelDiagnostics

analysis = ModelDiagnostics().analyze(
    history,
    y_true=y_test,
    y_pred=predictions,
    train_X=X_train,
    test_X=X_test,
    activations={"relu1": {"zero_fraction": 0.62}},
)

print(analysis.show())
print(analysis.to_dict())
```

From raw curves:

```python
from research_workbench.diagnostics import diagnose

analysis = diagnose(train_loss=[...], val_loss=[...])
```

## Recommendations

```python
for recommendation in analysis.recommendations:
    print(recommendation.experiment)
    print("  because:", recommendation.reason)
    print("  expected:", recommendation.expected_observation)
    print("  score:", recommendation.score)
```

Recommendations are ranked by severity × confidence ÷ implementation cost. They are **proposals**. The assistant converts them into explicit approval-required dictionaries.

## Extending

```python
from research_workbench.diagnostics import DiagnosticResult, Rule, Severity


class FeatureDriftRule(Rule):
    name = "feature_drift"

    def check(self, context, thresholds):
        if not context.config.get("drift_score"):
            return []
        score = context.config["drift_score"]
        if score < 0.2:
            return []
        return [
            DiagnosticResult(
                issue="feature_distribution_shift",
                severity=Severity.HIGH,
                confidence=min(0.95, 0.5 + score),
                evidence={"drift_score": score},
                possible_causes=["training and serving distributions differ"],
                suggested_experiments=["re-split by time", "re-train on recent data"],
            )
        ]
```

A failing rule is recorded in `report.notes`; other rules keep running.

## Interpreting results responsibly

- Diagnostics are heuristics, not causal proofs.
- A single split makes gaps noisy; use cross-validation before acting.
- Validation loss below training loss can indicate leakage **or** strong regularisation.
- Never select models on the test set.
- The only proof that a fix works is a controlled experiment on a fixed protocol.
