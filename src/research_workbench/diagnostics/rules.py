"""Built-in diagnostic rules.

Each rule inspects evidence and emits zero or more :class:`DiagnosticResult`
objects.  Rules are deliberately conservative: when the evidence is insufficient
or ambiguous they return nothing rather than guessing.
"""

from __future__ import annotations

import numpy as np

from .base import (
    DiagnosticContext,
    DiagnosticResult,
    DiagnosticThresholds,
    Rule,
    Severity,
)

__all__ = [
    "OverfittingRule",
    "UnderfittingRule",
    "LearningRateHighRule",
    "LearningRateLowRule",
    "ExplodingGradientsRule",
    "VanishingGradientsRule",
    "DataLeakageRule",
    "ClassImbalanceRule",
    "NoisyTrainingRule",
    "StalledConvergenceRule",
    "MissedEarlyStoppingRule",
    "DeadActivationRule",
    "DEFAULT_RULES",
]


# --------------------------------------------------------------------- helpers
def _ema(values: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    if values.size == 0:
        return values
    smoothed = np.empty_like(values)
    smoothed[0] = values[0]
    for index in range(1, values.size):
        smoothed[index] = alpha * values[index] + (1 - alpha) * smoothed[index - 1]
    return smoothed


def _slope(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    x = np.arange(values.size, dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _relative_change(first: float, last: float) -> float:
    return float((first - last) / max(abs(first), 1e-8))


def _ratio(value: float, reference: float, eps: float = 1e-8) -> float:
    return float(value / max(abs(reference), eps))


# ----------------------------------------------------------------------- rules
class OverfittingRule(Rule):
    name = "overfitting"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.n_epochs < thresholds.min_epochs or not context.val_loss:
            return []
        n = min(len(context.train_loss), len(context.val_loss))
        train = _ema(np.asarray(context.train_loss[:n], dtype=float))
        val = _ema(np.asarray(context.val_loss[:n], dtype=float))
        window = max(3, n // 5)
        train_falling = _slope(train[-window:]) < 0
        val_rising = _slope(val[-window:]) > 0
        final_gap = float(val[-1] - train[-1])
        gap_ratio = _ratio(final_gap, max(abs(val[-1]), abs(train[-1])))
        val_rise_ratio = _ratio(val[-1] - float(np.min(val)), abs(float(np.min(val))))
        train_still_falling = train[-1] <= float(np.min(train)) * 1.05
        accuracy_gap = None
        train_accuracy = context.train_metric("accuracy")
        val_accuracy = context.val_metric("accuracy")
        if train_accuracy and val_accuracy:
            accuracy_gap = float(train_accuracy[-1] - val_accuracy[-1])
        triggered = bool(
            (train_falling and val_rising)
            or (val_rise_ratio > thresholds.overfit_val_rise and train_still_falling)
            or (gap_ratio > thresholds.overfit_gap_ratio and (accuracy_gap or 0) > 0.05)
        )
        if not triggered:
            return []
        strength = min(
            1.0,
            0.45
            + 0.25 * int(train_falling and val_rising)
            + 0.2 * min(1.0, gap_ratio)
            + 0.1 * min(1.0, val_rise_ratio),
        )
        evidence = {
            "final_train_loss": float(train[-1]),
            "final_val_loss": float(val[-1]),
            "loss_gap": final_gap,
            "gap_ratio": gap_ratio,
            "best_val_loss": float(np.min(val)),
            "best_val_epoch": int(np.argmin(val) + 1),
            "epochs": n,
        }
        if accuracy_gap is not None:
            evidence["train_val_accuracy_gap"] = accuracy_gap
        return [
            DiagnosticResult(
                issue="possible_overfitting",
                severity=Severity.HIGH if strength > 0.7 else Severity.MEDIUM,
                confidence=strength,
                evidence=evidence,
                possible_causes=[
                    "model capacity is too high for the dataset",
                    "training set is too small or not representative",
                    "regularisation is too weak",
                    "validation distribution differs from training",
                ],
                suggested_experiments=[
                    "increase weight decay / L2 and compare validation loss",
                    "add dropout in hidden layers and compare validation loss",
                    "reduce model capacity (fewer units or layers) and re-evaluate",
                    "increase training data or use data augmentation if appropriate",
                    "confirm with k-fold cross-validation instead of a single split",
                ],
                recommendation=(
                    "Validation loss is diverging from training loss. Test one "
                    "regularisation change at a time and keep the evaluation split fixed."
                ),
                rule=self.name,
            )
        ]


class UnderfittingRule(Rule):
    name = "underfitting"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.n_epochs < thresholds.min_epochs:
            return []
        train = _ema(np.asarray(context.train_loss, dtype=float))
        improvement = _relative_change(float(train[0]), float(train[-1]))
        tail_slope = _slope(train[-max(3, context.n_epochs // 5) :])
        val = _ema(np.asarray(context.val_loss, dtype=float)) if context.val_loss else None
        val_improvement = (
            _relative_change(float(val[0]), float(val[-1]))
            if val is not None and val.size
            else None
        )
        plateau = abs(tail_slope) < thresholds.underfit_plateau_slope * max(
            abs(float(train[-1])), 1.0
        )
        high_relative = float(train[-1]) > 0.5 * float(train[0])
        low_capacity_evidence = (
            improvement < thresholds.underfit_improvement_ratio and plateau and high_relative
        )
        if not low_capacity_evidence:
            return []
        evidence = {
            "initial_train_loss": float(train[0]),
            "final_train_loss": float(train[-1]),
            "relative_improvement": improvement,
            "tail_slope": tail_slope,
        }
        if val_improvement is not None:
            evidence["relative_val_improvement"] = val_improvement
        return [
            DiagnosticResult(
                issue="possible_underfitting",
                severity=Severity.HIGH,
                confidence=0.7,
                evidence=evidence,
                possible_causes=[
                    "model capacity is insufficient for the pattern",
                    "features do not contain enough information",
                    "optimisation stopped before convergence",
                    "learning rate is too small or too large",
                    "regularisation is too strong",
                ],
                suggested_experiments=[
                    "increase model capacity and compare training loss",
                    "train for more epochs and inspect the loss slope",
                    "run a learning-rate sweep on a fixed split",
                    "add or engineer features, then re-evaluate",
                    "reduce regularisation and observe whether training loss falls",
                ],
                recommendation=(
                    "Both the loss level and its slope suggest the model has not "
                    "captured the available signal. Verify the optimisation budget "
                    "before increasing capacity."
                ),
                rule=self.name,
            )
        ]


class LearningRateHighRule(Rule):
    name = "learning_rate_high"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.n_epochs < max(5, thresholds.min_epochs):
            return []
        train = _ema(np.asarray(context.train_loss, dtype=float))
        deltas = np.diff(train)
        if deltas.size < 4:
            return []
        sign_flips = int(np.sum(np.sign(deltas[1:]) != np.sign(deltas[:-1])))
        not_converging = train[-1] > float(np.min(train)) * 1.05
        no_clear_downtrend = _slope(train[-max(3, context.n_epochs // 4) :]) >= 0
        if sign_flips >= thresholds.lr_high_sign_flips and not_converging and no_clear_downtrend:
            return [
                DiagnosticResult(
                    issue="learning_rate_likely_too_high",
                    severity=Severity.HIGH,
                    confidence=min(0.9, 0.55 + 0.05 * sign_flips),
                    evidence={
                        "sign_flips": sign_flips,
                        "epochs": context.n_epochs,
                        "final_loss": float(train[-1]),
                        "minimum_loss": float(np.min(train)),
                    },
                    possible_causes=[
                        "learning rate exceeds the curvature stability limit",
                        "no warm-up for a large initial step",
                        "batch size is too small relative to the learning rate",
                    ],
                    suggested_experiments=[
                        "reduce the learning rate by 3–10× and compare the loss curve",
                        "add a short warm-up schedule",
                        "try a lower-variance optimiser such as Adam with a small learning rate",
                    ],
                    recommendation="Loss oscillates instead of settling. Reduce the step size before changing the architecture.",
                    rule=self.name,
                )
            ]
        return []


class LearningRateLowRule(Rule):
    name = "learning_rate_low"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.n_epochs < max(10, thresholds.min_epochs):
            return []
        train = _ema(np.asarray(context.train_loss, dtype=float))
        improvement = _relative_change(float(train[0]), float(train[-1]))
        still_high = float(train[-1]) > 0.5 * float(train[0])
        monotone = _slope(train) < 0
        if improvement < thresholds.lr_low_improvement_ratio and still_high and monotone:
            return [
                DiagnosticResult(
                    issue="learning_rate_likely_too_low",
                    severity=Severity.MEDIUM,
                    confidence=0.62,
                    evidence={
                        "relative_improvement": improvement,
                        "final_loss": float(train[-1]),
                        "initial_loss": float(train[0]),
                    },
                    possible_causes=[
                        "step size is small relative to the loss scale",
                        "parameters started far from the optimum",
                        "gradients are small (vanishing) rather than the learning rate",
                    ],
                    suggested_experiments=[
                        "increase the learning rate by 2–5× and compare epochs-to-convergence",
                        "inspect gradient norms to distinguish a small step from vanishing gradients",
                        "try an adaptive optimiser (Adam/RMSProp) as a control",
                    ],
                    recommendation="Progress is monotone but very slow. Confirm gradients are healthy before raising the step size.",
                    rule=self.name,
                )
            ]
        return []


class ExplodingGradientsRule(Rule):
    name = "exploding_gradients"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        evidence: dict[str, float | int] = {}
        triggered = False
        confidence = 0.0
        if context.gradient_norm:
            norms = np.asarray(context.gradient_norm, dtype=float)
            finite = norms[np.isfinite(norms)]
            non_finite = int(np.sum(~np.isfinite(norms)))
            median = float(np.median(finite)) if finite.size else 0.0
            maximum = float(np.max(finite)) if finite.size else 0.0
            ratio = _ratio(maximum, median)
            evidence.update(
                {
                    "max_gradient_norm": maximum,
                    "median_gradient_norm": median,
                    "max_to_median_ratio": ratio,
                    "non_finite_gradient_steps": non_finite,
                }
            )
            if non_finite:
                triggered, confidence = True, 0.95
            elif median > 0 and ratio > thresholds.exploding_multiplier:
                triggered, confidence = True, min(0.9, 0.5 + 0.1 * np.log10(max(ratio, 1.0)))
        losses = np.asarray(context.train_loss, dtype=float)
        if losses.size >= 4:
            spikes = 0
            for index in range(1, losses.size):
                reference = float(np.median(losses[max(0, index - 5) : index]))
                if reference > 0 and losses[index] > 3.0 * reference:
                    spikes += 1
            evidence["loss_spikes"] = spikes
            if spikes:
                triggered = True
                confidence = max(confidence, 0.8)
        if not triggered:
            return []
        return [
            DiagnosticResult(
                issue="possible_exploding_gradients",
                severity=Severity.CRITICAL,
                confidence=confidence,
                evidence=evidence,
                possible_causes=[
                    "learning rate is too high for the current curvature",
                    "gradient magnitudes grow through deep or recurrent layers",
                    "initialisation produces excessively large activations",
                    "numerical overflow in the loss",
                ],
                suggested_experiments=[
                    "clip the global gradient norm and compare stability",
                    "reduce the learning rate and re-run with the same seed",
                    "inspect per-layer gradient norms to localise the growth",
                    "check activations for overflow and use stable loss forms",
                ],
                recommendation="Gradient magnitude is unstable or exceeds a safe range. Stabilise optimisation before interpreting metrics.",
                rule=self.name,
            )
        ]


class VanishingGradientsRule(Rule):
    name = "vanishing_gradients"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if len(context.gradient_norm) < thresholds.min_epochs:
            return []
        norms = np.asarray(context.gradient_norm, dtype=float)
        finite = norms[np.isfinite(norms)]
        if finite.size == 0:
            return []
        median = float(np.median(finite))
        third = max(1, finite.size // 3)
        early = float(np.mean(finite[:third]))
        late = float(np.mean(finite[-third:]))
        shrink = _ratio(late, early)
        if median <= thresholds.vanishing_norm or (early > 0 and shrink < 0.01):
            return [
                DiagnosticResult(
                    issue="possible_vanishing_gradients",
                    severity=Severity.HIGH,
                    confidence=0.72 if median <= thresholds.vanishing_norm else 0.6,
                    evidence={
                        "median_gradient_norm": median,
                        "early_mean_gradient_norm": early,
                        "late_mean_gradient_norm": late,
                        "late_to_early_ratio": shrink,
                    },
                    possible_causes=[
                        "saturating activations (sigmoid/tanh)",
                        "very deep or unnormalised network",
                        "weight initialisation is too small",
                        "learning-rate schedule has decayed too far",
                    ],
                    suggested_experiments=[
                        "compare activation distributions layer by layer",
                        "try ReLU/LeakyReLU or normalisation as a controlled change",
                        "verify initialisation variance against fan-in/fan-out",
                        "add residual connections where the architecture permits",
                    ],
                    recommendation="Gradients are shrinking toward zero; earlier layers may be learning very slowly.",
                    rule=self.name,
                )
            ]
        return []


class DataLeakageRule(Rule):
    name = "data_leakage"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        evidence: dict[str, float | int | bool] = {}
        triggers: list[str] = []
        if context.train_X is not None and context.test_X is not None:
            train = np.asarray(context.train_X, dtype=float)
            test = np.asarray(context.test_X, dtype=float)
            if train.ndim == 2 and test.ndim == 2 and train.shape[1] == test.shape[1]:
                train_rows = {tuple(row) for row in train}
                overlap = sum(1 for row in test if tuple(row) in train_rows)
                evidence["overlapping_rows"] = overlap
                if overlap:
                    triggers.append("identical rows in train and test")
        if context.val_loss and context.train_loss:
            n = min(len(context.train_loss), len(context.val_loss))
            train = np.asarray(context.train_loss[-n:], dtype=float)
            val = np.asarray(context.val_loss[-n:], dtype=float)
            gap = np.mean(train - val)
            gap_ratio = _ratio(gap, np.mean(np.abs(train)))
            evidence["mean_train_minus_val_loss"] = float(gap)
            evidence["relative_gap"] = float(gap_ratio)
            if n >= 3 and gap > 0 and gap_ratio > thresholds.leakage_gap_ratio:
                triggers.append("validation loss is consistently below training loss")
        if not triggers:
            return []
        overlap = int(evidence.get("overlapping_rows", 0) or 0)
        if overlap:
            severity = Severity.HIGH
            confidence = 0.85
        else:
            # A validation-loss gap without row overlap can also arise from
            # regularisation, online training loss, or split difficulty.
            severity = Severity.MEDIUM
            confidence = 0.45
        return [
            DiagnosticResult(
                issue="possible_data_leakage",
                severity=severity,
                confidence=confidence,
                evidence={**evidence, "signals": triggers},
                possible_causes=[
                    "preprocessing was fitted on the full dataset",
                    "duplicate or near-duplicate rows span the splits",
                    "target-derived features were included",
                    "temporal order was not respected for time-series data",
                    "heavy regularisation at training time can also depress validation loss",
                ],
                suggested_experiments=[
                    "fit every preprocessing step on training data only",
                    "de-duplicate before splitting and re-run",
                    "check feature availability at the prediction timestamp",
                    "compare results with a group-aware or time-aware split",
                ],
                recommendation="Validation performance that beats training performance is a leakage signal, not proof. Verify the split and preprocessing order.",
                rule=self.name,
            )
        ]


class ClassImbalanceRule(Rule):
    name = "class_imbalance"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.y_true is None:
            return []
        labels = np.asarray(context.y_true).ravel()
        if labels.size == 0:
            return []
        unique, counts = np.unique(labels, return_counts=True)
        if unique.size < 2:
            return []
        fractions = counts / counts.sum()
        minority_index = int(np.argmin(fractions))
        minority_fraction = float(fractions[minority_index])
        if minority_fraction >= thresholds.imbalance_minority_fraction:
            return []
        evidence: dict[str, float | int | dict] = {
            "classes": {
                str(label): int(count) for label, count in zip(unique, counts, strict=True)
            },
            "minority_class": str(unique[minority_index]),
            "minority_fraction": minority_fraction,
            "majority_to_minority_ratio": float(counts.max() / counts.min()),
        }
        severity = Severity.MEDIUM
        confidence = 0.7
        minority_recall = None
        if context.y_pred is not None:
            predictions = np.asarray(context.y_pred).ravel()
            if predictions.size == labels.size:
                minority_label = unique[minority_index]
                mask = labels == minority_label
                minority_recall = float(np.mean(predictions[mask] == minority_label))
                evidence["minority_recall"] = minority_recall
                if minority_recall < thresholds.imbalance_recall:
                    severity = Severity.HIGH
                    confidence = 0.85
        return [
            DiagnosticResult(
                issue="class_imbalance",
                severity=severity,
                confidence=confidence,
                evidence=evidence,
                possible_causes=[
                    "naturally skewed class prior",
                    "sampling procedure under-represents a class",
                    "label collection is biased toward the majority class",
                ],
                suggested_experiments=[
                    "report per-class recall and macro-F1 instead of accuracy alone",
                    "use class weights in the loss and compare minority recall",
                    "use a stratified split and confirm the prior is preserved",
                    "tune the decision threshold on validation data",
                    "consider resampling only after checking whether the data type and protocol permit it",
                ],
                recommendation="Aggregate accuracy is dominated by the majority class. Evaluate per-class behaviour before changing the algorithm.",
                rule=self.name,
            )
        ]


class NoisyTrainingRule(Rule):
    name = "noisy_training"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.n_epochs < max(8, thresholds.min_epochs):
            return []
        train = np.asarray(context.train_loss, dtype=float)
        deltas = np.diff(train)
        if deltas.size < 4:
            return []
        volatility = float(np.std(deltas) / max(np.mean(np.abs(deltas)), 1e-8))
        flips = int(np.sum(np.sign(deltas[1:]) != np.sign(deltas[:-1])))
        overall_improvement = float(train[0] - train[-1])
        if volatility > 2.0 and flips > 0.25 * deltas.size and overall_improvement > 0:
            return [
                DiagnosticResult(
                    issue="noisy_training",
                    severity=Severity.MEDIUM,
                    confidence=0.6,
                    evidence={
                        "delta_volatility": volatility,
                        "sign_flips": flips,
                        "overall_improvement": overall_improvement,
                    },
                    possible_causes=[
                        "batch size is small relative to gradient variance",
                        "learning rate is at the edge of stability",
                        "noisy labels or a difficult optimisation landscape",
                    ],
                    suggested_experiments=[
                        "increase batch size and compare the loss variance",
                        "smooth the loss with an EMA for reporting, not for model selection",
                        "reduce the learning rate slightly and compare stability",
                    ],
                    recommendation="The loss trend is downward but very jagged. Reduce gradient variance before concluding the model is unstable.",
                    rule=self.name,
                )
            ]
        return []


class StalledConvergenceRule(Rule):
    name = "stalled_convergence"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.n_epochs < thresholds.stalled_window + 1:
            return []
        train = np.asarray(context.train_loss, dtype=float)
        window = train[-thresholds.stalled_window :]
        change = abs(float(window[-1] - window[0]))
        total = abs(float(train[0] - train[-1]))
        if total == 0:
            return []
        fraction = change / total
        relative_total = total / max(abs(float(train[0])), 1e-8)
        still_high = float(train[-1]) > 0.1 * float(train[0])
        if (
            fraction < thresholds.stalled_improvement_ratio
            and float(train[-1]) > 1e-6
            and still_high
            and relative_total < 0.5
        ):
            return [
                DiagnosticResult(
                    issue="training_stalled",
                    severity=Severity.LOW,
                    confidence=0.55,
                    evidence={
                        "window": thresholds.stalled_window,
                        "window_change": change,
                        "total_change": total,
                        "fraction_of_total_change": fraction,
                    },
                    possible_causes=[
                        "convergence to a plateau",
                        "learning rate decayed too aggressively",
                        "capacity limit reached",
                    ],
                    suggested_experiments=[
                        "inspect whether validation loss is also flat before changing anything",
                        "extend training and confirm the plateau persists",
                        "compare a learning-rate schedule change on the same split",
                    ],
                    recommendation="Training has flattened. Distinguish genuine convergence from a stalled optimiser using validation evidence.",
                    rule=self.name,
                )
            ]
        return []


class MissedEarlyStoppingRule(Rule):
    name = "missed_early_stopping"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        if context.n_epochs < thresholds.min_epochs or not context.val_loss:
            return []
        val = np.asarray(context.val_loss, dtype=float)
        best_epoch = int(np.argmin(val) + 1)
        final = float(val[-1])
        best = float(np.min(val))
        degradation = _ratio(final - best, abs(best))
        if best_epoch < len(val) and degradation > 0.05:
            return [
                DiagnosticResult(
                    issue="best_checkpoint_not_used",
                    severity=Severity.LOW,
                    confidence=0.65,
                    evidence={
                        "best_val_epoch": best_epoch,
                        "best_val_loss": best,
                        "final_val_loss": final,
                        "degradation_ratio": degradation,
                    },
                    possible_causes=[
                        "training continued past the validation minimum",
                        "no checkpoint selection or early-stopping policy",
                    ],
                    suggested_experiments=[
                        "restore the weights from the best validation epoch",
                        "add early stopping with an explicit patience window",
                        "report both final and best-checkpoint metrics",
                    ],
                    recommendation="The final epoch is not the best epoch. Select checkpoints by validation performance, never by test performance.",
                    rule=self.name,
                )
            ]
        return []


class DeadActivationRule(Rule):
    name = "dead_activations"

    def check(
        self, context: DiagnosticContext, thresholds: DiagnosticThresholds
    ) -> list[DiagnosticResult]:
        dead_layers = []
        saturated_layers = []
        for layer, stats in context.activations.items():
            if stats.get("zero_fraction", 0.0) > thresholds.dead_activation_fraction:
                dead_layers.append(layer)
            if stats.get("saturation_fraction", 0.0) > thresholds.dead_activation_fraction:
                saturated_layers.append(layer)
        findings: list[DiagnosticResult] = []
        if dead_layers:
            findings.append(
                DiagnosticResult(
                    issue="dead_activations",
                    severity=Severity.HIGH,
                    confidence=0.75,
                    evidence={
                        "layers": dead_layers,
                        "zero_fraction": {
                            layer: context.activations[layer].get("zero_fraction")
                            for layer in dead_layers
                        },
                    },
                    possible_causes=[
                        "ReLU units pushed permanently negative",
                        "learning rate too high for the activation scale",
                        "initialisation or normalisation mismatch",
                    ],
                    suggested_experiments=[
                        "compare LeakyReLU or GELU on the same architecture",
                        "reduce the learning rate and re-initialise",
                        "add normalisation before the activation",
                    ],
                    recommendation="A large fraction of activations are exactly zero. Inspect the pre-activation distribution before changing the optimiser.",
                    rule=self.name,
                )
            )
        if saturated_layers:
            findings.append(
                DiagnosticResult(
                    issue="activation_saturation",
                    severity=Severity.MEDIUM,
                    confidence=0.65,
                    evidence={"layers": saturated_layers},
                    possible_causes=[
                        "sigmoid/tanh inputs are too large",
                        "weights grew during training",
                    ],
                    suggested_experiments=[
                        "inspect pre-activation magnitudes per layer",
                        "try normalisation or a different activation",
                    ],
                    recommendation="Many activations sit at their extremes, where gradients are small.",
                    rule=self.name,
                )
            )
        return findings


DEFAULT_RULES: list[Rule] = [
    OverfittingRule(),
    UnderfittingRule(),
    LearningRateHighRule(),
    LearningRateLowRule(),
    ExplodingGradientsRule(),
    VanishingGradientsRule(),
    DataLeakageRule(),
    ClassImbalanceRule(),
    NoisyTrainingRule(),
    StalledConvergenceRule(),
    MissedEarlyStoppingRule(),
    DeadActivationRule(),
]
