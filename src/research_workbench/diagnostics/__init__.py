"""Model diagnostics and evidence-based recommendations."""

from .base import (
    DiagnosticContext,
    DiagnosticResult,
    DiagnosticsReport,
    DiagnosticThresholds,
    Rule,
    Severity,
)
from .engine import DiagnosticAnalysis, ModelDiagnostics, diagnose
from .recommendations import Recommendation, rank_recommendations
from .rules import (
    ClassImbalanceRule,
    DataLeakageRule,
    DeadActivationRule,
    ExplodingGradientsRule,
    LearningRateHighRule,
    LearningRateLowRule,
    MissedEarlyStoppingRule,
    NoisyTrainingRule,
    OverfittingRule,
    StalledConvergenceRule,
    UnderfittingRule,
    VanishingGradientsRule,
)

__all__ = [
    "DiagnosticContext",
    "DiagnosticResult",
    "DiagnosticsReport",
    "DiagnosticThresholds",
    "Rule",
    "Severity",
    "DiagnosticAnalysis",
    "ModelDiagnostics",
    "diagnose",
    "Recommendation",
    "rank_recommendations",
    "ClassImbalanceRule",
    "DataLeakageRule",
    "DeadActivationRule",
    "ExplodingGradientsRule",
    "LearningRateHighRule",
    "LearningRateLowRule",
    "MissedEarlyStoppingRule",
    "NoisyTrainingRule",
    "OverfittingRule",
    "StalledConvergenceRule",
    "UnderfittingRule",
    "VanishingGradientsRule",
]
