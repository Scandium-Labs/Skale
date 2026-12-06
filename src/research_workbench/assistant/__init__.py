"""Optional AI research assistant.

The assistant is never required: all numerical work happens in the deterministic
engines, and the offline explanation library covers core concepts.
"""

from .assistant import ResearchAssistant
from .context import (
    diagnostics_evidence,
    experiment_evidence,
    format_evidence,
    history_evidence,
    model_evidence,
)
from .context_api import (
    DEFAULT_INCLUDE,
    AssistantContextBuilder,
    ExperimentContext,
    build_experiment_context,
)
from .diagnostics import SAFETY_NOTE, explain_diagnostic_report
from .explanations import CONCEPTS, ConceptExplanation, explain, get_explanation, list_concepts
from .interface import AIProvider, Message, NullProvider
from .proposals import (
    ExperimentProposal,
    proposal_from_recommendation,
    proposals_from_experiment,
    validate_proposal,
)
from .providers import OllamaProvider, OpenAICompatibleProvider, default_provider
from .recommendations import format_proposals, propose_experiments
from .schemas import (
    AssistantExplanation,
    AssistantObservation,
    validate_explanation,
)

__all__ = [
    "ResearchAssistant",
    "DEFAULT_INCLUDE",
    "AssistantContextBuilder",
    "ExperimentContext",
    "build_experiment_context",
    "AssistantExplanation",
    "AssistantObservation",
    "validate_explanation",
    "diagnostics_evidence",
    "experiment_evidence",
    "format_evidence",
    "history_evidence",
    "model_evidence",
    "SAFETY_NOTE",
    "explain_diagnostic_report",
    "CONCEPTS",
    "ConceptExplanation",
    "explain",
    "get_explanation",
    "list_concepts",
    "AIProvider",
    "Message",
    "NullProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "default_provider",
    "ExperimentProposal",
    "proposal_from_recommendation",
    "proposals_from_experiment",
    "validate_proposal",
    "format_proposals",
    "propose_experiments",
]
