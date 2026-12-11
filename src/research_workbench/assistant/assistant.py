"""Research assistant: evidence-grounded explanations with an optional LLM.

Design rules:

* the deterministic engines compute every number;
* the assistant may summarise, compare and explain, but must cite the evidence;
* the assistant never executes code, edits files, or starts training;
* with no provider configured, the local explanation library is used.
"""

from __future__ import annotations

import json
from typing import Any

from ..exceptions import AssistantResponseError, ProviderError
from .context import (
    experiment_evidence,
    format_evidence,
    history_evidence,
    model_evidence,
)
from .context_api import (
    DEFAULT_INCLUDE,
    AssistantContextBuilder,
    ExperimentContext,
)
from .diagnostics import SAFETY_NOTE, explain_diagnostic_report
from .explanations import CONCEPTS, explain, get_explanation, list_concepts
from .interface import AIProvider, Message
from .proposals import proposals_from_experiment
from .providers import default_provider
from .recommendations import format_proposals, propose_experiments
from .schemas import AssistantExplanation, AssistantObservation

__all__ = ["ResearchAssistant"]

_SYSTEM_PROMPT = """You are the AI research assistant inside a transparent machine learning workbench.

Rules you must follow:
1. Only cite numbers that appear in the supplied evidence. Never invent metrics.
2. Separate observations (measured) from hypotheses (possible causes).
3. Do not claim statistical significance without a test in the evidence.
4. Do not claim that a fix worked unless a completed experiment shows it.
5. Propose experiments; never claim to have run or applied them.
6. If the evidence is insufficient, say so plainly.
7. Answer concisely, using plain language and the mathematical notation provided.
"""


class ResearchAssistant:
    """Explain concepts, experiments and diagnostics.

    Parameters
    ----------
    provider:
        Optional :class:`AIProvider`.  When omitted, the first available
        provider is used, falling back to a fully offline mode.
    """

    def __init__(self, provider: AIProvider | None = None, use_provider: bool = True) -> None:
        self.provider = provider or (default_provider() if use_provider else None)
        self.use_provider = (
            use_provider
            and self.provider is not None
            and getattr(self.provider, "available", False)
        )

    # ------------------------------------------------------------- concepts
    def explain_concept(
        self, topic: str, level: str = "intro", use_provider: bool | None = None
    ) -> str:
        """Explain a concept from the curated library, optionally expanded by an LLM."""

        offline = explain(topic, level)
        if get_explanation(topic) is None:
            return offline
        should_use = (
            self.use_provider if use_provider is None else use_provider and self.use_provider
        )
        if not should_use:
            return offline
        prompt = (
            f"Explain the concept '{topic}' at level '{level}' for a machine learning researcher. "
            "Use the curated explanation below as the factual basis and do not add numeric claims."
            f"\n\nCURATED EXPLANATION:\n{offline}"
        )
        return self._try_provider(prompt, evidence={}, fallback=offline)

    def list_concepts(self) -> list[str]:
        return list_concepts()

    # ---------------------------------------------------------- experiments
    def explain_experiment(
        self, experiment, registry=None, use_provider: bool | None = None
    ) -> str:
        """Summarise a recorded experiment and its measured metrics."""

        if registry is not None and isinstance(experiment, str):
            experiment = registry.get(experiment)
        evidence = experiment_evidence(experiment)
        offline = self._offline_experiment_text(evidence)
        should_use = (
            self.use_provider if use_provider is None else use_provider and self.use_provider
        )
        if not should_use:
            return offline
        prompt = (
            "Summarise this experiment for its author. State what was configured, what was measured, "
            "and what cannot be concluded. Do not invent results. Use only the evidence.\n\n"
            f"EVIDENCE:\n{format_evidence(evidence)}"
        )
        return self._try_provider(prompt, evidence, offline)

    def analyze_history(self, history, analysis=None, use_provider: bool | None = None) -> str:
        """Explain a training history, optionally with deterministic diagnostics."""

        evidence = history_evidence(history)
        offline_parts = ["Training history summary", "=" * 24, format_evidence(evidence)]
        if analysis is not None:
            offline_parts += [
                "",
                explain_diagnostic_report(analysis.report, analysis.recommendations),
            ]
        offline = "\n".join(offline_parts)
        should_use = (
            self.use_provider if use_provider is None else use_provider and self.use_provider
        )
        if not should_use:
            return offline
        prompt = (
            "Interpret this training run. Cite the measured values, separate observation from hypothesis, "
            "and propose at most three next experiments. Do not claim any fix has been validated.\n\n"
            f"EVIDENCE:\n{format_evidence(evidence)}"
        )
        return self._try_provider(prompt, evidence, offline)

    def explain_model(self, model) -> str:
        evidence = model_evidence(model)
        lines = [f"Model: {evidence.get('type', type(model).__name__)}"]
        if "summary" in evidence:
            lines.append(evidence["summary"])
        layers = evidence.get("layers", [])
        if layers:
            lines.append("")
            lines.append("Layer configuration:")
            for index, layer in enumerate(layers, start=1):
                config = ", ".join(
                    f"{key}={value}" for key, value in layer.get("config", {}).items()
                )
                lines.append(
                    f"  {index}. {layer['type']} ({layer['n_parameters']} parameters)"
                    + (f" — {config}" if config else "")
                )
        lines.append("")
        lines.append(
            "Parameters are discovered from the module tree, not counted from a summary string, so the "
            "totals above match the tensors used in the forward pass."
        )
        return "\n".join(lines)

    def propose_next_experiments(self, analysis) -> str:
        return format_proposals(propose_experiments(analysis))

    # ---------------------------------------------------------------- ask
    def ask(self, question: str, context: dict[str, Any] | None = None) -> str:
        """Route a free-form question.

        With a provider, the evidence package is attached and the system prompt
        enforces grounding.  Offline, the question is matched against the
        concept library and, when present, the supplied evidence.
        """

        if self.use_provider:
            prompt = question
            if context:
                prompt += "\n\nEVIDENCE:\n" + format_evidence(context)
            return self._try_provider(prompt, context or {}, self._offline_route(question, context))

        return self._offline_route(question, context)

    # ------------------------------------------------------ context / schema
    def build_context(
        self,
        experiment,
        registry=None,
        include=DEFAULT_INCLUDE,
        max_chars: int = 100_000,
    ) -> ExperimentContext:
        """Build a bounded, read-only evidence package for an experiment."""

        return AssistantContextBuilder(registry).for_experiment(
            experiment, include=include, max_chars=max_chars
        )

    def explain_experiment_structured(
        self,
        experiment,
        registry=None,
        include=DEFAULT_INCLUDE,
        max_chars: int = 100_000,
        use_provider: bool | None = None,
    ) -> AssistantExplanation:
        """Return a validated structured explanation.

        Provider output is parsed as JSON and validated.  Malformed output raises
        :class:`AssistantResponseError`; it is never silently repaired.
        """

        context = self.build_context(
            experiment, registry=registry, include=include, max_chars=max_chars
        )
        should_use = (
            self.use_provider if use_provider is None else use_provider and self.use_provider
        )
        if not should_use:
            return self._offline_structured(context)
        return self._provider_structured(context)

    def explain_diagnostic(self, diagnostic) -> str:
        """Explain a deterministic diagnostic result without inventing causes."""

        evidence = ", ".join(f"{key}={value}" for key, value in diagnostic.evidence.items())
        lines = [
            f"{diagnostic.code} ({diagnostic.severity.value}, confidence {diagnostic.confidence:.0%})",
            f"Measured evidence: {evidence}",
        ]
        if diagnostic.possible_causes:
            lines.append("Possible causes (hypotheses): " + "; ".join(diagnostic.possible_causes))
        if diagnostic.limitations:
            lines.append("Limitations:")
            lines.extend(f"- {item}" for item in diagnostic.limitations)
        if diagnostic.suggested_experiments:
            lines.append("Proposed experiments:")
            lines.extend(f"- {item}" for item in diagnostic.suggested_experiments)
        lines.append(SAFETY_NOTE)
        return "\n".join(lines)

    # ----------------------------------------------------------- internals
    def _offline_structured(self, context: ExperimentContext) -> AssistantExplanation:
        fields = context.fields
        observations: list[AssistantObservation] = [
            AssistantObservation(
                f"Experiment {context.experiment_id} finished with status {context.status}.",
                ("experiment:" + context.experiment_id,),
            )
        ]
        metrics = (
            fields.get("evaluation", {}).get("metrics", {}) if fields.get("evaluation") else {}
        )
        for name, value in sorted(metrics.items()):
            observations.append(
                AssistantObservation(f"Recorded metric {name} = {value}.", (f"metric:{name}",))
            )
        history = fields.get("training_history")
        if isinstance(history, dict) and history.get("train_loss"):
            train = history["train_loss"]
            observations.append(
                AssistantObservation(
                    f"Training loss moved from {train[0]:.4g} to {train[-1]:.4g} "
                    f"over {len(train)} epochs.",
                    ("history",),
                )
            )
        findings: list[dict[str, Any]] = []
        diagnostics = fields.get("diagnostics")
        if isinstance(diagnostics, dict):
            findings = diagnostics.get("report", {}).get("results", []) or []
        interpretations = [
            f"{finding.get('code') or finding.get('issue')}: "
            f"{finding.get('severity')} finding with measured evidence."
            for finding in findings
        ] or ["No diagnostic findings were recorded for this experiment."]
        limitations = ["Assistant explanations are not measurements and do not prove causation."]
        for finding in findings:
            limitations.extend(finding.get("limitations", []))
        proposals = proposals_from_experiment(
            {
                "id": context.experiment_id,
                "metrics": metrics,
                "diagnostics": diagnostics or {},
            }
        )
        return AssistantExplanation(
            summary=(
                f"Recorded experiment {context.name} ({context.experiment_id}) has "
                f"{len(findings)} diagnostic finding(s)."
            ),
            observations=observations,
            interpretations=interpretations,
            limitations=list(dict.fromkeys(limitations)),
            evidence_refs=context.evidence_refs,
            proposed_experiments=proposals,
        )

    def _provider_structured(self, context: ExperimentContext) -> AssistantExplanation:
        prompt = (
            "Explain this recorded experiment using only the supplied context. "
            "Return a JSON object with keys: schema_version, summary, observations, "
            "interpretations, limitations, evidence_refs, proposed_experiments. "
            "observations may be strings or objects with text/evidence_refs. "
            "Each proposed experiment must use the ExperimentProposal fields. "
            "Do not invent metrics. Do not claim a fix worked. Return JSON only.\n\n"
            f"CONTEXT:\n{context.to_json()}"
        )
        messages = [Message("system", _SYSTEM_PROMPT), Message("user", prompt)]
        try:
            raw = self.provider.generate(messages, context.to_dict())  # type: ignore[union-attr]
        except ProviderError:
            raise
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
            payload = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError) as exc:
            raise AssistantResponseError(f"provider returned invalid JSON: {exc}") from exc
        try:
            return AssistantExplanation.from_dict(payload)
        except AssistantResponseError:
            raise
        except (TypeError, ValueError) as exc:
            raise AssistantResponseError(
                f"provider response failed schema validation: {exc}"
            ) from exc

    def _offline_route(self, question: str, context: dict[str, Any] | None) -> str:
        lowered = question.lower()
        matches = [
            topic for topic in CONCEPTS if topic.replace("_", " ") in lowered or topic in lowered
        ]
        if matches:
            return explain(matches[0])
        if "diagnos" in lowered or "overfit" in lowered or "gradient" in lowered:
            if context and "findings" in context:
                lines = ["Findings in the supplied evidence:"]
                for finding in context["findings"]:
                    lines.append(
                        f"- {finding.get('issue')} ({finding.get('severity')}, "
                        f"confidence {finding.get('confidence', 0):.0%})"
                    )
                lines.append("")
                lines.append(SAFETY_NOTE)
                return "\n".join(lines)
        topics = ", ".join(list_concepts())
        return (
            "Offline assistant. I can explain these concepts: "
            f"{topics}.\n\n"
            "For experiment-specific analysis, pass recorded evidence or configure an optional AI provider. "
            "The deterministic diagnostics engine remains the source of truth for numerical findings."
        )

    def _try_provider(
        self, prompt: str, evidence: dict[str, Any], fallback: str | None = None
    ) -> str:
        if self.provider is None or not getattr(self.provider, "available", False):
            return fallback or self._offline_route(prompt, evidence)
        messages = [
            Message("system", _SYSTEM_PROMPT),
            Message("user", prompt),
            Message(
                "user", f"EVIDENCE PACKAGE:\n{format_evidence(evidence) if evidence else 'none'}"
            ),
        ]
        try:
            return self.provider.generate(messages, evidence)
        except ProviderError as exc:
            note = f"(AI provider unavailable: {exc})"
            if fallback:
                return f"{fallback}\n\n{note}"
            return f"{self._offline_route(prompt, evidence)}\n\n{note}"

    @staticmethod
    def _offline_experiment_text(evidence: dict[str, Any]) -> str:
        metrics = evidence.get("metrics") or {}
        metric_lines = "\n".join(f"  {key}: {value:.6g}" for key, value in sorted(metrics.items()))
        return (
            f"Experiment {evidence['id']} — {evidence['name']}\n"
            f"  status: {evidence['status']}\n"
            f"  seed: {evidence['seed']}\n"
            f"  dataset: {evidence['dataset']} ({str(evidence['dataset_hash'])[:12]})\n"
            f"  code version: {evidence['code_version']}\n"
            f"  measured metrics:\n{metric_lines or '  none recorded'}\n\n"
            f"{SAFETY_NOTE}"
        )
