# AI research assistant

The assistant is **optional**. Every numerical result comes from the deterministic engines; the assistant only interprets recorded evidence.

## Modes

### Offline (default)

No network, no API key. It answers concept questions from a curated library and summarises experiments from their stored metrics.

```python
from research_workbench.assistant import ResearchAssistant

assistant = ResearchAssistant()          # offline unless a provider is available
print(assistant.explain_concept("adam"))
print(assistant.explain_experiment(experiment))
print(assistant.analyze_history(history, analysis))
```

### Provider-backed

```python
from research_workbench.assistant import OpenAICompatibleProvider, ResearchAssistant

provider = OpenAICompatibleProvider(
    api_key=...,
    base_url="https://api.openai.com/v1",
    model="gpt-4o-mini",
)
assistant = ResearchAssistant(provider=provider)
```

Or local:

```python
from research_workbench.assistant import OllamaProvider

assistant = ResearchAssistant(provider=OllamaProvider(model="llama3.2:1b"))
```

Environment variables are supported: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`.

## Evidence grounding

Every provider prompt includes:

1. A system message with explicit rules:
   - cite only numbers in the evidence;
   - separate observations from hypotheses;
   - never claim significance without a test;
   - never claim a fix worked without a completed experiment;
   - propose experiments; never claim to have run them.
2. A user request.
3. The evidence package (model summary, history statistics, metrics, diagnostics).

On provider failure, the assistant falls back to the offline answer and appends a note.

## Safety boundaries

The assistant **cannot**:

- execute Python or shell commands;
- read files;
- modify the model, data or configuration;
- start training;
- silently apply a recommendation.

Recommended changes are returned as proposals:

```python
for proposal in propose_experiments(analysis):
    print(proposal["experiment"], proposal["approval_required"])
```

## Context builders

```python
from research_workbench.assistant import model_evidence, history_evidence, experiment_evidence

print(model_evidence(model))
print(history_evidence(history))
print(experiment_evidence(experiment))
```

These functions only include recorded values. Missing data is omitted rather than guessed.

## Why the offline library matters

An AI dependency should not be required to learn or diagnose a model. The offline library covers sigmoid, cross-entropy, backpropagation, Adam, ReLU, gradient descent, overfitting, underfitting, learning rate, dropout, batch normalisation, bias–variance, PCA, k-means and calibration. The deterministic diagnostics engine remains the source of truth for numerical findings.

## Read-only context API (1.1.0)

The assistant can build a bounded evidence package without sending raw data or
model weights anywhere.

```python
from research_workbench.assistant import ResearchAssistant

assistant = ResearchAssistant(use_provider=False)
context = assistant.build_context(
    experiment,
    include=("model_summary", "training_history", "evaluation", "diagnostics"),
    max_chars=20_000,
)
print(context.to_json())
```

Properties:

- identity: experiment ID, name, status, seed;
- selected fields only;
- evidence references such as `metric:test_accuracy` and
  `diagnostic:possible_overfitting`;
- provenance with package version and source;
- redaction of keys containing `key`, `token`, `secret`, `password`,
  `credential` or `authorization`;
- no raw datasets or model weights;
- size reduction and explicit `truncated`/`omitted_fields` flags;
- deterministic output for identical stored evidence.

Unsupported field names raise `ValueError`.

## Structured, validated explanations

```python
explanation = assistant.explain_experiment_structured(experiment)
print(explanation.summary)
for observation in explanation.observations:
    print(observation.text, observation.evidence_refs)
```

`AssistantExplanation` contains:

- summary;
- observations with evidence references;
- interpretations;
- limitations;
- evidence references;
- validated `ExperimentProposal` objects.

Provider output must be JSON matching the schema. Unknown keys, missing fields,
wrong types, invalid proposal splits or malformed JSON raise
`AssistantResponseError`; they are never silently repaired. Provider failures
raise `ProviderError` and remain distinguishable from invalid responses.

Offline mode builds the same structure deterministically from recorded evidence.
Proposals still require explicit approval; reviewing one never starts training.

## Diagnostic explanation

```python
text = assistant.explain_diagnostic(diagnostic_result)
```

The text restates measured evidence, labels possible causes as hypotheses, shows
limitations and repeats the proposal boundary.
