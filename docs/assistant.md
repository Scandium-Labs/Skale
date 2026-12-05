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
