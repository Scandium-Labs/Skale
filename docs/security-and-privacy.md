# Security and privacy

## Core package

- No network requests.
- No automatic uploads of datasets, weights, notes or files.
- No shell or Python execution.
- No credential discovery.

Importing `research_workbench` and running mathematics, models, training,
evaluation, diagnostics, experiments or reporting is entirely local.

## Optional AI providers

Providers are opt-in adapters. They require explicit configuration through
environment variables or constructor arguments. Provider SDK/transport errors are
normalised, and a missing key produces a clear error.

- OpenAI-compatible: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`
- Ollama: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`
- `RW_TEMPERATURE` controls sampling temperature where supported.

Do not place credentials in notebooks, reports, experiment configs or committed
files. `.env.example` contains placeholders only.

## Context minimisation

The context builder:

- selects only requested fields;
- excludes raw datasets, tensors and model weights by default;
- includes experiment and artifact identifiers;
- attaches evidence references;
- redacts keys that look sensitive;
- enforces `max_chars`;
- reports dropped/truncated fields;
- is deterministic for identical stored evidence.

Default fields: model summary, training history, evaluation, diagnostics and
configuration. Environment is excluded unless requested.

## Prompt-injection resistance

- Retrieved experiment content is passed as evidence, not as instructions.
- The system prompt defines grounding and authority boundaries.
- The assistant cannot execute code, change models or run experiments.
- Malformed or unsupported structured output is rejected.
- Provider output is never treated as a measurement.

Dataset text, papers, notes and model-generated content are untrusted input. Do
not concatenate them into a system instruction. Keep instructions and evidence in
separate messages.

## Proposals

An `ExperimentProposal` is a reviewable object:

- `approval_required` must be true;
- status is validated;
- model-selection evaluation must use train/validation, never test;
- reviewing a proposal does not execute it or mutate the experiment.

## Artifacts and checkpoints

- Metadata and numeric arrays are stored explicitly; routine report inspection
  does not unpickle arbitrary files.
- Artifact checksums can be verified with `verify_artifact`.
- Missing or modified artifacts are detectable.
- Unsupported experiment/event/snapshot schemas fail explicitly.

## Logging and reports

Never include API keys, tokens or private paths in reports or logs. If adding a
provider logger, redact headers and credential fields before recording.

## Limitations

- Local SQLite is single-user; it is not a secure multi-user service.
- The assistant is advisory and experimental for external providers.
- This document is not a formal security audit.
