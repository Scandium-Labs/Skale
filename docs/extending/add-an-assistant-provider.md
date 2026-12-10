# Add an assistant provider

Assistant providers are optional, network-backed text generators. They must never
execute code, read files, mutate experiments, or replace deterministic metrics.

## Contract

| Member | Requirement |
| --- | --- |
| `name` | Short identifier |
| `available` | `True` only when configured and reachable enough to attempt a call |
| `generate(messages, context)` | Return a string; raise `ProviderError` on failure |
| Network behaviour | Explicitly opt-in; never triggered by importing the package |
| Prompt content | Evidence plus user prompt only; no secrets or raw private data |
| Output | Text used as a narrative overlay, never as a source of numbers |

The assistant has a fully offline path. A provider is an enhancement, not a
requirement.

## Example: deterministic local provider

```python
from research_workbench.assistant import AIProvider, Message
from research_workbench.exceptions import ProviderError


class EchoProvider(AIProvider):
    name = "echo"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    @property
    def available(self) -> bool:
        return self.enabled

    def generate(self, messages: list[Message], context: dict | None = None) -> str:
        if not self.enabled:
            raise ProviderError("echo provider is disabled")
        user_messages = [message.content for message in messages if message.role == "user"]
        return " | ".join(user_messages)
```

## Use it

```python
from research_workbench.assistant import ResearchAssistant

assistant = ResearchAssistant(provider=EchoProvider(enabled=True))
text = assistant.explain_concept("sigmoid", level="intro")
print(text)
```

When the provider is disabled or fails, `ResearchAssistant` falls back to the
offline explanation library.

## Rules

- Require explicit configuration before any network request.
- Redact secret-like fields before building provider context.
- Set timeouts and surface a typed `ProviderError`.
- Validate structured output before using it.
- Never pass test data, weights or credentials implicitly.
- Keep the core install free of provider SDKs.
- Add tests with a fake provider; do not call a real network endpoint in CI.
