"""Provider-independent AI interface.

The workbench never requires an AI provider.  ``ResearchAssistant`` has a fully
deterministic offline mode that answers from recorded evidence and a curated
explanation library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

__all__ = ["AIProvider", "NullProvider", "Message"]


@dataclass(slots=True)
class Message:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class AIProvider(ABC):
    """Minimal text-generation interface.

    Implementations must not execute code, read files or mutate experiments.
    """

    name = "provider"

    @property
    def available(self) -> bool:
        return True

    @abstractmethod
    def generate(self, messages: list[Message], context: dict[str, Any] | None = None) -> str:
        raise NotImplementedError

    def generate_text(
        self, prompt: str, system: str | None = None, context: dict | None = None
    ) -> str:
        messages = []
        if system:
            messages.append(Message("system", system))
        messages.append(Message("user", prompt))
        return self.generate(messages, context)


class NullProvider(AIProvider):
    """Explicit offline provider used when no integration is configured."""

    name = "offline"

    @property
    def available(self) -> bool:
        return False

    def generate(self, messages: list[Message], context: dict[str, Any] | None = None) -> str:
        raise RuntimeError("offline provider cannot generate text; use the local explanation path")
