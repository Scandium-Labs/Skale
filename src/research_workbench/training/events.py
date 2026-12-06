"""Observable training event stream.

Visualisation, diagnostics and assistant context should consume recorded events
rather than reaching into trainer internals.  Events are small, serialisable and
ordered by a monotonically increasing sequence number.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["EventType", "TrainingEvent", "EventStream"]


class EventType(str):
    """String constants for lifecycle events."""

    RUN_STARTED = "run_started"
    EPOCH_STARTED = "epoch_started"
    BATCH_COMPLETED = "batch_completed"
    VALIDATION_COMPLETED = "validation_completed"
    EPOCH_COMPLETED = "epoch_completed"
    CHECKPOINT_SAVED = "checkpoint_saved"
    RUN_COMPLETED = "run_completed"
    RUN_STOPPED = "run_stopped"
    RUN_FAILED = "run_failed"


@dataclass(slots=True)
class TrainingEvent:
    event_type: str
    run_id: str
    sequence: int
    timestamp: str
    epoch: int | None = None
    step: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_type": self.event_type,
            "run_id": self.run_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "epoch": self.epoch,
            "step": self.step,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainingEvent:
        schema_version = int(payload.get("schema_version", 1))
        if schema_version != 1:
            raise ValueError(f"unsupported event schema version: {schema_version}")
        return cls(
            schema_version=schema_version,
            event_type=payload["event_type"],
            run_id=payload["run_id"],
            sequence=int(payload["sequence"]),
            timestamp=payload["timestamp"],
            epoch=payload.get("epoch"),
            step=payload.get("step"),
            payload=dict(payload.get("payload", {})),
        )


class EventStream:
    """Record events and notify subscribers.

    The stream is deliberately in-memory and bounded so that long runs do not
    grow without limit.  Use :meth:`save_jsonl` for durable storage.
    """

    def __init__(self, max_events: int = 100_000) -> None:
        if max_events < 1:
            raise ValueError("max_events must be >= 1")
        self.max_events = int(max_events)
        self._events: list[TrainingEvent] = []
        self._sequence = 0
        self._listeners: list[Callable[[TrainingEvent], None]] = []

    def subscribe(self, listener: Callable[[TrainingEvent], None]) -> None:
        self._listeners.append(listener)

    def emit(
        self,
        event_type: str,
        run_id: str,
        *,
        epoch: int | None = None,
        step: int | None = None,
        **payload: Any,
    ) -> TrainingEvent:
        self._sequence += 1
        event = TrainingEvent(
            event_type=event_type,
            run_id=run_id,
            sequence=self._sequence,
            timestamp=datetime.now(UTC).isoformat(timespec="milliseconds"),
            epoch=epoch,
            step=step,
            payload=dict(payload),
        )
        self._events.append(event)
        if len(self._events) > self.max_events:
            del self._events[: len(self._events) - self.max_events]
        for listener in list(self._listeners):
            listener(event)
        return event

    @property
    def events(self) -> tuple[TrainingEvent, ...]:
        return tuple(self._events)

    def of_type(self, event_type: str) -> list[TrainingEvent]:
        return [event for event in self._events if event.event_type == event_type]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_events": len(self._events),
            "events": [event.to_dict() for event in self._events],
        }

    def save_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for event in self._events:
                handle.write(json.dumps(event.to_dict(), default=str) + "\n")
        return path

    @classmethod
    def from_jsonl(cls, path: str | Path) -> EventStream:
        path = Path(path)
        stream = cls()
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                event = TrainingEvent.from_dict(json.loads(line))
                stream._events.append(event)
                stream._sequence = max(stream._sequence, event.sequence)
        return stream

    def extend(self, events: Iterable[TrainingEvent]) -> None:
        for event in events:
            self._events.append(event)
            self._sequence = max(self._sequence, event.sequence)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self._events)
