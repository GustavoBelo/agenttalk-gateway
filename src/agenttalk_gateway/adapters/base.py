"""Base contract for pluggable agent adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import threading
from typing import Any, Callable


class AdapterError(RuntimeError):
    """Raised when an upstream agent adapter fails."""


@dataclass(frozen=True)
class TurnRequest:
    turn_id: str
    session_id: str
    channel: str
    prompt: str
    raw_user_text: str
    sensitivity: str  # "general" | "personal"
    backend_session_id: str | None = None
    timeout_seconds: float = 90.0


@dataclass(frozen=True)
class TurnEvent:
    event_type: str  # "text.delta" | "tool.started"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TurnResult:
    text: str
    backend_session_id: str | None = None
    interrupted: bool = False
    status: str = "completed"  # "completed" | "interrupted"


class TurnHandle:
    """Tracks an in-flight turn so /interrupt can cancel it cooperatively or forcibly."""

    def __init__(self, turn_id: str, session_id: str) -> None:
        self.turn_id = turn_id
        self.session_id = session_id
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._cancel_hooks: list[Callable[[], None]] = []

    def add_cancel_hook(self, hook: Callable[[], None]) -> None:
        call_immediately = False
        with self._lock:
            if self.cancel_event.is_set():
                call_immediately = True
            else:
                self._cancel_hooks.append(hook)
        if call_immediately:
            hook()

    def cancel(self) -> None:
        with self._lock:
            self.cancel_event.set()
            hooks = list(self._cancel_hooks)
            self._cancel_hooks.clear()
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass


EventCallback = Callable[[TurnEvent], None]


class AgentAdapter(ABC):
    """Abstract interface implemented by Hermes, mock, and future agent adapters."""

    @property
    @abstractmethod
    def supports_interrupt(self) -> bool:
        """Whether this adapter can interrupt an in-flight turn."""

    @abstractmethod
    def run_turn(
        self,
        request: TurnRequest,
        handle: TurnHandle,
        on_event: EventCallback | None = None,
    ) -> TurnResult:
        """Execute one turn synchronously, emitting streaming events when provided."""
