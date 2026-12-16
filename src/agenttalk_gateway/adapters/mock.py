"""Deterministic mock adapter for local testing and client contract validation."""

from __future__ import annotations

import secrets
import threading
import time

from agenttalk_gateway.adapters.base import (
    AgentAdapter,
    EventCallback,
    TurnEvent,
    TurnHandle,
    TurnRequest,
    TurnResult,
)
from agenttalk_gateway.config import AgentConfig


class MockAdapter(AgentAdapter):
    """In-memory adapter that preserves session history and supports interruption."""

    def __init__(self, config: AgentConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._history: dict[str, list[str]] = {}

    @property
    def supports_interrupt(self) -> bool:
        return self._config.supports_interrupt

    def run_turn(
        self,
        request: TurnRequest,
        handle: TurnHandle,
        on_event: EventCallback | None = None,
    ) -> TurnResult:
        backend_id = request.backend_session_id or f"mock_{secrets.token_hex(6)}"
        with self._lock:
            prior = list(self._history.get(backend_id, []))

        if self._config.mock_delay_ms > 0:
            deadline = time.monotonic() + (self._config.mock_delay_ms / 1000.0)
            while time.monotonic() < deadline:
                if handle.cancel_event.is_set():
                    return TurnResult(
                        text="",
                        backend_session_id=backend_id,
                        interrupted=True,
                        status="interrupted",
                    )
                time.sleep(0.01)

        if request.sensitivity == "personal":
            if on_event:
                on_event(TurnEvent("tool.started", {"tool": "personal_read"}))
            reply = f"[personal-read] {request.raw_user_text}"
        elif prior:
            reply = f"[resumed:{len(prior)}] {request.raw_user_text}"
        else:
            reply = f"[general] {request.raw_user_text}"

        chunks = reply.split(" ")
        emitted: list[str] = []
        for idx, word in enumerate(chunks):
            if handle.cancel_event.is_set():
                return TurnResult(
                    text=" ".join(emitted),
                    backend_session_id=backend_id,
                    interrupted=True,
                    status="interrupted",
                )
            piece = word if idx == 0 else f" {word}"
            emitted.append(word)
            if on_event:
                on_event(TurnEvent("text.delta", {"text": piece}))

        with self._lock:
            self._history.setdefault(backend_id, []).append(request.raw_user_text)

        return TurnResult(
            text=reply,
            backend_session_id=backend_id,
            interrupted=False,
            status="completed",
        )
