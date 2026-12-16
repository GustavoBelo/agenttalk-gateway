"""Agent adapter registry."""

from __future__ import annotations

from agenttalk_gateway.adapters.base import (
    AdapterError,
    AgentAdapter,
    TurnEvent,
    TurnHandle,
    TurnRequest,
    TurnResult,
)
from agenttalk_gateway.adapters.hermes import HermesAdapter
from agenttalk_gateway.adapters.mock import MockAdapter
from agenttalk_gateway.config import AgentConfig


def build_adapter(config: AgentConfig) -> AgentAdapter:
    """Instantiate the configured agent adapter."""
    if config.adapter == "hermes":
        return HermesAdapter(config)
    if config.adapter == "mock":
        return MockAdapter(config)
    raise ValueError(f"Unsupported adapter: {config.adapter!r}")


__all__ = [
    "AdapterError",
    "AgentAdapter",
    "HermesAdapter",
    "MockAdapter",
    "TurnEvent",
    "TurnHandle",
    "TurnRequest",
    "TurnResult",
    "build_adapter",
]
