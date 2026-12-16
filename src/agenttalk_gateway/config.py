"""Server-side TOML configuration loader and validator."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib
from typing import Any

VALID_SCOPES = frozenset({
    "session:chat",
    "session:interrupt",
    "personal:read",
    "context:share",
})

VALID_ADAPTERS = frozenset({"hermes", "mock"})
VALID_HERMES_TRANSPORTS = frozenset({"cli", "http"})


class ConfigError(ValueError):
    """Raised when the gateway configuration is invalid."""


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    state_db: Path = Path("agenttalk-gateway.sqlite3")
    turn_timeout_seconds: float = 90.0


@dataclass(frozen=True)
class AgentConfig:
    name: str
    adapter: str
    # Hermes-specific settings (all selected server-side)
    transport: str = "cli"
    profile: str = "default"
    ssh_host: str = ""
    hermes_bin: str = "hermes"
    source_prefix: str = "agenttalk-proto"
    general_toolsets: tuple[str, ...] = ()
    personal_read_toolsets: tuple[str, ...] = ("memory", "session_search", "skills")
    read_only_guardrail: bool = True
    reasoning: str = ""
    model: str = ""
    # Hermes HTTP transport settings (optional)
    base_url: str = ""
    api_key_env: str = ""
    api_key: str = ""
    # Mock adapter settings
    supports_interrupt: bool = True
    mock_delay_ms: int = 0


@dataclass(frozen=True)
class TokenPrincipal:
    client_id: str
    subject: str
    token: str
    channel: str
    agent: str
    scopes: frozenset[str] = field(default_factory=frozenset)
    allowed_context_sources: tuple[str, ...] = ()

    def has_scope(self, scope: str) -> bool:
        if scope == "session:interrupt" and "session:chat" in self.scopes:
            return True
        return scope in self.scopes


@dataclass(frozen=True)
class GatewayConfig:
    server: ServerConfig
    agents: dict[str, AgentConfig]
    tokens: tuple[TokenPrincipal, ...]


def _as_str_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ConfigError(f"{field_name} must be a list of strings")
    return tuple(item.strip() for item in raw if item.strip())


def load_config(path: str | Path) -> GatewayConfig:
    """Load and validate a gateway TOML configuration file."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open("rb") as fh:
        raw = tomllib.load(fh)

    if not isinstance(raw, dict):
        raise ConfigError("Root config must be a TOML table")

    server_raw = raw.get("server") or {}
    if not isinstance(server_raw, dict):
        raise ConfigError("[server] must be a TOML table")

    state_db_raw = str(server_raw.get("state_db", "agenttalk-gateway.sqlite3"))
    state_db = Path(state_db_raw).expanduser()
    if not state_db.is_absolute():
        state_db = (config_path.parent / state_db).resolve()

    port = int(server_raw.get("port", 8787))
    if not (0 <= port <= 65535):
        raise ConfigError(f"Invalid server.port: {port}")

    timeout = float(server_raw.get("turn_timeout_seconds", 90.0))
    if timeout <= 0:
        raise ConfigError("server.turn_timeout_seconds must be > 0")

    server = ServerConfig(
        host=str(server_raw.get("host", "127.0.0.1")),
        port=port,
        state_db=state_db,
        turn_timeout_seconds=timeout,
    )

    agents_raw = raw.get("agents") or {}
    if not isinstance(agents_raw, dict) or not agents_raw:
        raise ConfigError("At least one [agents.<name>] entry is required")

    agents: dict[str, AgentConfig] = {}
    for name, entry in agents_raw.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"[agents.{name}] must be a TOML table")
        adapter = str(entry.get("adapter", "")).strip().lower()
        if adapter not in VALID_ADAPTERS:
            raise ConfigError(f"Unsupported adapter for agent {name!r}: {adapter!r}")
        transport = str(entry.get("transport", "cli")).strip().lower()
        if adapter == "hermes" and transport not in VALID_HERMES_TRANSPORTS:
            raise ConfigError(f"Unsupported Hermes transport for {name!r}: {transport!r}")

        api_key_env = str(entry.get("api_key_env", "")).strip()
        api_key = os.environ.get(api_key_env, "") if api_key_env else str(entry.get("api_key", ""))

        agents[name] = AgentConfig(
            name=name,
            adapter=adapter,
            transport=transport,
            profile=str(entry.get("profile", "default")).strip() or "default",
            ssh_host=str(entry.get("ssh_host", "")).strip(),
            hermes_bin=str(entry.get("hermes_bin", "hermes")).strip() or "hermes",
            source_prefix=str(entry.get("source_prefix", "agenttalk-proto")).strip() or "agenttalk-proto",
            general_toolsets=_as_str_tuple(entry.get("general_toolsets"), f"agents.{name}.general_toolsets"),
            personal_read_toolsets=_as_str_tuple(
                entry.get("personal_read_toolsets", ["memory", "session_search", "skills"]),
                f"agents.{name}.personal_read_toolsets",
            ),
            read_only_guardrail=bool(entry.get("read_only_guardrail", True)),
            reasoning=str(entry.get("reasoning", "")).strip(),
            model=str(entry.get("model", "")).strip(),
            base_url=str(entry.get("base_url", "")).strip().rstrip("/"),
            api_key_env=api_key_env,
            api_key=api_key,
            supports_interrupt=bool(entry.get("supports_interrupt", True)),
            mock_delay_ms=int(entry.get("mock_delay_ms", 0)),
        )

    tokens_raw = raw.get("tokens") or []
    if not isinstance(tokens_raw, list) or not tokens_raw:
        raise ConfigError("At least one [[tokens]] entry is required")

    tokens: list[TokenPrincipal] = []
    seen_client_ids: set[str] = set()
    for idx, entry in enumerate(tokens_raw):
        if not isinstance(entry, dict):
            raise ConfigError(f"tokens[{idx}] must be a TOML table")
        client_id = str(entry.get("client_id", "")).strip()
        subject = str(entry.get("subject", "")).strip()
        channel = str(entry.get("channel", "")).strip()
        agent = str(entry.get("agent", "")).strip()
        if not (client_id and subject and channel and agent):
            raise ConfigError(f"tokens[{idx}] requires client_id, subject, channel, and agent")
        if client_id in seen_client_ids:
            raise ConfigError(f"Duplicate client_id: {client_id!r}")
        seen_client_ids.add(client_id)
        if agent not in agents:
            raise ConfigError(f"tokens[{idx}] references unknown agent {agent!r}")

        token_env = str(entry.get("token_env", "")).strip()
        if token_env:
            token_val = os.environ.get(token_env, "").strip()
            if not token_val:
                raise ConfigError(f"Environment variable {token_env!r} for client {client_id!r} is not set")
        else:
            token_val = str(entry.get("token", "")).strip()
            if not token_val:
                raise ConfigError(f"tokens[{idx}] requires token_env or token")

        raw_scopes = _as_str_tuple(entry.get("scopes"), f"tokens[{idx}].scopes")
        unknown_scopes = [s for s in raw_scopes if s not in VALID_SCOPES]
        if unknown_scopes:
            raise ConfigError(f"Unknown scopes for client {client_id!r}: {unknown_scopes}")

        allowed_sources = _as_str_tuple(
            entry.get("allowed_context_sources"),
            f"tokens[{idx}].allowed_context_sources",
        )
        tokens.append(
            TokenPrincipal(
                client_id=client_id,
                subject=subject,
                token=token_val,
                channel=channel,
                agent=agent,
                scopes=frozenset(raw_scopes),
                allowed_context_sources=allowed_sources,
            )
        )

    return GatewayConfig(server=server, agents=agents, tokens=tuple(tokens))
