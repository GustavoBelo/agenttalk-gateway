"""HTTP/SSE v1 server for AgentTalk Gateway."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from agenttalk_gateway import __version__
from agenttalk_gateway.adapters import (
    AdapterError,
    AgentAdapter,
    TurnEvent,
    TurnHandle,
    TurnRequest,
    build_adapter,
)
from agenttalk_gateway.auth import (
    AuthError,
    Authenticator,
    require_channel_access,
    require_scope,
    require_session_ownership,
    validate_shared_context_channels,
)
from agenttalk_gateway.config import AgentConfig, GatewayConfig, TokenPrincipal
from agenttalk_gateway.policy import authorize_turn_intent, build_adapter_prompt
from agenttalk_gateway.store import SessionRecord, SessionStore

_MAX_BODY_BYTES = 1_048_576  # 1 MiB


class GatewayRuntime:
    """Shared stateful runtime used by all HTTP handler threads."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        adapters: dict[str, AgentAdapter] | None = None,
        store: SessionStore | None = None,
    ) -> None:
        self.config = config
        self.authenticator = Authenticator(config.tokens)
        self.store = store or SessionStore(config.server.state_db)
        self.adapters: dict[str, AgentAdapter] = (
            dict(adapters)
            if adapters is not None
            else {name: build_adapter(agent_cfg) for name, agent_cfg in config.agents.items()}
        )
        self._active_lock = threading.Lock()
        self._active_turns: dict[str, TurnHandle] = {}

    def close(self) -> None:
        with self._active_lock:
            handles = list(self._active_turns.values())
            self._active_turns.clear()
        for handle in handles:
            handle.cancel()
        self.store.close()

    def get_agent_config(self, agent_name: str) -> AgentConfig:
        return self.config.agents[agent_name]

    def get_adapter(self, agent_name: str) -> AgentAdapter:
        return self.adapters[agent_name]

    def get_active_turn(self, session_id: str) -> TurnHandle | None:
        with self._active_lock:
            return self._active_turns.get(session_id)

    def acquire_turn(self, session_id: str, turn_id: str) -> TurnHandle:
        with self._active_lock:
            if session_id in self._active_turns:
                raise AuthError(409, "turn_in_progress", "Another turn is already active on this session.")
            handle = TurnHandle(turn_id=turn_id, session_id=session_id)
            self._active_turns[session_id] = handle
            return handle

    def release_turn(self, session_id: str, turn_id: str) -> None:
        with self._active_lock:
            current = self._active_turns.get(session_id)
            if current is not None and current.turn_id == turn_id:
                del self._active_turns[session_id]

    def format_session(self, record: SessionRecord, principal: TokenPrincipal, *, resumed: bool | None = None) -> dict[str, Any]:
        adapter = self.get_adapter(record.agent)
        active = self.get_active_turn(record.session_id)
        payload: dict[str, Any] = {
            "session_id": record.session_id,
            "channel": record.channel,
            "agent": record.agent,
            "status": record.status,
            "title": record.title,
            "supports_interrupt": adapter.supports_interrupt,
            "scopes": sorted(principal.scopes),
            "shared_context_channels": list(record.shared_context_channels),
            "turn_count": record.turn_count,
            "active_turn_id": active.turn_id if active else None,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
        }
        if resumed is not None:
            payload["resumed"] = resumed
        return payload


class GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: GatewayRuntime) -> None:
        self.runtime = runtime
        super().__init__(server_address, GatewayRequestHandler)


class GatewayRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GatewayHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean and avoid logging request payloads or auth headers.
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(
        self,
        status: int,
        code: str,
        message: str,
        *,
        required_scope: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        err: dict[str, Any] = {"code": code, "message": message}
        if required_scope:
            err["required_scope"] = required_scope
        payload: dict[str, Any] = {"error": err}
        if extra:
            payload.update(extra)
        self._send_json(status, payload)

    def _read_json_body(self, *, required: bool = False) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            if required:
                raise AuthError(400, "bad_request", "Request body is required.")
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise AuthError(400, "bad_request", "Invalid Content-Length header.") from exc
        if length < 0 or length > _MAX_BODY_BYTES:
            raise AuthError(400, "bad_request", "Request body exceeds allowed size.")
        if length == 0:
            if required:
                raise AuthError(400, "bad_request", "Request body is required.")
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuthError(400, "bad_request", "Malformed JSON body.") from exc
        if not isinstance(data, dict):
            raise AuthError(400, "bad_request", "JSON body must be an object.")
        return data

    def _authenticate(self) -> TokenPrincipal:
        return self.server.runtime.authenticator.authenticate(self.headers.get("Authorization"))

    def _path_parts(self) -> list[str]:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path == "/":
            return []
        return [part for part in path.split("/") if part]

    def do_GET(self) -> None:  # noqa: N802
        try:
            parts = self._path_parts()
            if parts == ["healthz"]:
                self._handle_healthz()
                return
            if parts == ["v1", "capabilities"]:
                self._handle_capabilities()
                return
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "sessions":
                self._handle_get_session(parts[2])
                return
            self._send_error(404, "not_found", "Unknown endpoint.")
        except AuthError as err:
            self._send_json(err.status, err.to_payload())

    def do_POST(self) -> None:  # noqa: N802
        try:
            parts = self._path_parts()
            if parts == ["v1", "sessions"]:
                self._handle_create_or_resume_session()
                return
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "sessions" and parts[3] == "turns":
                self._handle_turn(parts[2])
                return
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "sessions" and parts[3] == "interrupt":
                self._handle_interrupt(parts[2])
                return
            self._send_error(404, "not_found", "Unknown endpoint.")
        except AuthError as err:
            self._send_json(err.status, err.to_payload())

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            parts = self._path_parts()
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "sessions":
                self._handle_delete_session(parts[2])
                return
            self._send_error(404, "not_found", "Unknown endpoint.")
        except AuthError as err:
            self._send_json(err.status, err.to_payload())

    def _handle_healthz(self) -> None:
        adapters = sorted({cfg.adapter for cfg in self.server.runtime.config.agents.values()})
        self._send_json(
            200,
            {
                "status": "ok",
                "service": "agenttalk-gateway",
                "version": __version__,
                "adapters": adapters,
            },
        )

    def _handle_capabilities(self) -> None:
        principal = self._authenticate()
        adapter = self.server.runtime.get_adapter(principal.agent)
        self._send_json(
            200,
            {
                "version": "v1",
                "channel": principal.channel,
                "agent": principal.agent,
                "scopes": sorted(principal.scopes),
                "features": {
                    "streaming_sse": True,
                    "interrupt": adapter.supports_interrupt,
                    "resume": True,
                    "personal_read": principal.has_scope("personal:read"),
                    "shared_context": principal.has_scope("context:share")
                    and bool(principal.allowed_context_sources),
                },
            },
        )

    def _handle_create_or_resume_session(self) -> None:
        principal = self._authenticate()
        require_scope(principal, "session:chat")
        body = self._read_json_body(required=False)

        requested_channel = body.get("channel")
        if requested_channel is not None and not isinstance(requested_channel, str):
            raise AuthError(400, "bad_request", "'channel' must be a string.")
        channel = require_channel_access(principal, requested_channel)

        shared_raw = body.get("shared_context") or {}
        if not isinstance(shared_raw, dict):
            raise AuthError(400, "bad_request", "'shared_context' must be an object.")
        from_channels_raw = shared_raw.get("from_channels") or []
        if not isinstance(from_channels_raw, list) or not all(isinstance(c, str) for c in from_channels_raw):
            raise AuthError(400, "bad_request", "'shared_context.from_channels' must be a list of strings.")
        shared_channels = validate_shared_context_channels(principal, from_channels_raw)

        requested_sid = body.get("session_id")
        wants_resume = bool(body.get("resume")) or bool(requested_sid)
        if wants_resume:
            if not isinstance(requested_sid, str) or not requested_sid.strip():
                raise AuthError(400, "bad_request", "'session_id' is required when resume is true.")
            existing = self.server.runtime.store.get_session(requested_sid.strip())
            if existing is None:
                raise AuthError(404, "not_found", "Session not found.")
            require_session_ownership(principal, existing.subject, existing.channel)
            if existing.status != "active":
                raise AuthError(409, "session_closed", "Cannot resume a closed session.")
            if shared_channels:
                existing = self.server.runtime.store.update_shared_context_channels(
                    existing.session_id, shared_channels
                )
            self._send_json(200, self.server.runtime.format_session(existing, principal, resumed=True))
            return

        title = body.get("title") or ""
        if not isinstance(title, str):
            raise AuthError(400, "bad_request", "'title' must be a string.")
        record = self.server.runtime.store.create_session(
            subject=principal.subject,
            channel=channel,
            agent=principal.agent,
            title=title.strip()[:120],
            shared_context_channels=shared_channels,
        )
        self._send_json(201, self.server.runtime.format_session(record, principal, resumed=False))

    def _load_owned_session(self, principal: TokenPrincipal, session_id: str) -> SessionRecord:
        record = self.server.runtime.store.get_session(session_id)
        if record is None:
            raise AuthError(404, "not_found", "Session not found.")
        require_session_ownership(principal, record.subject, record.channel)
        return record

    def _handle_get_session(self, session_id: str) -> None:
        principal = self._authenticate()
        require_scope(principal, "session:chat")
        record = self._load_owned_session(principal, session_id)
        self._send_json(200, self.server.runtime.format_session(record, principal))

    def _handle_delete_session(self, session_id: str) -> None:
        principal = self._authenticate()
        require_scope(principal, "session:chat")
        record = self._load_owned_session(principal, session_id)
        active = self.server.runtime.get_active_turn(record.session_id)
        if active is not None:
            active.cancel()
        self.server.runtime.store.close_session(record.session_id)
        self._send_json(200, {"session_id": record.session_id, "status": "closed"})

    def _handle_interrupt(self, session_id: str) -> None:
        principal = self._authenticate()
        require_scope(principal, "session:interrupt")
        record = self._load_owned_session(principal, session_id)
        adapter = self.server.runtime.get_adapter(record.agent)
        if not adapter.supports_interrupt:
            self._send_error(
                501,
                "interrupt_not_supported",
                "Active adapter does not support turn interruption.",
                extra={"supported": False},
            )
            return

        body = self._read_json_body(required=False)
        requested_turn_id = body.get("turn_id")
        active = self.server.runtime.get_active_turn(record.session_id)
        if active is None:
            self._send_json(
                200,
                {
                    "session_id": record.session_id,
                    "turn_id": None,
                    "interrupted": False,
                    "supported": True,
                    "status": "idle",
                },
            )
            return
        if isinstance(requested_turn_id, str) and requested_turn_id and requested_turn_id != active.turn_id:
            self._send_json(
                200,
                {
                    "session_id": record.session_id,
                    "turn_id": active.turn_id,
                    "interrupted": False,
                    "supported": True,
                    "status": "idle",
                },
            )
            return

        active.cancel()
        self._send_json(
            200,
            {
                "session_id": record.session_id,
                "turn_id": active.turn_id,
                "interrupted": True,
                "supported": True,
                "status": "interrupted",
            },
        )

    def _handle_turn(self, session_id: str) -> None:
        principal = self._authenticate()
        require_scope(principal, "session:chat")
        record = self._load_owned_session(principal, session_id)
        if record.status != "active":
            raise AuthError(409, "session_closed", "Session is closed.")

        body = self._read_json_body(required=True)
        user_text = body.get("text")
        if not isinstance(user_text, str) or not user_text.strip():
            raise AuthError(400, "bad_request", "'text' must be a non-empty string.")
        user_text = user_text.strip()

        intent = body.get("intent", "auto")
        if not isinstance(intent, str):
            raise AuthError(400, "bad_request", "'intent' must be a string.")
        sensitivity = authorize_turn_intent(principal, user_text, intent)

        accept = (self.headers.get("Accept") or "").lower()
        wants_stream = bool(body.get("stream")) or ("text/event-stream" in accept)

        runtime = self.server.runtime
        agent_cfg = runtime.get_agent_config(record.agent)
        adapter = runtime.get_adapter(record.agent)

        shared_excerpts: list[tuple[str, str]] = []
        if record.shared_context_channels:
            allowed_channels = validate_shared_context_channels(principal, record.shared_context_channels)
            shared_excerpts = runtime.store.get_authorized_context_excerpts(
                subject=principal.subject,
                source_channels=allowed_channels,
                include_personal=principal.has_scope("personal:read"),
            )

        prompt = build_adapter_prompt(
            user_text,
            sensitivity=sensitivity,
            read_only_guardrail=agent_cfg.read_only_guardrail,
            shared_context_entries=shared_excerpts,
        )

        turn_id = f"turn_{secrets.token_hex(12)}"
        handle = runtime.acquire_turn(record.session_id, turn_id)
        started = time.monotonic()

        request = TurnRequest(
            turn_id=turn_id,
            session_id=record.session_id,
            channel=record.channel,
            prompt=prompt,
            raw_user_text=user_text,
            sensitivity=sensitivity,
            backend_session_id=record.backend_session_id,
            timeout_seconds=runtime.config.server.turn_timeout_seconds,
        )

        if wants_stream:
            self._execute_streaming_turn(principal, record, adapter, request, handle, started)
        else:
            self._execute_json_turn(principal, record, adapter, request, handle, started)

    def _execute_json_turn(
        self,
        principal: TokenPrincipal,
        record: SessionRecord,
        adapter: AgentAdapter,
        request: TurnRequest,
        handle: TurnHandle,
        started: float,
    ) -> None:
        runtime = self.server.runtime
        try:
            result = adapter.run_turn(request, handle, on_event=None)
        except AdapterError as exc:
            self._send_error(502, "adapter_error", str(exc))
            return
        finally:
            runtime.release_turn(record.session_id, request.turn_id)

        duration_ms = int((time.monotonic() - started) * 1000)
        if result.backend_session_id:
            runtime.store.update_backend_session_id(record.session_id, result.backend_session_id)
        runtime.store.record_turn(
            turn_id=request.turn_id,
            session_id=record.session_id,
            subject=principal.subject,
            channel=record.channel,
            user_text=request.raw_user_text,
            reply_text=result.text,
            sensitivity=request.sensitivity,
            status=result.status,
            interrupted=result.interrupted,
            duration_ms=duration_ms,
        )
        self._send_json(
            200,
            {
                "turn_id": request.turn_id,
                "session_id": record.session_id,
                "status": result.status,
                "text": result.text,
                "sensitivity": request.sensitivity,
                "interrupted": result.interrupted,
                "duration_ms": duration_ms,
            },
        )

    def _write_sse(self, event_name: str, payload: dict[str, Any]) -> None:
        frame = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(frame)
        self.wfile.flush()

    def _execute_streaming_turn(
        self,
        principal: TokenPrincipal,
        record: SessionRecord,
        adapter: AgentAdapter,
        request: TurnRequest,
        handle: TurnHandle,
        started: float,
    ) -> None:
        runtime = self.server.runtime
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def emit(event: TurnEvent) -> None:
            try:
                self._write_sse(event.event_type, {"turn_id": request.turn_id, **event.payload})
            except OSError:
                handle.cancel()

        try:
            self._write_sse(
                "turn.started",
                {
                    "turn_id": request.turn_id,
                    "session_id": record.session_id,
                    "sensitivity": request.sensitivity,
                },
            )
            result = adapter.run_turn(request, handle, on_event=emit)
        except AdapterError as exc:
            try:
                self._write_sse(
                    "turn.error",
                    {"turn_id": request.turn_id, "code": "adapter_error", "message": str(exc)},
                )
            except OSError:
                pass
            return
        finally:
            runtime.release_turn(record.session_id, request.turn_id)

        duration_ms = int((time.monotonic() - started) * 1000)
        if result.backend_session_id:
            runtime.store.update_backend_session_id(record.session_id, result.backend_session_id)
        runtime.store.record_turn(
            turn_id=request.turn_id,
            session_id=record.session_id,
            subject=principal.subject,
            channel=record.channel,
            user_text=request.raw_user_text,
            reply_text=result.text,
            sensitivity=request.sensitivity,
            status=result.status,
            interrupted=result.interrupted,
            duration_ms=duration_ms,
        )
        terminal_event = "turn.interrupted" if result.interrupted else "turn.completed"
        try:
            self._write_sse(
                terminal_event,
                {
                    "turn_id": request.turn_id,
                    "session_id": record.session_id,
                    "status": result.status,
                    "text": result.text,
                    "sensitivity": request.sensitivity,
                    "interrupted": result.interrupted,
                    "duration_ms": duration_ms,
                },
            )
        except OSError:
            pass


def create_server(
    config: GatewayConfig,
    *,
    adapters: dict[str, AgentAdapter] | None = None,
    store: SessionStore | None = None,
) -> GatewayHTTPServer:
    runtime = GatewayRuntime(config, adapters=adapters, store=store)
    return GatewayHTTPServer((config.server.host, config.server.port), runtime)
