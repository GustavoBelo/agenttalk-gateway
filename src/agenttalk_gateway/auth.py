"""Bearer token authentication and channel/scope authorization."""

from __future__ import annotations

import hmac
from typing import Iterable

from agenttalk_gateway.config import TokenPrincipal


class AuthError(Exception):
    """Structured HTTP authorization error."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        required_scope: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.required_scope = required_scope

    def to_payload(self) -> dict[str, object]:
        err: dict[str, object] = {"code": self.code, "message": self.message}
        if self.required_scope:
            err["required_scope"] = self.required_scope
        return {"error": err}


class Authenticator:
    """Resolves bearer tokens in constant time and checks channel/scope rules."""

    def __init__(self, principals: Iterable[TokenPrincipal]) -> None:
        self._principals = tuple(principals)

    def authenticate(self, authorization_header: str | None) -> TokenPrincipal:
        if not authorization_header:
            raise AuthError(401, "unauthorized", "Missing Authorization header.")
        scheme, _, token = authorization_header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise AuthError(401, "unauthorized", "Expected 'Authorization: Bearer <token>'.")
        candidate = token.strip()
        matched: TokenPrincipal | None = None
        for principal in self._principals:
            # Scan all configured principals to avoid early-exit timing differences.
            if hmac.compare_digest(principal.token, candidate):
                matched = principal
        if matched is None:
            raise AuthError(401, "unauthorized", "Invalid bearer token.")
        return matched


def require_scope(principal: TokenPrincipal, scope: str, message: str | None = None) -> None:
    if not principal.has_scope(scope):
        raise AuthError(
            403,
            "permission_denied",
            message or f"Missing required scope '{scope}'.",
            required_scope=scope,
        )


def require_channel_access(principal: TokenPrincipal, requested_channel: str | None) -> str:
    """Bind requests to the token's channel; reject cross-channel spoofing."""
    if not requested_channel:
        return principal.channel
    if requested_channel != principal.channel:
        raise AuthError(
            403,
            "permission_denied",
            f"Token is bound to channel '{principal.channel}', not '{requested_channel}'.",
        )
    return principal.channel


def require_session_ownership(principal: TokenPrincipal, session_subject: str, session_channel: str) -> None:
    """Enforce strict per-subject and per-channel session isolation."""
    if session_subject != principal.subject or session_channel != principal.channel:
        raise AuthError(
            403,
            "permission_denied",
            "Session belongs to another principal or channel.",
        )


def validate_shared_context_channels(
    principal: TokenPrincipal,
    requested_channels: Iterable[str],
) -> tuple[str, ...]:
    """Validate opt-in cross-channel context sharing against server policy."""
    channels = tuple(dict.fromkeys(ch.strip() for ch in requested_channels if ch and ch.strip()))
    if not channels:
        return ()
    require_scope(
        principal,
        "context:share",
        "Cross-channel context sharing requires the 'context:share' scope.",
    )
    allowed = set(principal.allowed_context_sources)
    denied = [ch for ch in channels if ch not in allowed]
    if denied:
        raise AuthError(
            403,
            "permission_denied",
            f"Shared context from channel(s) {', '.join(denied)} is not authorized.",
            required_scope="context:share",
        )
    return channels
