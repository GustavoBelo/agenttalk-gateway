"""Unit tests for authentication, scope enforcement, and policy guardrails."""

from __future__ import annotations

import unittest

from agenttalk_gateway.auth import (
    AuthError,
    Authenticator,
    require_channel_access,
    require_session_ownership,
    validate_shared_context_channels,
)
from agenttalk_gateway.config import TokenPrincipal
from agenttalk_gateway.policy import authorize_turn_intent, build_adapter_prompt, is_personal_query


class AuthAndPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.owner_voice = TokenPrincipal(
            client_id="voice-1",
            subject="user-a",
            token="tok-voice-secret",
            channel="voice-desktop",
            agent="assistant",
            scopes=frozenset({"session:chat", "personal:read", "context:share"}),
            allowed_context_sources=("cli",),
        )
        self.guest_cli = TokenPrincipal(
            client_id="guest-1",
            subject="user-a",
            token="tok-guest-secret",
            channel="guest-cli",
            agent="assistant",
            scopes=frozenset({"session:chat"}),
            allowed_context_sources=(),
        )
        self.auth = Authenticator([self.owner_voice, self.guest_cli])

    def test_bearer_authentication(self) -> None:
        self.assertEqual(self.auth.authenticate("Bearer tok-voice-secret").client_id, "voice-1")
        with self.assertRaises(AuthError) as missing:
            self.auth.authenticate(None)
        self.assertEqual(missing.exception.status, 401)
        with self.assertRaises(AuthError) as wrong:
            self.auth.authenticate("Bearer wrong-token")
        self.assertEqual(wrong.exception.status, 401)

    def test_personal_query_detection_and_scope_enforcement(self) -> None:
        self.assertTrue(is_personal_query("O que eu tenho na minha agenda hoje?"))
        self.assertTrue(is_personal_query("Quais são minhas tarefas pendentes?"))
        self.assertTrue(is_personal_query("What do you remember about me?"))
        self.assertFalse(is_personal_query("Qual é a capital do Brasil?"))

        self.assertEqual(
            authorize_turn_intent(self.owner_voice, "O que tem na minha agenda hoje?", "auto"),
            "personal",
        )
        with self.assertRaises(AuthError) as denied:
            authorize_turn_intent(self.guest_cli, "O que tem na minha agenda hoje?", "auto")
        self.assertEqual(denied.exception.status, 403)
        self.assertEqual(denied.exception.required_scope, "personal:read")

        with self.assertRaises(AuthError) as explicit_denied:
            authorize_turn_intent(self.guest_cli, "Oi", "personal_read")
        self.assertEqual(explicit_denied.exception.status, 403)

    def test_channel_and_session_isolation(self) -> None:
        self.assertEqual(require_channel_access(self.owner_voice, None), "voice-desktop")
        self.assertEqual(require_channel_access(self.owner_voice, "voice-desktop"), "voice-desktop")
        with self.assertRaises(AuthError) as spoof:
            require_channel_access(self.owner_voice, "telegram")
        self.assertEqual(spoof.exception.status, 403)

        require_session_ownership(self.owner_voice, "user-a", "voice-desktop")
        with self.assertRaises(AuthError) as cross_channel:
            require_session_ownership(self.guest_cli, "user-a", "voice-desktop")
        self.assertEqual(cross_channel.exception.status, 403)

    def test_shared_context_authorization(self) -> None:
        self.assertEqual(validate_shared_context_channels(self.owner_voice, ["cli"]), ("cli",))
        with self.assertRaises(AuthError) as denied_channel:
            validate_shared_context_channels(self.owner_voice, ["telegram"])
        self.assertEqual(denied_channel.exception.status, 403)

        with self.assertRaises(AuthError) as missing_scope:
            validate_shared_context_channels(self.guest_cli, ["cli"])
        self.assertEqual(missing_scope.exception.status, 403)
        self.assertEqual(missing_scope.exception.required_scope, "context:share")

    def test_prompt_guardrail_and_shared_context_formatting(self) -> None:
        prompt = build_adapter_prompt(
            "Resumo da agenda",
            sensitivity="personal",
            read_only_guardrail=True,
            shared_context_entries=[("cli", "User: oi | Reply: olá")],
        )
        self.assertIn("read-only personal query", prompt)
        self.assertIn("Authorized Shared Context", prompt)
        self.assertIn("(cli): User: oi | Reply: olá", prompt)


if __name__ == "__main__":
    unittest.main()
