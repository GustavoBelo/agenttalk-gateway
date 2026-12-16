"""End-to-end HTTP and SSE contract tests for agenttalk-gateway."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agenttalk_gateway.config import AgentConfig, GatewayConfig, ServerConfig, TokenPrincipal
from agenttalk_gateway.server import create_server


class GatewayHTTPTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "gateway.sqlite3"
        cfg = GatewayConfig(
            server=ServerConfig(host="127.0.0.1", port=0, state_db=db_path, turn_timeout_seconds=10.0),
            agents={
                "assistant": AgentConfig(name="assistant", adapter="mock", supports_interrupt=True),
                "slow": AgentConfig(name="slow", adapter="mock", supports_interrupt=True, mock_delay_ms=400),
                "no_interrupt": AgentConfig(name="no_interrupt", adapter="mock", supports_interrupt=False),
            },
            tokens=(
                TokenPrincipal(
                    client_id="voice-owner",
                    subject="owner",
                    token="tok-owner",
                    channel="voice-desktop",
                    agent="assistant",
                    scopes=frozenset({"session:chat", "personal:read", "context:share"}),
                    allowed_context_sources=("cli",),
                ),
                TokenPrincipal(
                    client_id="cli-owner",
                    subject="owner",
                    token="tok-cli",
                    channel="cli",
                    agent="assistant",
                    scopes=frozenset({"session:chat", "personal:read"}),
                    allowed_context_sources=(),
                ),
                TokenPrincipal(
                    client_id="guest-no-personal",
                    subject="guest",
                    token="tok-guest",
                    channel="guest-voice",
                    agent="assistant",
                    scopes=frozenset({"session:chat"}),
                    allowed_context_sources=(),
                ),
                TokenPrincipal(
                    client_id="voice-slow",
                    subject="owner",
                    token="tok-slow",
                    channel="voice-slow",
                    agent="slow",
                    scopes=frozenset({"session:chat"}),
                    allowed_context_sources=(),
                ),
                TokenPrincipal(
                    client_id="voice-no-int",
                    subject="owner",
                    token="tok-noint",
                    channel="voice-noint",
                    agent="no_interrupt",
                    scopes=frozenset({"session:chat"}),
                    allowed_context_sources=(),
                ),
            ),
        )
        self.server = create_server(cfg)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.runtime.close()
        self._thread.join(timeout=2)
        self._tmp.cleanup()

    def _req(
        self,
        method: str,
        path: str,
        *,
        token: str | None = None,
        body: dict | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict]:
        req_headers = dict(headers or {})
        if token:
            req_headers["Authorization"] = f"Bearer {token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        req = Request(f"{self.base_url}{path}", data=data, headers=req_headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            try:
                return err.code, json.loads(err.read().decode("utf-8"))
            finally:
                err.close()

    def test_healthz_and_capabilities(self) -> None:
        status, health = self._req("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, unauth = self._req("GET", "/v1/capabilities")
        self.assertEqual(status, 401)
        self.assertEqual(unauth["error"]["code"], "unauthorized")

        status, caps = self._req("GET", "/v1/capabilities", token="tok-owner")
        self.assertEqual(status, 200)
        self.assertEqual(caps["channel"], "voice-desktop")
        self.assertTrue(caps["features"]["personal_read"])
        self.assertTrue(caps["features"]["shared_context"])

    def test_open_resume_personal_read_and_permission_refusal(self) -> None:
        status, sess = self._req("POST", "/v1/sessions", token="tok-owner", body={"title": "Voice test"})
        self.assertEqual(status, 201)
        sid = sess["session_id"]
        self.assertFalse(sess["resumed"])

        # Turn 1 (general)
        status, t1 = self._req("POST", f"/v1/sessions/{sid}/turns", token="tok-owner", body={"text": "Olá"})
        self.assertEqual(status, 200)
        self.assertEqual(t1["sensitivity"], "general")
        self.assertIn("[general] Olá", t1["text"])

        # Resume same session
        status, resumed = self._req(
            "POST", "/v1/sessions", token="tok-owner", body={"session_id": sid, "resume": True}
        )
        self.assertEqual(status, 200)
        self.assertTrue(resumed["resumed"])

        # Turn 2 verifies resumed backend session
        status, t2 = self._req("POST", f"/v1/sessions/{sid}/turns", token="tok-owner", body={"text": "Continuando"})
        self.assertEqual(status, 200)
        self.assertIn("[resumed:1] Continuando", t2["text"])

        # Personal read-only query succeeds with personal:read
        status, t3 = self._req(
            "POST",
            f"/v1/sessions/{sid}/turns",
            token="tok-owner",
            body={"text": "O que eu tenho na minha agenda hoje?"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(t3["sensitivity"], "personal")
        self.assertIn("[personal-read]", t3["text"])

        # Cross-channel access to owner's voice session is refused
        status, cross = self._req("GET", f"/v1/sessions/{sid}", token="tok-cli")
        self.assertEqual(status, 403)
        self.assertEqual(cross["error"]["code"], "permission_denied")

        # Guest without personal:read is refused on personal query
        status, guest_sess = self._req("POST", "/v1/sessions", token="tok-guest", body={})
        self.assertEqual(status, 201)
        gsid = guest_sess["session_id"]
        status, refused = self._req(
            "POST",
            f"/v1/sessions/{gsid}/turns",
            token="tok-guest",
            body={"text": "O que eu tenho na minha agenda hoje?"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(refused["error"]["code"], "permission_denied")
        self.assertEqual(refused["error"]["required_scope"], "personal:read")

    def test_authorized_shared_context_and_sse_streaming(self) -> None:
        # Seed a turn on the 'cli' channel
        _, cli_sess = self._req("POST", "/v1/sessions", token="tok-cli", body={})
        self._req("POST", f"/v1/sessions/{cli_sess['session_id']}/turns", token="tok-cli", body={"text": "Nota CLI"})

        # Unauthorized channel in shared_context is refused
        status, denied = self._req(
            "POST",
            "/v1/sessions",
            token="tok-owner",
            body={"shared_context": {"from_channels": ["telegram"]}},
        )
        self.assertEqual(status, 403)
        self.assertEqual(denied["error"]["code"], "permission_denied")

        # Authorized channel 'cli' succeeds
        status, voice_sess = self._req(
            "POST",
            "/v1/sessions",
            token="tok-owner",
            body={"shared_context": {"from_channels": ["cli"]}},
        )
        self.assertEqual(status, 201)
        self.assertEqual(voice_sess["shared_context_channels"], ["cli"])

        # Stream a turn over SSE
        req = Request(
            f"{self.base_url}/v1/sessions/{voice_sess['session_id']}/turns",
            data=json.dumps({"text": "Oi streaming", "stream": True}).encode("utf-8"),
            headers={
                "Authorization": "Bearer tok-owner",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            raw_sse = resp.read().decode("utf-8")
        self.assertIn("event: turn.started", raw_sse)
        self.assertIn("event: text.delta", raw_sse)
        self.assertIn("event: turn.completed", raw_sse)

    def test_interrupt_supported_and_unsupported(self) -> None:
        _, sess = self._req("POST", "/v1/sessions", token="tok-slow", body={})
        sid = sess["session_id"]
        turn_result: dict[str, object] = {}

        def run_slow_turn() -> None:
            st, body = self._req("POST", f"/v1/sessions/{sid}/turns", token="tok-slow", body={"text": "Demora"})
            turn_result["status"] = st
            turn_result["body"] = body

        t = threading.Thread(target=run_slow_turn)
        t.start()
        time.sleep(0.08)

        status, intr = self._req("POST", f"/v1/sessions/{sid}/interrupt", token="tok-slow", body={"reason": "barge_in"})
        self.assertEqual(status, 200)
        self.assertTrue(intr["interrupted"])
        t.join(timeout=3)
        self.assertEqual(turn_result["status"], 200)
        self.assertTrue(turn_result["body"]["interrupted"])  # type: ignore[index]

        # Unsupported interrupt returns 501
        _, noint_sess = self._req("POST", "/v1/sessions", token="tok-noint", body={})
        status, resp = self._req("POST", f"/v1/sessions/{noint_sess['session_id']}/interrupt", token="tok-noint", body={})
        self.assertEqual(status, 501)
        self.assertFalse(resp["supported"])

        # Close session
        status, closed = self._req("DELETE", f"/v1/sessions/{sid}", token="tok-slow")
        self.assertEqual(status, 200)
        self.assertEqual(closed["status"], "closed")


if __name__ == "__main__":
    unittest.main()
