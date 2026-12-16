"""Unit tests for the Hermes adapter CLI invocation, stream-json parsing, and interruption."""

from __future__ import annotations

from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
import unittest

from agenttalk_gateway.adapters.base import TurnEvent, TurnHandle, TurnRequest
from agenttalk_gateway.adapters.hermes import HermesAdapter
from agenttalk_gateway.config import AgentConfig


class HermesAdapterTests(unittest.TestCase):
    def test_cli_command_enforces_server_profile_source_and_toolsets(self) -> None:
        cfg = AgentConfig(
            name="assistant",
            adapter="hermes",
            transport="cli",
            profile="custom-profile",
            ssh_host="remote-hermes",
            hermes_bin="hermes",
            source_prefix="agenttalk-proto",
            general_toolsets=("web",),
            personal_read_toolsets=("memory", "session_search"),
            reasoning="low",
        )
        adapter = HermesAdapter(cfg)

        general_req = TurnRequest(
            turn_id="t1",
            session_id="s1",
            channel="voice-desktop",
            prompt="hello",
            raw_user_text="hello",
            sensitivity="general",
            backend_session_id=None,
        )
        cmd = adapter.build_cli_command(general_req)
        self.assertEqual(cmd[:6], ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "remote-hermes"])
        remote_cmd = cmd[-1]
        self.assertIn("-p custom-profile", remote_cmd)
        self.assertIn("--source cli", remote_cmd)
        self.assertIn("--continue agenttalk-proto-voice-desktop-s1 --create-if-missing", remote_cmd)
        self.assertIn("-t web", remote_cmd)
        self.assertNotIn("memory", remote_cmd)
        self.assertIn("--reasoning low", remote_cmd)

        personal_req = TurnRequest(
            turn_id="t2",
            session_id="s1",
            channel="voice-desktop",
            prompt="my calendar",
            raw_user_text="my calendar",
            sensitivity="personal",
            backend_session_id="hermes_sess_123",
        )
        personal_cmd = adapter.build_cli_command(personal_req)[-1]
        self.assertIn("--resume hermes_sess_123", personal_cmd)
        self.assertIn("-t memory,session_search", personal_cmd)

    def test_stream_json_parsing_and_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_hermes = Path(tmp) / "fake_hermes.py"
            fake_hermes.write_text(
                f"#!{sys.executable}\n"
                "import json, sys, time\n"
                "prompt = sys.stdin.read()\n"
                "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'hs_abc'}), flush=True)\n"
                "print(json.dumps({'type': 'tool_use', 'name': 'memory', 'input': {'secret': 'hidden'}}), flush=True)\n"
                "print(json.dumps({'type': 'text', 'text': 'Olá '}), flush=True)\n"
                "if 'SLOW' in prompt:\n"
                "    time.sleep(5)\n"
                "print(json.dumps({'type': 'text', 'text': 'mundo'}), flush=True)\n"
                "print(json.dumps({'type': 'result', 'session_id': 'hs_abc', 'exit_code': 0, 'text': 'Olá mundo'}), flush=True)\n",
                encoding="utf-8",
            )
            fake_hermes.chmod(fake_hermes.stat().st_mode | stat.S_IEXEC)

            cfg = AgentConfig(
                name="assistant",
                adapter="hermes",
                transport="cli",
                profile="default",
                hermes_bin=str(fake_hermes),
            )
            adapter = HermesAdapter(cfg)

            events: list[TurnEvent] = []
            req = TurnRequest(
                turn_id="t1",
                session_id="s1",
                channel="voice-desktop",
                prompt="FAST",
                raw_user_text="FAST",
                sensitivity="personal",
            )
            res = adapter.run_turn(req, TurnHandle("t1", "s1"), on_event=events.append)
            self.assertEqual(res.text, "Olá mundo")
            self.assertEqual(res.backend_session_id, "hs_abc")
            self.assertFalse(res.interrupted)
            tool_events = [e for e in events if e.event_type == "tool.started"]
            self.assertEqual(len(tool_events), 1)
            self.assertEqual(tool_events[0].payload, {"tool": "memory"})

            # Interruption test
            slow_req = TurnRequest(
                turn_id="t2",
                session_id="s1",
                channel="voice-desktop",
                prompt="SLOW",
                raw_user_text="SLOW",
                sensitivity="general",
            )
            handle = TurnHandle("t2", "s1")
            threading.Timer(0.15, handle.cancel).start()
            started = time.monotonic()
            intr_res = adapter.run_turn(slow_req, handle)
            elapsed = time.monotonic() - started
            self.assertTrue(intr_res.interrupted)
            self.assertEqual(intr_res.status, "interrupted")
            self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
