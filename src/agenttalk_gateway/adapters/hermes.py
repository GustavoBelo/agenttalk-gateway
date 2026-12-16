"""Hermes Agent adapter supporting CLI (`stream-json`, local or SSH) and HTTP API."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agenttalk_gateway.adapters.base import (
    AdapterError,
    AgentAdapter,
    EventCallback,
    TurnEvent,
    TurnHandle,
    TurnRequest,
    TurnResult,
)
from agenttalk_gateway.config import AgentConfig

_REMOTE_PATH_PREFIX = 'export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; '


class HermesAdapter(AgentAdapter):
    """Connects AgentTalk Gateway to a server-configured Hermes Agent profile."""

    def __init__(self, config: AgentConfig) -> None:
        self._config = config

    @property
    def supports_interrupt(self) -> bool:
        return self._config.transport == "cli"

    def _select_toolsets(self, sensitivity: str) -> tuple[str, ...]:
        if sensitivity == "personal":
            return self._config.personal_read_toolsets
        return self._config.general_toolsets

    def build_cli_command(self, request: TurnRequest) -> list[str]:
        """Construct the isolated Hermes CLI invocation for one turn."""
        args = [
            self._config.hermes_bin,
            "-p",
            self._config.profile,
            "chat",
            "--query-file",
            "-",
            "--oneshot",
            "--format",
            "stream-json",
            "--source",
            "cli",
        ]
        if request.backend_session_id:
            args.extend(["--resume", request.backend_session_id])
        else:
            session_label = f"{self._config.source_prefix}-{request.channel}-{request.session_id}"
            args.extend(["--continue", session_label, "--create-if-missing"])

        toolsets = self._select_toolsets(request.sensitivity)
        if toolsets:
            args.extend(["-t", ",".join(toolsets)])

        if self._config.reasoning:
            args.extend(["--reasoning", self._config.reasoning])
        if self._config.model:
            args.extend(["-m", self._config.model])

        if self._config.ssh_host:
            quoted = " ".join(shlex.quote(arg) for arg in args)
            return [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                self._config.ssh_host,
                f"{_REMOTE_PATH_PREFIX}exec {quoted}",
            ]
        return args

    def run_turn(
        self,
        request: TurnRequest,
        handle: TurnHandle,
        on_event: EventCallback | None = None,
    ) -> TurnResult:
        if self._config.transport == "http":
            return self._run_http_turn(request, handle, on_event)
        return self._run_cli_turn(request, handle, on_event)

    def _run_cli_turn(
        self,
        request: TurnRequest,
        handle: TurnHandle,
        on_event: EventCallback | None = None,
    ) -> TurnResult:
        cmd = self.build_cli_command(request)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
        except OSError as exc:
            raise AdapterError(f"Failed to launch Hermes CLI: {exc}") from exc

        timed_out = threading.Event()

        def terminate_proc() -> None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

        def on_timeout() -> None:
            timed_out.set()
            terminate_proc()

        handle.add_cancel_hook(terminate_proc)
        timer = threading.Timer(request.timeout_seconds, on_timeout)
        timer.daemon = True
        timer.start()

        backend_session_id: str | None = request.backend_session_id
        streamed_chunks: list[str] = []
        result_text: str | None = None
        result_error: str | None = None
        result_exit_code: int | None = None

        try:
            assert proc.stdin is not None
            assert proc.stdout is not None
            assert proc.stderr is not None

            try:
                proc.stdin.write(request.prompt)
                proc.stdin.close()
            except BrokenPipeError:
                pass

            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue

                etype = event.get("type")
                if etype == "system" and event.get("subtype") == "init":
                    sid = event.get("session_id")
                    if isinstance(sid, str) and sid.strip():
                        backend_session_id = sid.strip()
                elif etype == "text":
                    chunk = event.get("text")
                    if isinstance(chunk, str) and chunk:
                        streamed_chunks.append(chunk)
                        if on_event:
                            on_event(TurnEvent("text.delta", {"text": chunk}))
                elif etype == "tool_use":
                    tool_name = str(event.get("name") or "unknown")
                    if on_event:
                        # Redact raw tool arguments on the wire; expose only the tool name.
                        on_event(TurnEvent("tool.started", {"tool": tool_name}))
                elif etype == "result":
                    sid = event.get("session_id")
                    if isinstance(sid, str) and sid.strip():
                        backend_session_id = sid.strip()
                    if isinstance(event.get("text"), str):
                        result_text = event["text"]
                    if isinstance(event.get("exit_code"), int):
                        result_exit_code = event["exit_code"]
                    if event.get("error"):
                        result_error = str(event["error"])

            stderr_text = proc.stderr.read().strip()
            if not backend_session_id:
                backend_session_id = _extract_stderr_session_id(stderr_text)
            exit_code = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            stderr_text = ""
            exit_code = -9
        finally:
            timer.cancel()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

        partial_text = result_text if result_text is not None else "".join(streamed_chunks)

        if handle.cancel_event.is_set():
            return TurnResult(
                text=partial_text.strip(),
                backend_session_id=backend_session_id,
                interrupted=True,
                status="interrupted",
            )

        if timed_out.is_set():
            raise AdapterError(f"Hermes turn timed out after {request.timeout_seconds:.0f}s.")

        effective_exit = result_exit_code if result_exit_code is not None else exit_code
        if effective_exit != 0 or result_error:
            detail = result_error or _first_error_line(stderr_text) or f"exit code {effective_exit}"
            raise AdapterError(f"Hermes CLI error: {detail}")

        return TurnResult(
            text=partial_text.strip(),
            backend_session_id=backend_session_id,
            interrupted=False,
            status="completed",
        )

    def _run_http_turn(
        self,
        request: TurnRequest,
        handle: TurnHandle,
        on_event: EventCallback | None = None,
    ) -> TurnResult:
        if not self._config.base_url:
            raise AdapterError("Hermes HTTP transport requires base_url.")

        prefix = f"/p/{self._config.profile}" if self._config.profile != "default" else ""
        url = f"{self._config.base_url}{prefix}/v1/chat/completions"

        headers = {"Content-Type": "application/json"}
        api_key = self._config.api_key or (
            os.environ.get(self._config.api_key_env, "") if self._config.api_key_env else ""
        )
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if request.backend_session_id:
            headers["X-Hermes-Session-Id"] = request.backend_session_id

        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": request.prompt}],
            "stream": False,
        }
        if self._config.model:
            body["model"] = self._config.model

        req = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urlopen(req, timeout=request.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                returned_sid = resp.headers.get("X-Hermes-Session-Id") or request.backend_session_id
        except HTTPError as exc:
            raise AdapterError(f"Hermes HTTP {exc.code}: {exc.reason}") from exc
        except URLError as exc:
            raise AdapterError(f"Hermes HTTP connection failed: {exc.reason}") from exc

        try:
            payload = json.loads(raw)
            choices = payload.get("choices") or []
            message = choices[0].get("message") if choices else {}
            text = str(message.get("content") or "").strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AdapterError(f"Unexpected Hermes HTTP response format: {exc}") from exc

        if on_event and text:
            on_event(TurnEvent("text.delta", {"text": text}))
        return TurnResult(
            text=text,
            backend_session_id=returned_sid,
            interrupted=handle.cancel_event.is_set(),
            status="interrupted" if handle.cancel_event.is_set() else "completed",
        )


def _extract_stderr_session_id(stderr_text: str) -> str | None:
    for line in reversed(stderr_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("session_id:"):
            candidate = stripped.split(":", 1)[1].strip()
            if candidate:
                return candidate
    return None


def _first_error_line(stderr_text: str) -> str:
    for line in stderr_text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("session_id:"):
            return stripped[:240]
    return ""
