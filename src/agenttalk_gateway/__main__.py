"""CLI entrypoint for agenttalk-gateway."""

from __future__ import annotations

import argparse
import signal
import sys

from agenttalk_gateway import __version__
from agenttalk_gateway.config import ConfigError, ServerConfig, GatewayConfig, load_config
from agenttalk_gateway.server import create_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agenttalk-gateway",
        description="Authenticated session, permission, and agent-adapter gateway for AgentTalk.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the HTTP/SSE gateway server")
    serve.add_argument("-c", "--config", required=True, help="Path to TOML gateway configuration")
    serve.add_argument("--host", default="", help="Override bind host")
    serve.add_argument("--port", type=int, default=-1, help="Override bind port")

    check = sub.add_parser("check-config", help="Validate a TOML gateway configuration and exit")
    check.add_argument("-c", "--config", required=True, help="Path to TOML gateway configuration")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.command == "check-config":
        print(
            f"Config OK: bind={cfg.server.host}:{cfg.server.port} "
            f"agents={len(cfg.agents)} tokens={len(cfg.tokens)}"
        )
        return 0

    if args.host or args.port >= 0:
        cfg = GatewayConfig(
            server=ServerConfig(
                host=args.host or cfg.server.host,
                port=args.port if args.port >= 0 else cfg.server.port,
                state_db=cfg.server.state_db,
                turn_timeout_seconds=cfg.server.turn_timeout_seconds,
            ),
            agents=cfg.agents,
            tokens=cfg.tokens,
        )

    server = create_server(cfg)
    host, port = server.server_address[:2]

    def _handle_signal(_signum: int, _frame: object) -> None:
        server.shutdown()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    print(f"agenttalk-gateway listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
