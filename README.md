# agenttalk-gateway

Authenticated session, permission, and agent-adapter gateway for
[AgentTalk](https://github.com/GustavoBelo/agenttalk-gateway), built in Rust
with Tokio and Axum for minimal daemon footprint and memory safety.

`agenttalk-gateway` connects voice and text clients (such as `agenttalk-voice`,
terminal tools, desktop overlays, or third-party voice interfaces) to existing
agents while enforcing authentication, channel isolation, server-side profile
selection, and scoped permissions.

## Features

- **Server-side profile selection:** clients only know their bearer token and a
  logical agent name; backend agent profiles and transports are configured
  strictly on the server.
- **Hermes adapter (`cli` local/SSH + `http`):** connects to any configured
  Hermes Agent profile using `hermes -p <profile> chat --format stream-json`,
  preserving the agent's full personality, memory, and skills while tagging
  sessions with an isolated CLI session label and restricted read-only toolsets
  so prototypes stay isolated from production channels (such as Telegram).
- **Scoped permissions & explicit refusal:** personal read-only queries require
  the `personal:read` scope. Unauthorized requests are refused with
  `403 permission_denied` before personal tools are ever invoked.
- **Per-channel session isolation & opt-in shared context:** sessions are bound
  to `(subject, channel)`. Cross-channel access is rejected with `403`, and
  cross-channel context sharing is disabled by default unless `context:share`
  and explicit `allowed_context_sources` are configured on the server.
- **Session resume & turn interruption:** persists backend session IDs in
  SQLite for seamless context resume and supports cooperative/process
  interruption (`POST /v1/sessions/{session_id}/interrupt`).

## Quickstart

1. Copy the example configuration to a local (gitignored) file:

```sh
cp config.example.toml config.local.toml
```

2. Export bearer tokens referenced by `token_env`:

```sh
export AGENTTALK_TOKEN_VOICE="replace-with-a-random-token"
export AGENTTALK_TOKEN_GUEST="replace-with-another-token"
```

3. Validate the configuration and start the server:

```sh
cargo run --release -- check-config -c config.local.toml
cargo run --release -- serve -c config.local.toml
```

## Wire Contract

See [docs/gateway-contract.md](docs/gateway-contract.md) for the full HTTP/SSE
`v1` protocol shared with `agenttalk-voice`.

## Tests & Lint

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```

## License

MIT License — see [LICENSE](LICENSE).
