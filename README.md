# agenttalk-gateway

Talk to your AI agents in real time over Gemini Live, GPT-Live, or local voice,
with hard spend caps and scoped permissions. Built in Rust with Tokio and Axum
for a minimal daemon footprint (~10 MB RSS) and memory safety.

`agenttalk-gateway` sits between voice/text clients ([agenttalk-voice](https://github.com/GustavoBelo/agenttalk-voice),
desktop overlays like [agenttalk-omarchy](https://github.com/GustavoBelo/agenttalk-omarchy), or web apps)
and your backend agents (such as Hermes Agent). The voice model handles fast
full-duplex conversation while your real agent keeps ownership of memory,
skills, and tools.

## Voice Engines & Automatic Fallback

| Priority | Engine | Transport | Hard Safeguards |
|---|---|---|---|
| 1 | **Gemini Live (Vertex AI)** | Bidirectional WebSocket (24 kHz) | Fail-closed UTC cutoff date (`expires_at`) + cumulative USD cap with 15% safety margin + 10 s timer + wall-clock floor |
| 2 | **Gemini Live (AI Studio)** | Bidirectional WebSocket (24 kHz) | Monthly UTC USD cap (`hard_stop_usd`) + `api_key_file` (`chmod 600`) |
| 3 | **GPT-Live (Codex subscription)** | `codex app-server` + WebRTC (`aiortc`) | Isolated `CODEX_HOME`, stripped env allowlist, `approvalPolicy: "never"`, `sandbox: "read-only"`, weekly % + 5 h rolling minute caps |
| 4 | **Local Cascade** | HTTP/SSE (`/v1/sessions/{id}/turns`) | Always available when cloud engines are disabled, capped, or unreachable |

All cloud voice engines default to `enabled = false`. Live sessions stream
16 kHz PCM16LE uplink and 24 kHz (or 16 kHz) PCM16LE downlink over
`GET /v1/sessions/{session_id}/live`, support live `engine.switch`, barge-in
cancellation, and inspectable status via `GET /v1/voice/status`.

## Features

- **Server-side profile selection:** clients only know their bearer token and a
  logical agent name; backend agent profiles and transports are configured
  strictly on the server.
- **Hermes adapter (`cli` local/SSH + `http`):** connects to any configured
  Hermes Agent profile using `hermes -p <profile> chat --format stream-json`,
  preserving the agent's full personality, memory, and skills while keeping
  voice sessions isolated from production channels (such as Telegram or Discord).
- **Scoped permissions & explicit refusal:** personal read-only queries require
  the `personal:read` scope (and `allow_cloud_personal = true` for cloud live
  voice). Unauthorized requests are refused with `403 permission_denied` before
  personal tools are ever invoked.
- **Per-channel session isolation & opt-in shared context:** sessions are bound
  to `(subject, channel)`. Cross-channel access is rejected with `403`, and
  cross-channel context sharing is disabled by default unless `context:share`
  and explicit `allowed_context_sources` are configured on the server.
- **Session resume & turn interruption:** persists backend session IDs and voice
  spend ledgers in SQLite, supports context resume, and cancels in-flight turns
  on barge-in (`POST /v1/sessions/{session_id}/interrupt`).

## AgentTalk Ecosystem

- **agenttalk-gateway** (this repo): authenticated voice/text gateway, multi-engine live voice orchestrator, spend/quota guards, and Hermes adapter.
- [agenttalk-voice](https://github.com/GustavoBelo/agenttalk-voice): embeddable Rust full-duplex voice client with 24 kHz playback, distributed Whisper STT failover, and local Piper privacy.
- [agenttalk-omarchy](https://github.com/GustavoBelo/agenttalk-omarchy): Wayland/Hyprland floating orb overlay for Omarchy with live engine/STT switching and automatic audio ducking.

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

## Voice Web App (PWA)

The gateway binary serves a mobile-first voice client at `/` (vanilla JS, no build
step, nothing fetched from third parties). It logs in with a per-device account,
keeps an HttpOnly cookie, and talks to the same-origin live WebSocket. It has mic
and sound mute toggles, an engine selector and a hang-up button, and can be added
to a phone's home screen.

```toml
[web]
enabled = true          # set false to disable the UI and its routes
cookie_secure = true    # keep true behind TLS; false only for plain-HTTP local dev
session_ttl_days = 30
app_title = "AgentTalk Voice"

[[web_users]]
username = "alice"
display_name = "Alice"            # spoken-to name injected into the voice prompt
password_hash = "$argon2id$..."   # from `hash-password`, never a plain password
subject = "alice"                 # sessions are isolated per subject
agent = "assistant"
channel = "voice-web"
scopes = ["session:chat", "personal:read"]
```

Generate the hash on stdin so the password never lands in shell history:

```sh
printf '%s\n' 'choose-a-strong-password' | agenttalk-gateway hash-password
```

Microphone access and installation require HTTPS (or `127.0.0.1`), so put the
gateway behind a TLS reverse proxy for phones. Bearer tokens keep working
unchanged for CLI and desktop clients; the cookie is an additional way in.
Endpoints: `POST /v1/web/login` (rate limited per username), `GET /v1/web/me`,
`POST /v1/web/logout`.

While a call is connected, the document button attaches a TXT, MD or text PDF to
it. The gateway extracts a bounded amount of text, keeps it in memory for the
call only, and hands it to the backend agent as clearly labelled untrusted data
with the next request about it; the speech model never sees the document. PDFs
need poppler's `pdftotext`.

```toml
[voice.documents]
max_upload_bytes = 8388608      # per file (hard ceiling 32 MiB)
max_files_per_session = 4       # per call (hard ceiling 8)
max_extract_chars = 12000       # kept per document
max_total_chars = 30000         # carried by one delegated turn
max_pdf_pages = 40              # pages read from a PDF
extract_timeout_seconds = 10    # wall-clock cap on one extraction
pdftotext_bin = "pdftotext"     # use an absolute path under launchd, which has no PATH
```

## Wire Contract

See [docs/gateway-contract.md](docs/gateway-contract.md) for the full HTTP/SSE
and live WebSocket `v1` protocol shared with `agenttalk-voice`.

## Tests & Lint

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```

## License

MIT License. See [LICENSE](LICENSE).
