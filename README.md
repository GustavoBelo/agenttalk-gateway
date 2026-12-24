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

### Text inbox, notifications and link cards

The PWA has a second tab with the user's persistent text inbox (stored per
`subject` in SQLite, newest 500 kept). It works with the keyboard as well as with
the microphone: `POST /v1/web/messages` sends text to the user's agent and returns
the reply. An agent can also write to the inbox on its own:

- `POST /v1/notify` takes `{ "text", "title"?, "subject"?, "cards"? }` with
  `Authorization: Bearer <token>`. The token needs the `notify:send` scope (valid
  for `[[tokens]]` only, never for a browser session). `subject` defaults to the
  token's own and may name another configured web user.
- A card is `{ "title", "subtitle"?, "url", "kind": "waze" | "maps" | "tel" | "link" }`.
  URLs are checked against an allowlist per kind (`https://`, `waze://`, `tel:`,
  `geo:`); `javascript:`, `data:`, `file:` and plain `http://` are rejected.
- `scripts/agenttalk-notify.py` is a zero-dependency helper for a Hermes agent
  (`AGENTTALK_URL` and `AGENTTALK_TOKEN`), also importable as `notify()`.

```sh
agenttalk-notify.py "Leave now to arrive on time." \
  --waze "Open in Waze::-23.5505,-46.6333" --tel "Call::+5511999990000"
```

Web Push (optional) notifies subscribed devices when a message arrives:

```sh
agenttalk-gateway vapid-keys --out-dir ./keys   # prints the [web.push] block
```

```toml
[web.push]
enabled = true
vapid_private_key_file = "keys/vapid.key"       # mode 0600
subject = "mailto:ops@example.com"              # contact for push services
```

Subscriptions (`POST /v1/web/push/subscriptions`) must use `https://` push-service
hosts: loopback, private and link-local addresses are refused (and re-checked when
a push is sent), and logging out removes the browser's subscription. The PWA also
keeps the screen awake during a call.

### Link cards during a call

On a logged-in web voice session the live model can put a tappable card on
screen at once (`show_link` with `title`, `url`, optional `text` and `kind`
`waze|maps|tel|link`; on Codex realtime, a handoff marked
`SHOW_LINK <kind> | <title> | <url, place or lat,lon> | <text>`). For `waze` and
`maps` the url may be a place or `lat,lon`, and for `tel` a number. The card goes
through the same URL allowlist as `/v1/notify`, is stored in the user's inbox and
reaches the open PWA as a `link.card` frame, without Web Push.

### Voice coding dispatch (plan, then spoken approval)

Off by default. When enabled, the live voice model gets one extra capability:
*preparing* a coding task (`dispatch_coding_plan`; on Codex realtime, a handoff
marked `CODING_PLAN <project> | <title> | <prompt>`). The gateway signs
(`X-AgentTalk-Signature: sha256=<HMAC-SHA256 of the body>`) and POSTs a
`coding.plan` event to your webhook and holds the task as the session's single
pending approval. It runs only when the **user's own transcribed speech** on a
logged-in web voice session contains the magic phrase; the gateway then sends
`coding.execute` for that same `dispatch_id`, once. The model has no tool for the
second step, never receives the phrase, and assistant speech never counts.

```toml
[voice.coding_dispatch]
enabled = true
webhook_url = "https://hooks.example.com/coding"   # https, or http to localhost
hmac_secret_file = "coding.secret"                 # mode 0600; or hmac_secret_env
magic_phrase_sha256 = "<output of hash-phrase>"
allowed_projects = ["api", "web"]
allowed_subjects = ["alice"]
approval_ttl_secs = 300                            # default; max 3600
```

```sh
printf '%s\n' 'your private phrase' | agenttalk-gateway hash-phrase
```

Only the SHA-256 of the normalized phrase (lowercase, accents folded, punctuation
ignored) is stored. The gateway hashes every window of 1 to 6 consecutive spoken
words and compares in constant time, so "ok, go ahead, *phrase*, thanks" works
while the phrase stays unrecoverable from the config. Use 3 to 6 plain words:
speech-to-text must be able to spell them back the same way each time. Webhook
payloads: `{ event, dispatch_id, project, title, prompt, subject, mode, issued_at }`.
Verify the signature over the raw body and reject stale `issued_at` values.

### Action confirmations (ordinary and strong)

Backend approval requests (`approval.request` SSE events) pause the turn until
the human answers by voice, chat text, or tapping Confirm in the PWA. Descriptions
starting with `[strong] ` mark grave actions (the prefix is stripped before reaching
the model or UI): on voice they require the spoken phrase configured in
`[voice.coding_dispatch].magic_phrase_sha256` (parsed even when coding dispatch is
off) or a web tap; in text chat only a logged-in cookie session may approve them.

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
