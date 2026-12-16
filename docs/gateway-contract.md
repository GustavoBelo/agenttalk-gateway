# AgentTalk Gateway HTTP/SSE Contract (`v1`)

This document defines the wire protocol between `agenttalk-gateway` and clients
such as `agenttalk-voice`, terminal utilities, desktop overlays, or third-party
voice frontends.

## Transport & Authentication

- Base URL: configured on the client (for example `AGENTTALK_GATEWAY_URL=http://127.0.0.1:8787`).
- Authentication: `Authorization: Bearer <token>` on every `/v1/*` endpoint.
  `GET /healthz` is unauthenticated.
- Each bearer token is mapped **server-side** to:
  - `client_id` and `subject` (caller identity)
  - `channel` (isolated channel namespace, e.g. `voice-desktop`, `cli`)
  - `agent` (server-side logical agent name; the client never selects a raw
    backend profile or filesystem path)
  - `scopes` (e.g. `session:chat`, `personal:read`, `context:share`)
  - `allowed_context_sources` (optional list of channels whose authorized
    context summaries may be shared into this channel)

### Error envelope

All non-2xx responses return JSON:

```json
{
  "error": {
    "code": "permission_denied",
    "message": "Personal read access is not authorized for this token.",
    "required_scope": "personal:read"
  }
}
```

Standard error codes:

| HTTP | `error.code`              | Meaning                                                    |
|------|---------------------------|------------------------------------------------------------|
| 400  | `bad_request`             | Malformed JSON or missing required field                   |
| 401  | `unauthorized`            | Missing or invalid bearer token                            |
| 403  | `permission_denied`       | Missing scope, cross-channel access, or unapproved context |
| 404  | `not_found`               | Unknown route or unknown session                           |
| 409  | `turn_in_progress`        | Another turn is already running on this session            |
| 501  | `interrupt_not_supported` | Active adapter does not support turn interruption          |
| 502  | `adapter_error`           | Upstream agent adapter failed                              |

## Endpoints

### `GET /healthz`

Unauthenticated liveness probe.

```json
{
  "status": "ok",
  "service": "agenttalk-gateway",
  "version": "0.1.0",
  "adapters": ["hermes", "mock"]
}
```

### `GET /v1/capabilities`

Returns the authenticated caller's effective channel, scopes, and feature flags.

```json
{
  "version": "v1",
  "channel": "voice-desktop",
  "agent": "assistant",
  "scopes": ["session:chat", "personal:read"],
  "features": {
    "streaming_sse": true,
    "interrupt": true,
    "resume": true,
    "personal_read": true,
    "shared_context": false
  }
}
```

### `POST /v1/sessions`

Opens a new session or resumes an existing session owned by the same
`(subject, channel)`.

Request:

```json
{
  "channel": "voice-desktop",
  "session_id": null,
  "resume": false,
  "title": "Desktop voice session",
  "shared_context": {
    "from_channels": []
  }
}
```

Rules:

- `channel` is optional and defaults to the token's bound channel. Passing a
  different channel returns `403 permission_denied`.
- Setting `resume: true` with `session_id` resumes that session only if it
  belongs to the caller's `(subject, channel)` and is active. Cross-channel
  resume attempts return `403 permission_denied`.
- Requesting `shared_context.from_channels` requires `context:share` and every
  named channel must be listed in the token's server-side
  `allowed_context_sources`.

Response (`201 Created` for new, `200 OK` for resumed):

```json
{
  "session_id": "sess_019f...",
  "channel": "voice-desktop",
  "agent": "assistant",
  "status": "active",
  "resumed": false,
  "supports_interrupt": true,
  "scopes": ["session:chat", "personal:read"],
  "shared_context_channels": [],
  "created_at": "2026-12-16T21:55:00Z",
  "updated_at": "2026-12-16T21:55:00Z"
}
```

### `GET /v1/sessions/{session_id}`

Returns metadata for an existing session belonging to the caller's
`(subject, channel)`, including `turn_count` and `active_turn_id`.

### `POST /v1/sessions/{session_id}/turns`

Sends transcribed speech (or text) to the session and receives the agent's
reply.

Request:

```json
{
  "text": "What is on my schedule today?",
  "intent": "auto",
  "stream": false,
  "client_turn_id": "optional-client-id"
}
```

- `intent`: `"auto"` (default), `"general"`, or `"personal_read"`.
- When `intent == "personal_read"`, or when `intent == "auto"` and the gateway's
  policy classifier detects a personal-data query, the caller **must** hold the
  `personal:read` scope; otherwise the gateway refuses immediately with
  `403 permission_denied` without invoking personal tools.

#### Non-streaming response (`stream: false`, `Accept: application/json`)

```json
{
  "turn_id": "turn_019f...",
  "session_id": "sess_019f...",
  "status": "completed",
  "text": "You have two meetings today...",
  "sensitivity": "personal",
  "interrupted": false,
  "duration_ms": 1420
}
```

Clients like `agenttalk-voice` can inspect `sensitivity` (`"general"` vs
`"personal"`) to guarantee local TTS synthesis for personal replies.

#### Streaming response (`stream: true` or `Accept: text/event-stream`)

Returns `Content-Type: text/event-stream` with SSE events:

- `event: turn.started` — `{"turn_id": "...", "session_id": "...", "sensitivity": "general"}`
- `event: text.delta` — `{"turn_id": "...", "text": "Hello"}`
- `event: tool.started` — `{"turn_id": "...", "tool": "memory"}`
- `event: turn.completed` — `{"turn_id": "...", "session_id": "...", "status": "completed", "text": "...", "sensitivity": "general", "interrupted": false, "duration_ms": 1420}`
- `event: turn.interrupted` — `{"turn_id": "...", "session_id": "...", "status": "interrupted", "text": "...", "interrupted": true, "duration_ms": 410}`
- `event: turn.error` — `{"turn_id": "...", "code": "adapter_error", "message": "..."}`

### `POST /v1/sessions/{session_id}/interrupt`

Interrupts an active turn when the adapter supports interruption.

Optional request body:

```json
{
  "turn_id": "turn_019f...",
  "reason": "barge_in"
}
```

Response (`200 OK`):

```json
{
  "session_id": "sess_019f...",
  "turn_id": "turn_019f...",
  "interrupted": true,
  "supported": true,
  "status": "interrupted"
}
```

If no turn is active, returns `200 OK` with `"interrupted": false, "status": "idle"`.
If the adapter does not support interruption, returns `501 Not Implemented` with
`"supported": false`.

### `DELETE /v1/sessions/{session_id}`

Interrupts any active turn and closes the session.

```json
{
  "session_id": "sess_019f...",
  "status": "closed"
}
```
