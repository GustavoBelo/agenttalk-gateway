//! Authenticated WebSocket bridge `GET /v1/sessions/{session_id}/live`.
//! Streams binary PCM16LE audio and JSON control frames between voice clients and live engines.

use std::sync::Arc;

use axum::extract::ws::rejection::WebSocketUpgradeRejection;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::auth::{ApiError, require_same_origin, require_scope, require_session_ownership};
use crate::config::{TokenPrincipal, VoiceEngineId};
use crate::server::GatewayState;
use crate::voice::{LiveClientEvent, LiveServerEvent};

#[derive(Debug, Default, Deserialize)]
pub struct LiveQueryParams {
    pub engine: Option<String>,
    pub output_rate: Option<u32>,
    pub language: Option<String>,
}

pub async fn handle_live_ws(
    State(state): State<Arc<GatewayState>>,
    Path(session_id): Path<String>,
    Query(query): Query<LiveQueryParams>,
    headers: HeaderMap,
    ws: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Result<impl IntoResponse, ApiError> {
    let principal = state.authenticate_request(&headers)?;
    if headers.get(axum::http::header::AUTHORIZATION).is_none() {
        require_same_origin(&headers, true)?;
    }
    require_scope(&principal, "session:chat", None)?;

    let record = state
        .store
        .get_session(&session_id)
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found", "Session not found."))?;
    require_session_ownership(&principal, &record.subject, &record.channel)?;
    if record.status != "active" {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "session_closed",
            "Session is closed.",
        ));
    }

    let output_rate = match query.output_rate.unwrap_or(24_000) {
        16_000 => 16_000,
        24_000 => 24_000,
        other => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "bad_request",
                format!("Unsupported output_rate '{other}' (expected 16000 or 24000)."),
            ));
        }
    };

    let requested_engine = query
        .engine
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto")
        .to_ascii_lowercase();
    if requested_engine != "auto" && VoiceEngineId::parse(&requested_engine).is_none() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "bad_request",
            format!("Unknown voice engine '{requested_engine}'."),
        ));
    }

    // Refuse explicit gemini-live requests pre-flight if credit is exhausted rather than spending over cap.
    if requested_engine == "gemini-live" {
        let now = chrono::Utc::now();
        let available = state
            .voice_meter
            .select_gemini_backend_at(&state.config.voice.gemini, now)
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "store_error",
                    e.to_string(),
                )
            })?;
        if available.is_none() {
            return Err(ApiError::new(
                StatusCode::PAYMENT_REQUIRED,
                "credit_exhausted",
                "Gemini Live credit cap reached or no Gemini backend is configured.",
            ));
        }
    }

    let language = query
        .language
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| state.config.voice.default_language.clone());

    let speaker_name = principal
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&record.subject)
        .to_string();

    let ws = ws.map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "Expected WebSocket upgrade request.",
        )
    })?;

    Ok(ws.on_upgrade(move |socket| {
        run_live_bridge(
            state,
            principal,
            session_id,
            speaker_name,
            requested_engine,
            output_rate,
            language,
            socket,
        )
    }))
}

/// Closes the session's document and dispatch state whenever the bridge ends, including when the bridge task is
/// dropped without running to completion (client disconnect, server shutdown).
struct DocumentSlot<'a> {
    state: &'a GatewayState,
    session_id: String,
    doc_generation: u64,
    dispatch_generation: Option<u64>,
    confirm_generation: u64,
}

impl Drop for DocumentSlot<'_> {
    fn drop(&mut self) {
        self.state
            .session_documents
            .end(&self.session_id, self.doc_generation);
        if let Some(generation) = self.dispatch_generation {
            self.state.coding_dispatch.end(&self.session_id, generation);
        }
        self.state
            .confirmations
            .end_live(&self.session_id, self.confirm_generation);
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_live_bridge(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    session_id: String,
    speaker_name: String,
    requested_engine: String,
    output_sample_rate: u32,
    language: String,
    socket: WebSocket,
) {
    // Documents the client attaches during the call live exactly as long as this bridge.
    let doc_generation =
        state
            .session_documents
            .begin(&session_id, &principal.subject, &principal.channel);
    // Only a logged-in web user on the allowlist gets coding dispatch; the slot's Drop ends it.
    let dispatch_generation = state.coding_dispatch.begin(&session_id, &principal);

    let (mut ws_tx, mut ws_rx) = socket.split();
    let (client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(128);
    let (server_tx, mut server_rx) = mpsc::channel::<LiveServerEvent>(128);
    let confirm_generation = state
        .confirmations
        .begin_live(&session_id, server_tx.clone());
    let _document_slot = DocumentSlot {
        state: &state,
        session_id: session_id.clone(),
        doc_generation,
        dispatch_generation,
        confirm_generation,
    };

    // Pump incoming client WebSocket frames into LiveClientEvent channel
    let reader_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = ws_rx.next().await {
            match msg {
                Message::Binary(bytes) => {
                    if client_tx
                        .send(LiveClientEvent::AudioChunk(bytes.to_vec()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                Message::Text(text) => {
                    if let Ok(val) = serde_json::from_str::<Value>(&text) {
                        let ev = match val.get("type").and_then(Value::as_str).unwrap_or("") {
                            "barge_in" => Some(LiveClientEvent::BargeIn),
                            "ping" => Some(LiveClientEvent::Ping),
                            "engine.switch" => val.get("engine").and_then(Value::as_str).map(|e| {
                                LiveClientEvent::SwitchEngine {
                                    engine: e.to_string(),
                                }
                            }),
                            _ => None,
                        };
                        if let Some(e) = ev
                            && client_tx.send(e).await.is_err()
                        {
                            break;
                        }
                    }
                }
                Message::Close(_) => {
                    let _ = client_tx.send(LiveClientEvent::Close).await;
                    break;
                }
                Message::Ping(_) | Message::Pong(_) => {}
            }
        }
        let _ = client_tx.send(LiveClientEvent::Close).await;
    });

    // Pump outgoing LiveServerEvent channel into WebSocket frames
    let writer_task = tokio::spawn(async move {
        let mut close_normal = false;
        while let Some(ev) = server_rx.recv().await {
            let is_local_fallback = matches!(
                &ev,
                LiveServerEvent::EngineFallback { to, .. } if to == "local-cascade"
            );
            let send_res = match ev {
                LiveServerEvent::AudioChunk(pcm) => ws_tx.send(Message::Binary(pcm.into())).await,
                other => {
                    if let Some(json_val) = other.to_control_json() {
                        ws_tx.send(Message::Text(json_val.to_string().into())).await
                    } else {
                        Ok(())
                    }
                }
            };
            if send_res.is_err() {
                break;
            }
            if is_local_fallback {
                close_normal = true;
                break;
            }
        }
        if close_normal {
            let _ = ws_tx
                .send(Message::Close(Some(CloseFrame {
                    code: 1000,
                    reason: "fallback to local-cascade".into(),
                })))
                .await;
        }
    });

    state
        .voice_orchestrator
        .run_session(
            Arc::clone(&state),
            principal,
            &session_id,
            &speaker_name,
            &requested_engine,
            output_sample_rate,
            &language,
            &mut client_rx,
            &server_tx,
        )
        .await;

    drop(server_tx);
    let _ = writer_task.await;
    reader_task.abort();
}
