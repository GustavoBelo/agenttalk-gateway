//! Authenticated WebSocket bridge `GET /v1/sessions/{session_id}/live`.
//! Streams binary PCM16LE audio and JSON control frames between voice clients and live engines.

use std::sync::{Arc, Mutex};

use axum::extract::ws::rejection::WebSocketUpgradeRejection;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::auth::{ApiError, require_scope, require_session_ownership};
use crate::config::{GeminiBackendKind, TokenPrincipal, VoiceEngineId};
use crate::server::GatewayState;
use crate::voice::delegation::TranscriptRingBuffer;
use crate::voice::gemini_live::{GeminiLiveParams, run_gemini_live_session};
use crate::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent};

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
    let auth_header = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    let principal = state.authenticator.authenticate(auth_header)?;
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
            requested_engine,
            output_rate,
            language,
            socket,
        )
    }))
}

async fn run_live_bridge(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    session_id: String,
    requested_engine: String,
    output_sample_rate: u32,
    language: String,
    socket: WebSocket,
) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(128);
    let (server_tx, mut server_rx) = mpsc::channel::<LiveServerEvent>(128);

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

    let transcript_buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(6)));

    // Run Gemini dual-backend failover loop (PR 1.3); full multi-engine EngineOrchestrator
    // (Gemini -> Codex Live -> local-cascade) plugs in here in PR 3.2.
    run_gemini_stage(
        state,
        principal,
        &session_id,
        &requested_engine,
        output_sample_rate,
        &language,
        &mut client_rx,
        &server_tx,
        transcript_buf,
    )
    .await;

    drop(server_tx);
    let _ = writer_task.await;
    reader_task.abort();
}

#[allow(clippy::too_many_arguments)]
async fn run_gemini_stage(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    session_id: &str,
    requested_engine: &str,
    output_sample_rate: u32,
    language: &str,
    client_rx: &mut mpsc::Receiver<LiveClientEvent>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    transcript_buf: Arc<Mutex<TranscriptRingBuffer>>,
) {
    let agent_cfg = &state.config.agents[&principal.agent];

    if requested_engine == "local-cascade" {
        let _ = server_tx
            .send(LiveServerEvent::EngineFallback {
                from: "none".into(),
                to: "local-cascade".into(),
                reason: "requested_local_cascade".into(),
            })
            .await;
        return;
    }

    if !agent_cfg.voice.allow_cloud_personal && principal.has_scope("personal:read") {
        let _ = server_tx
            .send(LiveServerEvent::EngineFallback {
                from: "gemini-live".into(),
                to: "local-cascade".into(),
                reason: "cloud_personal_disabled".into(),
            })
            .await;
        return;
    }

    let gemini_cfg = &state.config.voice.gemini;
    if !gemini_cfg.enabled {
        let _ = server_tx
            .send(LiveServerEvent::EngineFallback {
                from: "gemini-live".into(),
                to: "local-cascade".into(),
                reason: "gemini_disabled".into(),
            })
            .await;
        return;
    }

    let display_name = agent_cfg
        .voice
        .display_name
        .clone()
        .unwrap_or_else(|| agent_cfg.name.clone());
    let voice_name = agent_cfg
        .voice
        .gemini_voice
        .clone()
        .unwrap_or_else(|| gemini_cfg.voice.clone());

    let mut last_reason = "gemini_credit_cap_reached".to_string();
    let mut tried_any = false;
    let backend_order = gemini_cfg.backend_order.clone();

    for (idx, backend) in backend_order.iter().copied().enumerate() {
        let (configured, budget) = match backend {
            GeminiBackendKind::Vertex => {
                (gemini_cfg.vertex.is_configured(), &gemini_cfg.vertex.budget)
            }
            GeminiBackendKind::AiStudio => (
                gemini_cfg.ai_studio.is_configured(),
                &gemini_cfg.ai_studio.budget,
            ),
        };
        if !configured {
            continue;
        }
        let now = chrono::Utc::now();
        let Ok(snap) = state
            .voice_meter
            .gemini_backend_spend_at(backend, budget, now)
        else {
            continue;
        };
        if !snap.can_start_session() {
            last_reason = if snap.status == crate::voice::meter::SpendStatus::Expired {
                format!("{}_trial_expired", backend.as_str())
            } else {
                format!("{}_credit_cap_reached", backend.as_str())
            };
            continue;
        }

        tried_any = true;
        let params = GeminiLiveParams {
            backend,
            session_id: session_id.to_string(),
            language: language.to_string(),
            output_sample_rate,
            voice_name: voice_name.clone(),
            display_name: display_name.clone(),
            persona: agent_cfg.voice.system_persona.clone(),
        };

        let exit = run_gemini_live_session(
            Arc::clone(&state),
            principal.clone(),
            params,
            client_rx,
            server_tx,
            Arc::clone(&transcript_buf),
        )
        .await;

        match exit {
            EngineExitReason::ClientClosed => return,
            EngineExitReason::SwitchRequested { target } => {
                let _ = server_tx
                    .send(LiveServerEvent::EngineFallback {
                        from: "gemini-live".into(),
                        to: target,
                        reason: "client_switch_requested".into(),
                    })
                    .await;
                return;
            }
            EngineExitReason::Fallback { reason, .. } => {
                last_reason = reason;
                // If another Gemini backend remains (e.g. vertex -> ai-studio), notify meta and continue.
                let has_next_gemini = backend_order[idx + 1..].iter().any(|&next_b| {
                    let (ok, b_cfg) = match next_b {
                        GeminiBackendKind::Vertex => {
                            (gemini_cfg.vertex.is_configured(), &gemini_cfg.vertex.budget)
                        }
                        GeminiBackendKind::AiStudio => (
                            gemini_cfg.ai_studio.is_configured(),
                            &gemini_cfg.ai_studio.budget,
                        ),
                    };
                    ok && state
                        .voice_meter
                        .gemini_backend_spend_at(next_b, b_cfg, chrono::Utc::now())
                        .is_ok_and(|s| s.can_start_session())
                });
                if has_next_gemini {
                    let _ = server_tx
                        .send(LiveServerEvent::Meta(json!({
                            "type": "meta",
                            "engine": "gemini-live",
                            "backend_from": backend.as_str(),
                            "fallback_reason": last_reason,
                        })))
                        .await;
                    continue;
                }
            }
        }
    }

    if !tried_any && last_reason == "gemini_credit_cap_reached" {
        last_reason = "no_live_engine_available".into();
    }

    let _ = server_tx
        .send(LiveServerEvent::EngineFallback {
            from: "gemini-live".into(),
            to: "local-cascade".into(),
            reason: last_reason,
        })
        .await;
}
