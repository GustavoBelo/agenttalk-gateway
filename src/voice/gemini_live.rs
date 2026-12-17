//! Gemini Live (`BidiGenerateContent`) dual-backend WebSocket client.
//! Supports both Vertex AI (OAuth2 ADC / Service Account, trial spend cap + expiry)
//! and Google AI Studio (API key, monthly spend cap) behind one voice engine.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_util::sync::CancellationToken;

use crate::config::{GeminiBackendKind, TokenPrincipal, VoiceEngineId};
use crate::server::GatewayState;
use crate::voice::delegation::{
    TranscriptRingBuffer, build_voice_system_prompt, execute_delegation,
};
use crate::voice::gcp_auth::GcpTokenProvider;
use crate::voice::meter::parse_usage_metadata;
use crate::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent, resample_pcm16_24k_to_16k};

#[derive(Debug, Clone)]
pub struct GeminiLiveParams {
    pub backend: GeminiBackendKind,
    pub session_id: String,
    pub language: String,
    pub output_sample_rate: u32,
    pub voice_name: String,
    pub display_name: String,
    pub persona: Option<String>,
}

struct CompletedToolCall {
    call_id: String,
    name: String,
    result_text: String,
}

fn build_setup_payload(
    state: &GatewayState,
    params: &GeminiLiveParams,
    resumption_handle: Option<&str>,
) -> Value {
    let gemini_cfg = &state.config.voice.gemini;
    let model = match params.backend {
        GeminiBackendKind::Vertex => gemini_cfg.vertex.resolved_model_resource(),
        GeminiBackendKind::AiStudio => gemini_cfg.ai_studio.model.clone(),
    };

    let system_prompt = build_voice_system_prompt(
        &params.display_name,
        &params.language,
        params.persona.as_deref(),
    );

    let mut session_resumption = json!({});
    if let Some(handle) = resumption_handle.filter(|h| !h.is_empty()) {
        session_resumption["handle"] = json!(handle);
    }

    let mut setup = json!({
        "model": model,
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": params.voice_name,
                    }
                }
            },
            "thinkingConfig": {
                "thinkingBudget": 0
            }
        },
        "systemInstruction": {
            "parts": [{ "text": system_prompt }]
        },
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "sessionResumption": session_resumption,
        "tools": [{
            "functionDeclarations": [{
                "name": "delegate_to_hermes",
                "description": "Delegate real user requests, lookups, actions, memory/file/calendar queries, or reasoning tasks to the backend agent.",
                "behavior": "NON_BLOCKING",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "request": {
                            "type": "STRING",
                            "description": "The user's complete request phrased naturally in their language."
                        },
                        "intent": {
                            "type": "STRING",
                            "enum": ["auto", "general", "personal_read"],
                            "description": "Classification hint; default to 'auto'."
                        },
                        "recent_context": {
                            "type": "STRING",
                            "description": "Optional brief spoken context needed to resolve pronouns or follow-ups."
                        }
                    },
                    "required": ["request"]
                }
            }]
        }]
    });

    if gemini_cfg.context_compression_trigger_tokens > 0
        && gemini_cfg.context_compression_target_tokens > 0
    {
        setup["contextWindowCompression"] = json!({
            "triggerTokens": gemini_cfg.context_compression_trigger_tokens,
            "slidingWindow": {
                "targetTokens": gemini_cfg.context_compression_target_tokens
            }
        });
    }

    json!({ "setup": setup })
}

async fn build_ws_request(
    state: &GatewayState,
    backend: GeminiBackendKind,
) -> Result<tokio_tungstenite::tungstenite::http::Request<()>, (String, u64)> {
    let gemini_cfg = &state.config.voice.gemini;
    match backend {
        GeminiBackendKind::AiStudio => {
            let api_key = gemini_cfg.ai_studio.api_key.trim();
            if api_key.is_empty() {
                return Err(("gemini_missing_credentials".into(), 900));
            }
            let mut req = gemini_cfg
                .ai_studio
                .endpoint
                .as_str()
                .into_client_request()
                .map_err(|e| (format!("gemini_invalid_endpoint: {e}"), 60))?;
            let header_val = HeaderValue::from_str(api_key)
                .map_err(|_| ("gemini_invalid_api_key".into(), 900))?;
            req.headers_mut().insert("x-goog-api-key", header_val);
            Ok(req)
        }
        GeminiBackendKind::Vertex => {
            // Fail-closed UTC cutoff and cumulative cap check before every Vertex request/reconnect.
            let snap = state
                .voice_meter
                .gemini_backend_spend(GeminiBackendKind::Vertex, &gemini_cfg.vertex.budget)
                .map_err(|_| ("vertex_meter_error".into(), 600))?;
            if snap.status == crate::voice::meter::SpendStatus::Expired {
                return Err(("vertex_trial_expired".into(), 900));
            }
            if snap.must_stop_active_session() {
                return Err(("vertex_credit_cap_reached".into(), 900));
            }

            let provider = GcpTokenProvider::new(gemini_cfg.vertex.clone());
            let access = provider
                .access_token()
                .await
                .map_err(|_| ("vertex_auth_error".into(), 900))?;
            let endpoint = gemini_cfg.vertex.resolved_endpoint();
            let mut req = endpoint
                .as_str()
                .into_client_request()
                .map_err(|e| (format!("vertex_invalid_endpoint: {e}"), 60))?;
            let bearer = format!("Bearer {}", access.token);
            let auth_val =
                HeaderValue::from_str(&bearer).map_err(|_| ("vertex_invalid_token".into(), 900))?;
            req.headers_mut().insert("authorization", auth_val);
            if let Some(ref qp) = access.quota_project
                && let Ok(val) = HeaderValue::from_str(qp)
            {
                req.headers_mut().insert("x-goog-user-project", val);
            }
            Ok(req)
        }
    }
}

fn classify_upstream_error(msg: &str) -> (String, u64) {
    let low = msg.to_ascii_lowercase();
    if low.contains("429")
        || low.contains("resource_exhausted")
        || low.contains("quota")
        || low.contains("spend")
    {
        ("gemini_quota_exceeded".into(), 900)
    } else if low.contains("1008")
        || low.contains("401")
        || low.contains("403")
        || low.contains("unauthenticated")
        || low.contains("permission")
    {
        ("gemini_auth_error".into(), 900)
    } else {
        ("gemini_upstream_error".into(), 60)
    }
}

/// Runs a Gemini Live session against the selected backend (`vertex` or `ai-studio`).
/// Transparently handles `GoAway` via 1× `sessionResumption`, meters every `usageMetadata`
/// frame in real time, and returns an `EngineExitReason` when finished or failing over.
pub async fn run_gemini_live_session(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    params: GeminiLiveParams,
    client_rx: &mut mpsc::Receiver<LiveClientEvent>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    transcript_buf: Arc<Mutex<TranscriptRingBuffer>>,
) -> EngineExitReason {
    let mut resumption_handle: Option<String> = None;
    let mut reconnected_once = false;
    let mut ready_emitted = false;
    let mut active_calls: HashMap<String, CancellationToken> = HashMap::new();
    let (tool_done_tx, mut tool_done_rx) = mpsc::channel::<CompletedToolCall>(16);

    loop {
        let ws_req = match build_ws_request(&state, params.backend).await {
            Ok(r) => r,
            Err((reason, cooldown)) => {
                cancel_active_calls(&mut active_calls);
                return EngineExitReason::Fallback {
                    reason,
                    cooldown_secs: cooldown,
                };
            }
        };

        let (ws_stream, _) = match connect_async(ws_req).await {
            Ok(pair) => pair,
            Err(err) => {
                let (reason, cooldown) = classify_upstream_error(&err.to_string());
                cancel_active_calls(&mut active_calls);
                return EngineExitReason::Fallback {
                    reason,
                    cooldown_secs: cooldown,
                };
            }
        };

        let (mut ws_write, mut ws_read) = ws_stream.split();
        let setup_msg = build_setup_payload(&state, &params, resumption_handle.as_deref());
        if ws_write
            .send(WsMessage::Text(setup_msg.to_string().into()))
            .await
            .is_err()
        {
            cancel_active_calls(&mut active_calls);
            return EngineExitReason::Fallback {
                reason: "gemini_setup_send_failed".into(),
                cooldown_secs: 60,
            };
        }

        let mut bot_speaking = false;
        let mut pending_hard_stop = false;
        let mut trigger_reconnect = false;
        let mut fallback_exit: Option<(String, u64)> = None;

        loop {
            tokio::select! {
                maybe_client = client_rx.recv() => {
                    match maybe_client {
                        None | Some(LiveClientEvent::Close) => {
                            cancel_active_calls(&mut active_calls);
                            let _ = ws_write.send(WsMessage::Close(None)).await;
                            return EngineExitReason::ClientClosed;
                        }
                        Some(LiveClientEvent::Ping) => {
                            let _ = server_tx.send(LiveServerEvent::Pong).await;
                        }
                        Some(LiveClientEvent::SwitchEngine { engine }) => {
                            cancel_active_calls(&mut active_calls);
                            let _ = ws_write.send(WsMessage::Close(None)).await;
                            return EngineExitReason::SwitchRequested { target: engine };
                        }
                        Some(LiveClientEvent::BargeIn) => {
                            cancel_active_calls(&mut active_calls);
                            bot_speaking = false;
                            let _ = server_tx.send(LiveServerEvent::PlaybackFlush).await;
                            let _ = server_tx.send(LiveServerEvent::State { state: "listening" }).await;
                        }
                        Some(LiveClientEvent::AudioChunk(pcm16)) => {
                            if pcm16.is_empty() {
                                continue;
                            }
                            let b64 = BASE64_STD.encode(&pcm16);
                            let msg = json!({
                                "realtimeInput": {
                                    "audio": {
                                        "mimeType": "audio/pcm;rate=16000",
                                        "data": b64
                                    }
                                }
                            });
                            if ws_write.send(WsMessage::Text(msg.to_string().into())).await.is_err() {
                                trigger_reconnect = true;
                                break;
                            }
                        }
                    }
                }

                maybe_tool = tool_done_rx.recv() => {
                    if let Some(done) = maybe_tool {
                        // Only deliver response if the tool call was not cancelled by barge-in.
                        if active_calls.remove(&done.call_id).is_some() {
                            let resp = json!({
                                "toolResponse": {
                                    "functionResponses": [{
                                        "id": done.call_id,
                                        "name": done.name,
                                        "response": { "result": done.result_text },
                                        "scheduling": "WHEN_IDLE"
                                    }]
                                }
                            });
                            if ws_write.send(WsMessage::Text(resp.to_string().into())).await.is_err() {
                                trigger_reconnect = true;
                                break;
                            }
                        }
                    }
                }

                maybe_ws = ws_read.next() => {
                    let Some(frame_res) = maybe_ws else {
                        trigger_reconnect = true;
                        break;
                    };
                    let frame = match frame_res {
                        Ok(f) => f,
                        Err(err) => {
                            let (reason, cooldown) = classify_upstream_error(&err.to_string());
                            if resumption_handle.is_some() && !reconnected_once && cooldown == 60 {
                                trigger_reconnect = true;
                            } else {
                                fallback_exit = Some((reason, cooldown));
                            }
                            break;
                        }
                    };

                    let text_payload = match frame {
                        WsMessage::Text(t) => t.to_string(),
                        WsMessage::Binary(b) => match String::from_utf8(b.to_vec()) {
                            Ok(s) => s,
                            Err(_) => continue,
                        },
                        WsMessage::Ping(p) => {
                            let _ = ws_write.send(WsMessage::Pong(p)).await;
                            continue;
                        }
                        WsMessage::Pong(_) => continue,
                        WsMessage::Close(cf) => {
                            let detail = cf
                                .as_ref()
                                .map(|c| format!("{} {}", c.code, c.reason))
                                .unwrap_or_default();
                            if detail.contains("1008")
                                || detail.to_ascii_lowercase().contains("quota")
                                || detail.to_ascii_lowercase().contains("resource_exhausted")
                            {
                                fallback_exit = Some(classify_upstream_error(&detail));
                            } else if resumption_handle.is_some() && !reconnected_once {
                                trigger_reconnect = true;
                            } else {
                                fallback_exit = Some(("gemini_ws_closed".into(), 60));
                            }
                            break;
                        }
                        WsMessage::Frame(_) => continue,
                    };

                    let Ok(val) = serde_json::from_str::<Value>(&text_payload) else {
                        continue;
                    };

                    // 1. Setup ack
                    if val.get("setupComplete").is_some() && !ready_emitted {
                        ready_emitted = true;
                        let budget = backend_budget(&state, params.backend);
                        let snap = state
                            .voice_meter
                            .gemini_backend_spend(params.backend, budget)
                            .ok();
                        let _ = server_tx
                            .send(LiveServerEvent::Ready {
                                engine: VoiceEngineId::GeminiLive,
                                backend: Some(params.backend),
                                output_sample_rate: params.output_sample_rate,
                                gemini_credit_remaining_usd: snap.as_ref().map(|s| s.remaining_usd),
                                gemini_credit_cap_usd: snap.as_ref().map(|s| s.hard_stop_usd),
                                gemini_credit_status: snap.as_ref().map(|s| s.status),
                            })
                            .await;
                        let _ = server_tx
                            .send(LiveServerEvent::State { state: "listening" })
                            .await;
                    }

                    // 2. Session resumption handle update
                    if let Some(res) = val.get("sessionResumptionUpdate") {
                        let resumable = res
                            .get("resumable")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        if resumable
                            && let Some(handle) = res.get("newHandle").and_then(Value::as_str)
                            && !handle.is_empty()
                        {
                            resumption_handle = Some(handle.to_string());
                        }
                    }

                    // 3. GoAway -> seamless 1x reconnect using stored resumption handle
                    if val.get("goAway").is_some() {
                        trigger_reconnect = true;
                        let _ = ws_write.send(WsMessage::Close(None)).await;
                        break;
                    }

                    // 4. Usage metadata -> real-time SQLite metering & hard stop
                    if let Some(usage_meta) = val.get("usageMetadata")
                        && let Some(tokens) = parse_usage_metadata(usage_meta)
                    {
                        let gemini_cfg = &state.config.voice.gemini;
                        let budget = backend_budget(&state, params.backend);
                        let model_label = match params.backend {
                            GeminiBackendKind::Vertex => gemini_cfg.vertex.model.as_str(),
                            GeminiBackendKind::AiStudio => gemini_cfg.ai_studio.model.as_str(),
                        };
                        if let Ok(snap) = state.voice_meter.record_gemini_usage(
                            params.backend,
                            &params.session_id,
                            model_label,
                            tokens,
                            &gemini_cfg.pricing,
                            gemini_cfg.safety_margin_multiplier,
                            budget,
                        ) {
                            let _ = server_tx
                                .send(LiveServerEvent::UsageUpdate {
                                    backend: params.backend,
                                    spent_usd: snap.spent_usd,
                                    remaining_usd: snap.remaining_usd,
                                    cap_usd: snap.hard_stop_usd,
                                    status: snap.status,
                                })
                                .await;
                            if snap.must_stop_active_session() {
                                if bot_speaking {
                                    pending_hard_stop = true;
                                } else {
                                    fallback_exit = Some(("gemini_credit_cap_reached".into(), 900));
                                    break;
                                }
                            }
                        }
                    }

                    // 5. Server content (audio chunks, transcriptions, barge-in interruption, turn completion)
                    if let Some(sc) = val.get("serverContent") {
                        if sc.get("interrupted").and_then(Value::as_bool).unwrap_or(false) {
                            bot_speaking = false;
                            cancel_active_calls(&mut active_calls);
                            let _ = server_tx.send(LiveServerEvent::PlaybackFlush).await;
                            let _ = server_tx
                                .send(LiveServerEvent::State { state: "listening" })
                                .await;
                        }

                        if let Some(txt) = sc
                            .get("inputTranscription")
                            .and_then(|v| v.get("text"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            {
                                let mut buf = transcript_buf.lock().expect("transcript buf");
                                buf.push("user", txt);
                            }
                            let _ = server_tx
                                .send(LiveServerEvent::Transcript {
                                    role: "user".into(),
                                    text: txt.to_string(),
                                    is_final: true,
                                })
                                .await;
                        }

                        if let Some(txt) = sc
                            .get("outputTranscription")
                            .and_then(|v| v.get("text"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            {
                                let mut buf = transcript_buf.lock().expect("transcript buf");
                                buf.push("assistant", txt);
                            }
                            let _ = server_tx
                                .send(LiveServerEvent::Transcript {
                                    role: "assistant".into(),
                                    text: txt.to_string(),
                                    is_final: true,
                                })
                                .await;
                        }

                        if let Some(parts) = sc
                            .get("modelTurn")
                            .and_then(|mt| mt.get("parts"))
                            .and_then(Value::as_array)
                        {
                            for part in parts {
                                let Some(inline) = part.get("inlineData") else {
                                    continue;
                                };
                                let mime = inline
                                    .get("mimeType")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                if !mime.starts_with("audio/pcm") {
                                    continue;
                                }
                                let Some(data_b64) = inline.get("data").and_then(Value::as_str)
                                else {
                                    continue;
                                };
                                let Ok(pcm24) = BASE64_STD.decode(data_b64.as_bytes()) else {
                                    continue;
                                };
                                if !bot_speaking {
                                    bot_speaking = true;
                                    let _ = server_tx
                                        .send(LiveServerEvent::State { state: "speaking" })
                                        .await;
                                }
                                let out_pcm = if params.output_sample_rate == 16_000 {
                                    resample_pcm16_24k_to_16k(&pcm24)
                                } else {
                                    pcm24
                                };
                                let _ = server_tx.send(LiveServerEvent::AudioChunk(out_pcm)).await;
                            }
                        }

                        if sc.get("turnComplete").and_then(Value::as_bool).unwrap_or(false) {
                            bot_speaking = false;
                            let _ = server_tx
                                .send(LiveServerEvent::State { state: "listening" })
                                .await;
                            if pending_hard_stop {
                                fallback_exit = Some(("gemini_credit_cap_reached".into(), 900));
                                break;
                            }
                        }
                    }

                    // 6. Tool call -> NON_BLOCKING delegation to backend agent
                    if let Some(fcalls) = val
                        .get("toolCall")
                        .and_then(|tc| tc.get("functionCalls"))
                        .and_then(Value::as_array)
                    {
                        for call in fcalls {
                            let call_id = call
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let name = call
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("delegate_to_hermes")
                                .to_string();
                            if call_id.is_empty() {
                                continue;
                            }
                            let args = call.get("args").cloned().unwrap_or_else(|| json!({}));
                            let request_text = args
                                .get("request")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let intent = args
                                .get("intent")
                                .and_then(Value::as_str)
                                .unwrap_or("auto")
                                .to_string();
                            let explicit_ctx = args
                                .get("recent_context")
                                .and_then(Value::as_str)
                                .map(str::to_string);

                            let recent_ctx = explicit_ctx.or_else(|| {
                                transcript_buf
                                    .lock()
                                    .expect("transcript buf")
                                    .recent_context_block(3, &params.language)
                            });

                            let _ = server_tx
                                .send(LiveServerEvent::State {
                                    state: "processing",
                                })
                                .await;

                            let cancel = CancellationToken::new();
                            active_calls.insert(call_id.clone(), cancel.clone());

                            let st = Arc::clone(&state);
                            let princ = principal.clone();
                            let sid = params.session_id.clone();
                            let lang = params.language.clone();
                            let done_tx = tool_done_tx.clone();
                            tokio::spawn(async move {
                                let outcome = execute_delegation(
                                    st,
                                    &princ,
                                    &sid,
                                    &request_text,
                                    &intent,
                                    recent_ctx.as_deref(),
                                    &lang,
                                    cancel,
                                    None,
                                )
                                .await;
                                let result_text = outcome.to_voice_response_text(&lang);
                                let _ = done_tx
                                    .send(CompletedToolCall {
                                        call_id,
                                        name,
                                        result_text,
                                    })
                                    .await;
                            });
                        }
                    }

                    // 7. Tool call cancellation (barge-in cancels running adapter subprocess)
                    if let Some(ids) = val
                        .get("toolCallCancellation")
                        .and_then(|c| c.get("ids"))
                        .and_then(Value::as_array)
                    {
                        for id_val in ids {
                            if let Some(id) = id_val.as_str()
                                && let Some(tok) = active_calls.remove(id)
                            {
                                tok.cancel();
                            }
                        }
                    }
                }
            }
        }

        if let Some((reason, cooldown_secs)) = fallback_exit {
            cancel_active_calls(&mut active_calls);
            let _ = ws_write.send(WsMessage::Close(None)).await;
            return EngineExitReason::Fallback {
                reason,
                cooldown_secs,
            };
        }

        if trigger_reconnect && resumption_handle.is_some() && !reconnected_once {
            reconnected_once = true;
            continue;
        }

        cancel_active_calls(&mut active_calls);
        return EngineExitReason::Fallback {
            reason: "gemini_connection_lost".into(),
            cooldown_secs: 60,
        };
    }
}

fn backend_budget(
    state: &GatewayState,
    backend: GeminiBackendKind,
) -> &crate::config::SpendBudgetConfig {
    match backend {
        GeminiBackendKind::Vertex => &state.config.voice.gemini.vertex.budget,
        GeminiBackendKind::AiStudio => &state.config.voice.gemini.ai_studio.budget,
    }
}

fn cancel_active_calls(active_calls: &mut HashMap<String, CancellationToken>) {
    for (_, tok) in active_calls.drain() {
        tok.cancel();
    }
}
