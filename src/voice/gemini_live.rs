//! Gemini Live (`BidiGenerateContent`) dual-backend WebSocket client.
//! Supports both Vertex AI (OAuth2 ADC / Service Account, trial spend cap + expiry)
//! and Google AI Studio (API key, monthly spend cap) behind one voice engine.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::{Instant, MissedTickBehavior};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_util::sync::CancellationToken;

use crate::config::{DelegationDepth, GeminiBackendKind, TokenPrincipal, VoiceEngineId};
use crate::confirm::{ConfirmRegistry, SpeechConfirmCheck};
use crate::server::GatewayState;
use crate::voice::coding_dispatch::{self, CODING_PLAN_TOOL, CODING_STATUS_TOOL, SessionDispatch};
use crate::voice::delegation::{
    DelegationOutcome, TranscriptRingBuffer, build_voice_system_prompt, execute_delegation,
};
use crate::voice::gcp_auth::GcpTokenProvider;
use crate::voice::meter::{
    BackendSpendSnapshot, GeminiUsageTokens, SpendStatus, parse_usage_metadata,
};
use crate::voice::show_link;
use crate::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent, resample_pcm16_24k_to_16k};

#[derive(Debug, Clone)]
pub struct GeminiLiveParams {
    pub backend: GeminiBackendKind,
    pub session_id: String,
    pub language: String,
    pub output_sample_rate: u32,
    pub voice_name: String,
    pub display_name: String,
    pub speaker_name: Option<String>,
    pub persona: Option<String>,
}

struct CompletedToolCall {
    call_id: String,
    name: String,
    result_text: String,
    needs_confirmation: bool,
}

fn build_setup_payload(
    state: &GatewayState,
    params: &GeminiLiveParams,
    speaker_name: &str,
    resumption_handle: Option<&str>,
    web_session: bool,
    prior_context: Option<&str>,
) -> Value {
    let gemini_cfg = &state.config.voice.gemini;
    let model = match params.backend {
        GeminiBackendKind::Vertex => gemini_cfg.vertex.resolved_model_resource(),
        GeminiBackendKind::AiStudio => gemini_cfg.ai_studio.model.clone(),
    };

    let coding = state.coding_dispatch.get(&params.session_id);
    let mut system_prompt = build_voice_system_prompt(
        &params.display_name,
        &params.language,
        params.persona.as_deref(),
        Some(speaker_name),
    );
    // A fresh Gemini session after a dropped connection or an engine switch: without this the
    // model would greet the user as if the call had just started.
    if let Some(prior) = prior_context {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(if crate::voice::delegation::is_portuguese(&params.language) {
            "RETOMADA:\nEsta ligação continua uma conexão anterior que caiu. Abaixo está o fim da \
             conversa até então. Continue de onde parou, sem cumprimentar de novo e sem repetir o \
             que já foi dito.\n"
        } else {
            "RESUMED CALL:\nThis call continues an earlier connection that dropped. Below is the \
             end of the conversation so far. Carry on from there without greeting again or \
             repeating what was already said.\n"
        });
        system_prompt.push_str(prior);
    }
    // Cards land in a web user's inbox; elsewhere the tool could only fail.
    if web_session {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&show_link::prompt_addendum(&params.language, false));
    }
    if let Some(dispatch) = &coding {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&coding_dispatch::prompt_addendum(
            &params.language,
            dispatch.allowed_projects(),
            false,
        ));
    }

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
                "description": "Delegate to the backend agent only what needs the household's own data or tools: calendar, reminders, tasks, memory, files, weather, current information, an action, or multi-step planning, long analysis or writing. Never for greetings, small talk, general knowledge, curiosities or simple math: answer those yourself. Choose depth \"deep\" only for multi-step planning, long analysis or hard reasoning; use \"quick\" (the default) for lookups, simple actions and CRUD such as adding an item to an inventory.",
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
                        },
                        "with_documents": {
                            "type": "BOOLEAN",
                            "description": "Set true whenever the user refers to a document they attached \
                                from the app during this call (to read, summarize, compare or \
                                extract from it). Only the backend agent receives the document text."
                        },
                        "depth": {
                            "type": "STRING",
                            "enum": ["quick", "deep"],
                            "description": "How much work the request needs. 'deep' only for multi-step planning, long analysis or hard reasoning; 'quick' (default) for lookups, simple actions and CRUD such as adding an item to an inventory."
                        }
                    },
                    "required": ["request"]
                }
            }]
        }]
    });

    if web_session {
        setup["tools"][0]["functionDeclarations"]
            .as_array_mut()
            .expect("function declarations")
            .push(show_link::tool_declaration());
    }

    // Stage 1 + read-only status: the model can prepare a coding task and check whether the
    // gateway approved/sent it, but has no tool that approves one.
    if let Some(dispatch) = &coding {
        let decls = setup["tools"][0]["functionDeclarations"]
            .as_array_mut()
            .expect("function declarations");
        decls.push(coding_plan_declaration(dispatch.allowed_projects()));
        decls.push(coding_status_declaration());
    }

    if gemini_cfg.affective_dialog {
        setup["generationConfig"]["enableAffectiveDialog"] = json!(true);
    }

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

fn coding_plan_declaration(projects: &[String]) -> Value {
    json!({
        "name": CODING_PLAN_TOOL,
        "description": "Prepare (not run) a change to the source code of one of the allowed projects, named by the user. Never for deleting or handling files on the computer: delegate those. Nothing executes until the user confirms by voice; you cannot confirm for them.",
        "behavior": "NON_BLOCKING",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "project": {
                    "type": "STRING",
                    "enum": projects,
                    "description": "Which project the task belongs to."
                },
                "title": { "type": "STRING", "description": "Short title, a few words." },
                "prompt": {
                    "type": "STRING",
                    "description": "Complete, self-contained instructions for the coding agent."
                }
            },
            "required": ["project", "title", "prompt"]
        }
    })
}

/// Blocking on purpose: the answer is instant, and a blocking call makes the model wait for it
/// instead of guessing aloud (or saying it cannot know) before the result lands. It takes no
/// arguments, so it declares no `parameters`: an OBJECT schema with empty `properties` is
/// rejected by some Gemini API versions.
fn coding_status_declaration() -> Value {
    json!({
        "name": CODING_STATUS_TOOL,
        "description": "Read-only check of whether the current voice session's coding plan is still waiting for confirmation, was approved and sent to T3 Code, failed, or expired. Call this whenever the user asks if the task was approved, sent or still waiting, then tell them the result aloud.",
    })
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
            // Same fail-closed pre-flight as Vertex: every connect and every GoAway reconnect must
            // re-check the monthly cap and the optional cutoff date.
            let snap = state
                .voice_meter
                .gemini_backend_spend(GeminiBackendKind::AiStudio, &gemini_cfg.ai_studio.budget)
                .map_err(|_| ("gemini_meter_error".into(), 900))?;
            if snap.status == SpendStatus::Expired {
                return Err(("ai_studio_budget_expired".into(), 900));
            }
            if snap.must_stop_active_session() {
                return Err(("ai_studio_credit_cap_reached".into(), 900));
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
            if snap.status == SpendStatus::Expired {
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

/// Timing knobs for the metering/hard-stop guards. Production uses [`Default`]; tests shorten them.
#[derive(Debug, Clone, Copy)]
pub struct GeminiLiveTiming {
    /// How often spend status (cutoff date + cap) is re-evaluated even without `usageMetadata`.
    pub meter_tick: Duration,
    /// Maximum time a deferred hard stop may wait for `turnComplete` before cutting the session.
    pub hard_stop_deadline: Duration,
}

impl Default for GeminiLiveTiming {
    fn default() -> Self {
        Self {
            meter_tick: Duration::from_secs(10),
            hard_stop_deadline: Duration::from_secs(8),
        }
    }
}

/// Conservative audio tokenisation rate (Gemini bills ~25-32 audio tokens per second); both
/// directions are assumed busy for the whole wall-clock interval so the floor never undercounts.
const FLOOR_AUDIO_TOKENS_PER_SEC: f64 = 32.0;
/// A connection that dies sooner than this counts towards the reconnect-flapping guard.
const MIN_STABLE_CONNECTION: Duration = Duration::from_secs(5);
const MAX_RAPID_RECONNECTS: u32 = 5;

/// Wall-clock spend floor used while the server sends no `usageMetadata` at all.
pub fn wallclock_floor_tokens(elapsed: Duration) -> GeminiUsageTokens {
    let tokens = (elapsed.as_secs_f64() * FLOOR_AUDIO_TOKENS_PER_SEC).ceil() as u64;
    GeminiUsageTokens {
        audio_in: tokens,
        audio_out: tokens,
        ..GeminiUsageTokens::default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpendAction {
    Continue,
    /// Cut the session now and fail over.
    Stop(&'static str),
    /// Let the bot finish its current turn, but only until the hard-stop deadline.
    Defer(&'static str),
}

/// Maps a spend status to a session action. `Expired` is a billing-safety cutoff and is never
/// deferred; a cap hit may wait (bounded) for the bot to finish the sentence it is speaking.
fn spend_action(status: SpendStatus, bot_speaking: bool) -> SpendAction {
    match status {
        SpendStatus::Expired => SpendAction::Stop("gemini_budget_expired"),
        SpendStatus::HardStop if bot_speaking => SpendAction::Defer("gemini_credit_cap_reached"),
        SpendStatus::HardStop => SpendAction::Stop("gemini_credit_cap_reached"),
        _ => SpendAction::Continue,
    }
}

fn apply_spend_action(
    action: SpendAction,
    pending_stop: &mut Option<(Instant, &'static str)>,
    deadline: Duration,
) -> Option<(String, u64)> {
    match action {
        SpendAction::Continue => None,
        SpendAction::Stop(reason) => Some((reason.into(), 900)),
        SpendAction::Defer(reason) => {
            pending_stop.get_or_insert((Instant::now() + deadline, reason));
            None
        }
    }
}

async fn sleep_until_opt(deadline: Option<Instant>) {
    match deadline {
        Some(d) => tokio::time::sleep_until(d).await,
        None => std::future::pending().await,
    }
}

fn model_label(state: &GatewayState, backend: GeminiBackendKind) -> &str {
    match backend {
        GeminiBackendKind::Vertex => state.config.voice.gemini.vertex.model.as_str(),
        GeminiBackendKind::AiStudio => state.config.voice.gemini.ai_studio.model.as_str(),
    }
}

fn record_usage(
    state: &GatewayState,
    params: &GeminiLiveParams,
    label_suffix: &str,
    tokens: GeminiUsageTokens,
) -> rusqlite::Result<BackendSpendSnapshot> {
    let gemini_cfg = &state.config.voice.gemini;
    let label = format!("{}{label_suffix}", model_label(state, params.backend));
    state.voice_meter.record_gemini_usage(
        params.backend,
        &params.session_id,
        &label,
        tokens,
        &gemini_cfg.pricing,
        gemini_cfg.safety_margin_multiplier,
        backend_budget(state, params.backend),
    )
}

/// Transcript fragments of the turn in flight. They are only committed to the continuity ring
/// buffer (and thus to Codex `initialItems` on failover) as one finalized entry per turn.
#[derive(Default)]
struct TurnTranscript {
    user: String,
    user_approved_coding: bool,
    assistant: String,
}

async fn flush_role(
    role: &'static str,
    acc: &mut String,
    transcript_buf: &Arc<Mutex<TranscriptRingBuffer>>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    skip_transcript_buf: bool,
) -> Option<String> {
    let text = acc.trim().to_string();
    acc.clear();
    if text.is_empty() {
        return None;
    }
    if !skip_transcript_buf {
        transcript_buf
            .lock()
            .expect("transcript buf")
            .push(role, &text);
    }
    let _ = server_tx
        .send(LiveServerEvent::Transcript {
            role: role.into(),
            text: text.clone(),
            is_final: true,
        })
        .await;
    Some(text)
}

impl TurnTranscript {
    async fn flush_user(
        &mut self,
        buf: &Arc<Mutex<TranscriptRingBuffer>>,
        tx: &mpsc::Sender<LiveServerEvent>,
        dispatch: Option<&SessionDispatch>,
        confirm: &ConfirmRegistry,
        session_id: &str,
    ) {
        let mut skip_buf = std::mem::take(&mut self.user_approved_coding);
        let text = self.user.trim().to_string();
        if !skip_buf
            && !text.is_empty()
            && confirm.on_user_final(session_id, &text) == SpeechConfirmCheck::StrongApproved
        {
            skip_buf = true;
        }
        confirm.end_user_turn(session_id);
        flush_role("user", &mut self.user, buf, tx, skip_buf).await;
        if let Some(d) = dispatch {
            d.end_user_turn();
        }
    }

    /// Flushes the user side first so the buffer keeps chronological order.
    async fn flush_all(
        &mut self,
        buf: &Arc<Mutex<TranscriptRingBuffer>>,
        tx: &mpsc::Sender<LiveServerEvent>,
        dispatch: Option<&SessionDispatch>,
        confirm: &ConfirmRegistry,
        session_id: &str,
    ) {
        self.flush_user(buf, tx, dispatch, confirm, session_id)
            .await;
        flush_role("assistant", &mut self.assistant, buf, tx, false).await;
    }

    /// Same, for a turn that was interrupted: half a sentence ("pode..." of "pode não") is kept as
    /// context but must not count as the user's finished answer to a confirmation.
    async fn flush_cut_short(
        &mut self,
        buf: &Arc<Mutex<TranscriptRingBuffer>>,
        tx: &mpsc::Sender<LiveServerEvent>,
        dispatch: Option<&SessionDispatch>,
        confirm: &ConfirmRegistry,
        session_id: &str,
    ) {
        let skip_buf = std::mem::take(&mut self.user_approved_coding);
        confirm.end_user_turn(session_id);
        flush_role("user", &mut self.user, buf, tx, skip_buf).await;
        if let Some(d) = dispatch {
            d.end_user_turn();
        }
        flush_role("assistant", &mut self.assistant, buf, tx, false).await;
    }
}

async fn emit_partial(role: &'static str, acc: &str, tx: &mpsc::Sender<LiveServerEvent>) {
    let text = acc.trim();
    if text.is_empty() {
        return;
    }
    let _ = tx
        .send(LiveServerEvent::Transcript {
            role: role.into(),
            text: text.to_string(),
            is_final: false,
        })
        .await;
}

/// Runs a Gemini Live session against the selected backend (`vertex` or `ai-studio`).
/// Transparently handles `GoAway` via `sessionResumption`, meters every `usageMetadata`
/// frame in real time, and returns an `EngineExitReason` when finished or failing over.
pub async fn run_gemini_live_session(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    params: GeminiLiveParams,
    client_rx: &mut mpsc::Receiver<LiveClientEvent>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    transcript_buf: Arc<Mutex<TranscriptRingBuffer>>,
) -> EngineExitReason {
    run_gemini_live_session_with_timing(
        state,
        principal,
        params,
        client_rx,
        server_tx,
        transcript_buf,
        GeminiLiveTiming::default(),
    )
    .await
}

/// Same as [`run_gemini_live_session`] with explicit guard timings (used by tests).
pub async fn run_gemini_live_session_with_timing(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    params: GeminiLiveParams,
    client_rx: &mut mpsc::Receiver<LiveClientEvent>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    transcript_buf: Arc<Mutex<TranscriptRingBuffer>>,
    timing: GeminiLiveTiming,
) -> EngineExitReason {
    // A client reconnecting to a call that dropped resumes its Gemini session when it can.
    let handle_key = format!("{}:{:?}", params.session_id, params.backend);
    let mut resumption_handle = state.voice_orchestrator.gemini_resumption(&handle_key);
    // Set until a session set up with the stored handle completes: a stale one is dropped.
    let mut unproven_handle = resumption_handle.is_some();
    let mut reconnected_once = false;
    let mut rapid_reconnects: u32 = 0;
    let mut ready_emitted = false;
    let mut active_calls: HashMap<String, CancellationToken> = HashMap::new();
    // Coding tool calls whose response is still owed to Gemini. Unlike delegations they are not
    // dropped on barge-in: the plan has already reached the webhook and the status check is
    // blocking, so a lost response leaves the model unaware or waiting forever. Only Gemini's own
    // `toolCallCancellation` withdraws them.
    let mut coding_calls: HashSet<String> = HashSet::new();
    let (tool_done_tx, mut tool_done_rx) = mpsc::channel::<CompletedToolCall>(16);
    let mut transcripts = TurnTranscript::default();

    // Spend guard state spans reconnects: the periodic evaluation must keep its cadence and the
    // wall-clock floor must keep its anchor across GoAway cycles.
    let mut usage_frames_seen = false;
    let mut floor_anchor = Instant::now();
    let mut meter_tick =
        tokio::time::interval_at(Instant::now() + timing.meter_tick, timing.meter_tick);
    meter_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);

    loop {
        let ws_req = match build_ws_request(&state, params.backend).await {
            Ok(r) => r,
            Err((reason, cooldown)) => {
                cancel_active_calls(&mut active_calls);
                transcripts
                    .flush_cut_short(
                        &transcript_buf,
                        server_tx,
                        state.coding_dispatch.get(&params.session_id).as_deref(),
                        &state.confirmations,
                        &params.session_id,
                    )
                    .await;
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
                transcripts
                    .flush_cut_short(
                        &transcript_buf,
                        server_tx,
                        state.coding_dispatch.get(&params.session_id).as_deref(),
                        &state.confirmations,
                        &params.session_id,
                    )
                    .await;
                return EngineExitReason::Fallback {
                    reason,
                    cooldown_secs: cooldown,
                };
            }
        };

        let (mut ws_write, mut ws_read) = ws_stream.split();
        let speaker = params
            .speaker_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| principal.speaker_label());
        let setup_msg = build_setup_payload(
            &state,
            &params,
            speaker,
            resumption_handle.as_deref(),
            coding_dispatch::CodingDispatchRegistry::is_web_session(&principal),
            // A resumption handle already carries the context.
            resumption_handle
                .is_none()
                .then(|| {
                    transcript_buf
                        .lock()
                        .expect("transcript buf")
                        .recent_context_block(6, &params.language)
                })
                .flatten()
                .as_deref(),
        );
        if ws_write
            .send(WsMessage::Text(setup_msg.to_string().into()))
            .await
            .is_err()
        {
            cancel_active_calls(&mut active_calls);
            transcripts
                .flush_cut_short(
                    &transcript_buf,
                    server_tx,
                    state.coding_dispatch.get(&params.session_id).as_deref(),
                    &state.confirmations,
                    &params.session_id,
                )
                .await;
            return EngineExitReason::Fallback {
                reason: "gemini_setup_send_failed".into(),
                cooldown_secs: 60,
            };
        }

        let conn_started = Instant::now();
        let mut bot_speaking = false;
        // A confirmation question handed over while the bot still talks is spoken only afterwards.
        let mut question_queued = false;
        let mut pending_stop: Option<(Instant, &'static str)> = None;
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
                            transcripts
                                .flush_cut_short(
                                    &transcript_buf,
                                    server_tx,
                                    state.coding_dispatch.get(&params.session_id).as_deref(),
                                    &state.confirmations,
                                    &params.session_id,
                                )
                                .await;
                            let _ = ws_write.send(WsMessage::Close(None)).await;
                            return EngineExitReason::SwitchRequested { target: engine };
                        }
                        Some(LiveClientEvent::BargeIn) => {
                            if !state.confirmations.has_active(&params.session_id) {
                                cancel_active_calls(&mut active_calls);
                            }
                            bot_speaking = false;
                            transcripts
                                .flush_cut_short(
                                    &transcript_buf,
                                    server_tx,
                                    state.coding_dispatch.get(&params.session_id).as_deref(),
                                    &state.confirmations,
                                    &params.session_id,
                                )
                                .await;
                            let _ = server_tx.send(LiveServerEvent::PlaybackFlush).await;
                            let _ = server_tx.send(LiveServerEvent::State { state: "listening" }).await;
                            if let Some((_, reason)) = pending_stop {
                                fallback_exit = Some((reason.into(), 900));
                                break;
                            }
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
                        let owed = active_calls.remove(&done.call_id).is_some()
                            | coding_calls.remove(&done.call_id);
                        if owed {
                            let mut response = json!({
                                "id": done.call_id,
                                "name": done.name,
                                "response": { "result": done.result_text },
                            });
                            // `scheduling` only applies to NON_BLOCKING functions.
                            if done.name != CODING_STATUS_TOOL && done.name != show_link::SHOW_LINK_TOOL {
                                response["scheduling"] = json!("WHEN_IDLE");
                            }
                            let resp = json!({
                                "toolResponse": { "functionResponses": [response] }
                            });
                            if ws_write.send(WsMessage::Text(resp.to_string().into())).await.is_err() {
                                trigger_reconnect = true;
                                break;
                            }
                            if done.needs_confirmation {
                                question_queued = bot_speaking;
                                if !bot_speaking {
                                    state.confirmations.on_question_sent(&params.session_id);
                                }
                            }
                        }
                    }
                }

                // Periodic spend guard: enforces the cutoff date and the cap even if the server
                // never sends `usageMetadata`, and bills a wall-clock floor while it is silent.
                _ = meter_tick.tick() => {
                    if let Some(dispatch) = state.coding_dispatch.get(&params.session_id) {
                        coding_dispatch::check_expired(&dispatch, server_tx).await;
                    }
                    let snap_res = if usage_frames_seen {
                        state.voice_meter.gemini_backend_spend(
                            params.backend,
                            backend_budget(&state, params.backend),
                        )
                    } else {
                        let now = Instant::now();
                        let elapsed = now.saturating_duration_since(floor_anchor);
                        floor_anchor = now;
                        record_usage(&state, &params, "#wallclock-floor", wallclock_floor_tokens(elapsed))
                    };
                    let snap = match snap_res {
                        Ok(s) => s,
                        Err(err) => {
                            eprintln!(
                                "voice: gemini spend evaluation failed on {} backend, failing closed: {err}",
                                params.backend.as_str()
                            );
                            fallback_exit = Some(("gemini_meter_error".into(), 900));
                            break;
                        }
                    };
                    if !usage_frames_seen {
                        let _ = server_tx
                            .send(LiveServerEvent::UsageUpdate {
                                backend: params.backend,
                                spent_usd: snap.spent_usd,
                                remaining_usd: snap.remaining_usd,
                                cap_usd: snap.hard_stop_usd,
                                status: snap.status,
                            })
                            .await;
                    }
                    if let Some(exit) = apply_spend_action(
                        spend_action(snap.status, bot_speaking),
                        &mut pending_stop,
                        timing.hard_stop_deadline,
                    ) {
                        fallback_exit = Some(exit);
                        break;
                    }
                }

                // A deferred hard stop never waits forever for `turnComplete`.
                _ = sleep_until_opt(pending_stop.map(|(deadline, _)| deadline)) => {
                    let reason = pending_stop
                        .take()
                        .map_or("gemini_credit_cap_reached", |(_, r)| r);
                    fallback_exit = Some((reason.into(), 900));
                    break;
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

                    // 1. Setup ack. A completed setup proves the (resumed) session is healthy, so
                    // the next GoAway/drop may reconnect again: sessions longer than one
                    // resumption window survive any number of cycles.
                    if val.get("setupComplete").is_some() {
                        reconnected_once = false;
                        unproven_handle = false;
                        if !ready_emitted {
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
                            state.voice_orchestrator.store_gemini_resumption(&handle_key, handle);
                        }
                    }

                    // 3. GoAway -> seamless reconnect using stored resumption handle
                    if val.get("goAway").is_some() {
                        trigger_reconnect = true;
                        let _ = ws_write.send(WsMessage::Close(None)).await;
                        break;
                    }

                    // 4. Usage metadata -> real-time SQLite metering & hard stop. A metering error
                    // must never be swallowed: without a ledger the cap cannot be enforced.
                    if let Some(usage_meta) = val.get("usageMetadata")
                        && let Some(tokens) = parse_usage_metadata(usage_meta)
                    {
                        usage_frames_seen = true;
                        match record_usage(&state, &params, "", tokens) {
                            Ok(snap) => {
                                let _ = server_tx
                                    .send(LiveServerEvent::UsageUpdate {
                                        backend: params.backend,
                                        spent_usd: snap.spent_usd,
                                        remaining_usd: snap.remaining_usd,
                                        cap_usd: snap.hard_stop_usd,
                                        status: snap.status,
                                    })
                                    .await;
                                if let Some(exit) = apply_spend_action(
                                    spend_action(snap.status, bot_speaking),
                                    &mut pending_stop,
                                    timing.hard_stop_deadline,
                                ) {
                                    fallback_exit = Some(exit);
                                    break;
                                }
                            }
                            Err(err) => {
                                eprintln!(
                                    "voice: gemini usage metering failed on {} backend, failing closed: {err}",
                                    params.backend.as_str()
                                );
                                fallback_exit = Some(("gemini_meter_error".into(), 900));
                                break;
                            }
                        }
                    }

                    // 5. Server content (audio chunks, transcriptions, barge-in interruption, turn completion)
                    if let Some(sc) = val.get("serverContent") {
                        if sc.get("interrupted").and_then(Value::as_bool).unwrap_or(false) {
                            bot_speaking = false;
                            if !state.confirmations.has_active(&params.session_id) {
                                cancel_active_calls(&mut active_calls);
                            }
                            transcripts
                                .flush_cut_short(
                                    &transcript_buf,
                                    server_tx,
                                    state.coding_dispatch.get(&params.session_id).as_deref(),
                                    &state.confirmations,
                                    &params.session_id,
                                )
                                .await;
                            if std::mem::take(&mut question_queued) {
                                state.confirmations.on_question_sent(&params.session_id);
                            }
                            let _ = server_tx.send(LiveServerEvent::PlaybackFlush).await;
                            let _ = server_tx
                                .send(LiveServerEvent::State { state: "listening" })
                                .await;
                            if let Some((_, reason)) = pending_stop {
                                fallback_exit = Some((reason.into(), 900));
                                break;
                            }
                        }

                        // Fragments are raw (their leading spaces are part of the text) and are
                        // only trimmed once the turn is finalized.
                        if let Some(frag) = sc
                            .get("inputTranscription")
                            .and_then(|v| v.get("text"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            transcripts.user.push_str(frag);
                            // A strong confirmation owns the spoken confirmation phrase while
                            // waiting & asked so the same utterance never also triggers a pending
                            // coding plan.
                            match state.confirmations.on_user_partial_fragment(
                                &params.session_id,
                                frag,
                                &transcripts.user,
                            ) {
                                SpeechConfirmCheck::StrongApproved => {
                                    transcripts.user_approved_coding = true;
                                }
                                SpeechConfirmCheck::StrongPending => {}
                                SpeechConfirmCheck::NotStrong => {
                                    // Approval is the user's own voice only: assistant text never gets here.
                                    // Do not push clientContent into Gemini Live while realtimeInput audio
                                    // is streaming (it can stall the session); the PWA shows the Meta event
                                    // and the model has check_coding_dispatch_status to report status.
                                    // Also skip if an earlier fragment of this same turn already approved a
                                    // strong confirmation so trailing words cannot leak into coding dispatch.
                                    if !transcripts.user_approved_coding
                                        && let Some(dispatch) =
                                            state.coding_dispatch.get(&params.session_id)
                                        && coding_dispatch::dispatch_user_speech(
                                            &dispatch,
                                            frag,
                                            &params.language,
                                            server_tx,
                                            None,
                                        )
                                    {
                                        transcripts.user_approved_coding = true;
                                    }
                                }
                            }
                            if !transcripts.user_approved_coding {
                                emit_partial("user", &transcripts.user, server_tx).await;
                            }
                        }

                        if let Some(frag) = sc
                            .get("outputTranscription")
                            .and_then(|v| v.get("text"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            // The user finished speaking once the bot starts answering.
                            transcripts
                                .flush_user(
                                    &transcript_buf,
                                    server_tx,
                                    state.coding_dispatch.get(&params.session_id).as_deref(),
                                    &state.confirmations,
                                    &params.session_id,
                                )
                                .await;
                            transcripts.assistant.push_str(frag);
                            emit_partial("assistant", &transcripts.assistant, server_tx).await;
                            state.confirmations.on_assistant_transcript(&params.session_id);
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
                                    transcripts
                                        .flush_user(
                                            &transcript_buf,
                                            server_tx,
                                            state.coding_dispatch.get(&params.session_id).as_deref(),
                                            &state.confirmations,
                                            &params.session_id,
                                        )
                                        .await;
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
                            transcripts
                                .flush_all(
                                    &transcript_buf,
                                    server_tx,
                                    state.coding_dispatch.get(&params.session_id).as_deref(),
                                    &state.confirmations,
                                    &params.session_id,
                                )
                                .await;
                            if std::mem::take(&mut question_queued) {
                                state.confirmations.on_question_sent(&params.session_id);
                            }
                            // The spoken "let me check" ends before the delegation does: keep
                            // showing work until its result has been answered.
                            let ui_state = if active_calls.is_empty() { "listening" } else { "processing" };
                            let _ = server_tx.send(LiveServerEvent::State { state: ui_state }).await;
                            if let Some((_, reason)) = pending_stop {
                                fallback_exit = Some((reason.into(), 900));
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
                        // The user turn that triggered the call is complete.
                        transcripts
                            .flush_user(
                                &transcript_buf,
                                server_tx,
                                state.coding_dispatch.get(&params.session_id).as_deref(),
                                &state.confirmations,
                                &params.session_id,
                            )
                            .await;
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
                            // Arguments stay out of the log: a plan prompt can carry private detail.
                            if name == CODING_STATUS_TOOL || name == CODING_PLAN_TOOL {
                                eprintln!(
                                    "voice: gemini coding tool call {name} id={call_id} session={}",
                                    params.session_id
                                );
                            }
                            if name == show_link::SHOW_LINK_TOOL {
                                // Instant and answered inline; `coding_calls` is what lets a
                                // non-delegation call's response through `tool_done_rx`.
                                coding_calls.insert(call_id.clone());
                                let result_text = show_link::run_show_link(
                                    &state,
                                    &principal,
                                    &params.language,
                                    &show_link::ShowLinkArgs::from_tool_args(&args),
                                    server_tx,
                                )
                                .await;
                                let _ = tool_done_tx
                                    .send(CompletedToolCall {
                                        call_id,
                                        name,
                                        result_text,
                                        needs_confirmation: false,
                                    })
                                    .await;
                                continue;
                            }
                            if name == CODING_STATUS_TOOL {
                                coding_calls.insert(call_id.clone());
                                let result_text = match state.coding_dispatch.get(&params.session_id)
                                {
                                    Some(d) => d.status_text(&params.language),
                                    None => {
                                        if crate::voice::delegation::is_portuguese(&params.language)
                                        {
                                            "O disparo de código não está ativo nesta sessão.".into()
                                        } else {
                                            "Coding dispatch is not enabled for this session.".into()
                                        }
                                    }
                                };
                                let _ = tool_done_tx
                                    .send(CompletedToolCall {
                                        call_id,
                                        name,
                                        result_text,
                                        needs_confirmation: false,
                                    })
                                    .await;
                                continue;
                            }
                            if name == CODING_PLAN_TOOL {
                                let field = |key: &str| {
                                    args.get(key).and_then(Value::as_str).unwrap_or("").to_string()
                                };
                                let (project, title, prompt) =
                                    (field("project"), field("title"), field("prompt"));
                                coding_calls.insert(call_id.clone());
                                let dispatch = state.coding_dispatch.get(&params.session_id);
                                let lang = params.language.clone();
                                let done_tx = tool_done_tx.clone();
                                let tx = server_tx.clone();
                                tokio::spawn(async move {
                                    let result_text = match dispatch {
                                        Some(d) => {
                                            coding_dispatch::run_plan(
                                                &d, &lang, &project, &title, &prompt, &tx,
                                            )
                                            .await
                                        }
                                        None => "Coding dispatch is not available.".to_string(),
                                    };
                                    let _ = done_tx
                                        .send(CompletedToolCall { call_id, name, result_text, needs_confirmation: false })
                                        .await;
                                });
                                continue;
                            }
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
                            let with_documents = args
                                .get("with_documents")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let depth = DelegationDepth::parse(
                                args.get("depth").and_then(Value::as_str).unwrap_or("quick"),
                            );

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
                                    with_documents,
                                    depth,
                                )
                                .await;
                                let needs_confirmation =
                                    matches!(outcome, DelegationOutcome::NeedsConfirmation { .. });
                                let result_text = outcome.to_voice_response_text(&lang);
                                let _ = done_tx
                                    .send(CompletedToolCall {
                                        call_id,
                                        name,
                                        result_text,
                                        needs_confirmation,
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
                            let Some(id) = id_val.as_str() else { continue };
                            coding_calls.remove(id);
                            if let Some(tok) = active_calls.remove(id) {
                                tok.cancel();
                            }
                        }
                    }
                }
            }
        }

        // Whatever ended this connection, commit the turn in flight so failover/resumption keeps
        // the continuity context.
        transcripts
            .flush_cut_short(
                &transcript_buf,
                server_tx,
                state.coding_dispatch.get(&params.session_id).as_deref(),
                &state.confirmations,
                &params.session_id,
            )
            .await;

        // The stored handle was refused (expired, or from another setup): start a fresh session,
        // which the transcript buffer still briefs on the conversation so far.
        if unproven_handle
            && !fallback_exit
                .as_ref()
                .is_some_and(|(reason, _)| reason.contains("budget") || reason.contains("credit"))
        {
            eprintln!(
                "voice: gemini stored resumption handle refused; starting fresh session={}",
                params.session_id
            );
            unproven_handle = false;
            resumption_handle = None;
            continue;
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
            if conn_started.elapsed() < MIN_STABLE_CONNECTION {
                rapid_reconnects += 1;
            } else {
                rapid_reconnects = 0;
            }
            if rapid_reconnects > MAX_RAPID_RECONNECTS {
                cancel_active_calls(&mut active_calls);
                return EngineExitReason::Fallback {
                    reason: "gemini_reconnect_flapping".into(),
                    cooldown_secs: 60,
                };
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expired_is_never_deferred_but_hard_stop_waits_for_the_speaking_bot() {
        assert_eq!(
            spend_action(SpendStatus::Expired, true),
            SpendAction::Stop("gemini_budget_expired")
        );
        assert_eq!(
            spend_action(SpendStatus::Expired, false),
            SpendAction::Stop("gemini_budget_expired")
        );
        assert_eq!(
            spend_action(SpendStatus::HardStop, true),
            SpendAction::Defer("gemini_credit_cap_reached")
        );
        assert_eq!(
            spend_action(SpendStatus::HardStop, false),
            SpendAction::Stop("gemini_credit_cap_reached")
        );
        for status in [SpendStatus::Ok, SpendStatus::Warn, SpendStatus::SoftStop] {
            assert_eq!(spend_action(status, true), SpendAction::Continue);
        }
    }

    #[tokio::test]
    async fn deferred_stop_keeps_its_first_deadline() {
        let mut pending = None;
        let deadline = Duration::from_secs(8);
        assert!(apply_spend_action(SpendAction::Defer("a"), &mut pending, deadline).is_none());
        let (first_deadline, reason) = pending.expect("deferred");
        assert_eq!(reason, "a");
        let remaining = first_deadline.saturating_duration_since(Instant::now());
        assert!(remaining <= deadline && remaining > Duration::from_secs(7));

        // A later Defer must not push the deadline out (otherwise it could be deferred forever).
        tokio::time::sleep(Duration::from_millis(20)).await;
        apply_spend_action(SpendAction::Defer("b"), &mut pending, deadline);
        assert_eq!(pending.unwrap().0, first_deadline);

        assert_eq!(
            apply_spend_action(SpendAction::Stop("x"), &mut pending, deadline),
            Some(("x".to_string(), 900))
        );
    }

    #[test]
    fn wallclock_floor_bills_both_directions_and_rounds_up() {
        let t = wallclock_floor_tokens(Duration::from_secs(10));
        assert_eq!(t.audio_in, 320);
        assert_eq!(t.audio_out, 320);
        assert_eq!(wallclock_floor_tokens(Duration::from_millis(1)).audio_in, 1);
        assert_eq!(wallclock_floor_tokens(Duration::ZERO).total(), 0);
    }

    #[tokio::test]
    async fn flush_user_keeps_strong_confirmation_phrase_out_of_ring_buffer() {
        let buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(10)));
        let (tx, _rx) = mpsc::channel(8);
        let confirm = ConfirmRegistry::new();

        let mut t = TurnTranscript {
            user: "minha frase secreta".into(),
            user_approved_coding: true,
            ..Default::default()
        };
        t.flush_user(&buf, &tx, None, &confirm, "sess_1").await;
        assert!(
            buf.lock().unwrap().entries().is_empty(),
            "phrase-bearing utterance must stay out of transcript ring buffer"
        );
        assert!(!t.user_approved_coding);

        t.user = "pergunta normal".into();
        t.flush_user(&buf, &tx, None, &confirm, "sess_1").await;
        let entries = buf.lock().unwrap().entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].text, "pergunta normal");
    }
}
