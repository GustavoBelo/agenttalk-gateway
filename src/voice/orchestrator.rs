//! Multi-engine live voice orchestrator with circuit-breaker cooldowns,
//! pre-flight and mid-session fallback (`vertex` -> `ai-studio` -> `gpt-live-subscription` -> `local-cascade`),
//! and live client-initiated engine switching.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde_json::json;
use tokio::sync::mpsc;

use crate::config::{GeminiBackendKind, TokenPrincipal, VoiceEngineId};
use crate::server::GatewayState;
use crate::voice::codex_live::{
    CodexLiveParams, CodexQuotaDecision, evaluate_codex_quota, refresh_codex_rate_limits_if_stale,
    run_codex_live_session,
};
use crate::voice::delegation::TranscriptRingBuffer;
use crate::voice::gemini_live::{GeminiLiveParams, run_gemini_live_session};
use crate::voice::meter::SpendStatus;
use crate::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent};

pub const COOLDOWN_VERTEX: &str = "gemini:vertex";
pub const COOLDOWN_AI_STUDIO: &str = "gemini:ai-studio";
pub const COOLDOWN_CODEX: &str = "gpt-live-subscription";

/// How long a dropped call's recent transcript is kept for the client to reconnect to it.
const TRANSCRIPT_KEEP: Duration = Duration::from_secs(30 * 60);

/// Kept well inside the window in which Gemini accepts a resumption handle.
const GEMINI_HANDLE_KEEP: Duration = Duration::from_secs(60 * 60);

type SharedTranscript = Arc<Mutex<TranscriptRingBuffer>>;

pub struct EngineOrchestrator {
    cooldowns: Mutex<HashMap<String, Instant>>,
    /// Per voice session, so a client that reconnects after a network drop picks the
    /// conversation up where it was instead of starting the model from scratch.
    transcripts: Mutex<HashMap<String, (SharedTranscript, Instant)>>,
    /// Latest Gemini resumption handle per voice session and backend: a reconnecting client
    /// resumes the very same model session, with its full context.
    gemini_handles: Mutex<HashMap<String, (String, Instant)>>,
}

impl Default for EngineOrchestrator {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineOrchestrator {
    pub fn new() -> Self {
        Self {
            cooldowns: Mutex::new(HashMap::new()),
            transcripts: Mutex::new(HashMap::new()),
            gemini_handles: Mutex::new(HashMap::new()),
        }
    }

    /// A handle still young enough to resume (Gemini keeps them for a while after a drop).
    pub fn gemini_resumption(&self, key: &str) -> Option<String> {
        let mut guard = self.gemini_handles.lock().expect("handles lock");
        let now = Instant::now();
        guard.retain(|_, (_, at)| now.duration_since(*at) < GEMINI_HANDLE_KEEP);
        guard.get(key).map(|(h, _)| h.clone())
    }

    pub fn store_gemini_resumption(&self, key: &str, handle: &str) {
        let mut guard = self.gemini_handles.lock().expect("handles lock");
        guard.insert(key.to_string(), (handle.to_string(), Instant::now()));
    }

    /// The session's transcript buffer, shared by every connection to that session.
    pub fn transcript_buffer(&self, session_id: &str) -> SharedTranscript {
        let mut guard = self.transcripts.lock().expect("transcripts lock");
        let now = Instant::now();
        guard.retain(|_, (_, touched)| now.duration_since(*touched) < TRANSCRIPT_KEEP);
        let entry = guard
            .entry(session_id.to_string())
            .or_insert_with(|| (Arc::new(Mutex::new(TranscriptRingBuffer::new(6))), now));
        entry.1 = now;
        Arc::clone(&entry.0)
    }

    pub fn is_in_cooldown(&self, key: &str) -> bool {
        let mut guard = self.cooldowns.lock().expect("cooldown lock");
        let now = Instant::now();
        match guard.get(key) {
            Some(&until) if now < until => true,
            Some(_) => {
                guard.remove(key);
                false
            }
            None => false,
        }
    }

    pub fn record_cooldown(&self, key: &str, secs: u64) {
        if secs == 0 {
            return;
        }
        let mut guard = self.cooldowns.lock().expect("cooldown lock");
        guard.insert(key.to_string(), Instant::now() + Duration::from_secs(secs));
    }

    pub fn active_cooldowns_secs(&self) -> HashMap<String, u64> {
        let mut guard = self.cooldowns.lock().expect("cooldown lock");
        let now = Instant::now();
        guard.retain(|_, until| *until > now);
        guard
            .iter()
            .map(|(k, until)| (k.clone(), until.saturating_duration_since(now).as_secs()))
            .collect()
    }

    /// Runs a live voice session across configured engines and backends with transparent mid-session
    /// failover and live `engine.switch` support.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_session(
        &self,
        state: Arc<GatewayState>,
        principal: TokenPrincipal,
        session_id: &str,
        speaker_name: &str,
        initial_engine: &str,
        output_sample_rate: u32,
        language: &str,
        client_rx: &mut mpsc::Receiver<LiveClientEvent>,
        server_tx: &mpsc::Sender<LiveServerEvent>,
    ) {
        let speaker_label = if speaker_name.trim().is_empty() {
            principal.speaker_label().to_string()
        } else {
            speaker_name.trim().to_string()
        };
        let transcript_buf = self.transcript_buffer(session_id);
        let mut requested = initial_engine.trim().to_ascii_lowercase();
        let mut last_engine_label = "none".to_string();

        loop {
            let agent_cfg = &state.config.agents[&principal.agent];

            if requested == "local-cascade" {
                let _ = server_tx
                    .send(LiveServerEvent::EngineFallback {
                        from: last_engine_label,
                        to: "local-cascade".into(),
                        reason: "requested_local_cascade".into(),
                    })
                    .await;
                return;
            }

            if !agent_cfg.voice.allow_cloud_personal && principal.has_scope("personal:read") {
                let _ = server_tx
                    .send(LiveServerEvent::EngineFallback {
                        from: last_engine_label,
                        to: "local-cascade".into(),
                        reason: "cloud_personal_disabled".into(),
                    })
                    .await;
                return;
            }

            let engine_plan = build_engine_plan(
                &requested,
                agent_cfg
                    .voice
                    .engine_order
                    .as_ref()
                    .unwrap_or(&state.config.voice.engine_order),
            );

            let display_name = agent_cfg
                .voice
                .display_name
                .clone()
                .unwrap_or_else(|| agent_cfg.name.clone());
            let gemini_voice = agent_cfg
                .voice
                .gemini_voice
                .clone()
                .unwrap_or_else(|| state.config.voice.gemini.voice.clone());
            let codex_voice = agent_cfg
                .voice
                .codex_voice
                .clone()
                .unwrap_or_else(|| state.config.voice.codex_live.voice.clone());

            let mut fallback_reason = "no_live_engine_available".to_string();
            let mut switched_to: Option<String> = None;

            'engines: for engine in engine_plan {
                match engine {
                    VoiceEngineId::LocalCascade => {
                        let _ = server_tx
                            .send(LiveServerEvent::EngineFallback {
                                from: last_engine_label,
                                to: "local-cascade".into(),
                                reason: fallback_reason,
                            })
                            .await;
                        return;
                    }

                    VoiceEngineId::GeminiLive => {
                        let gemini_cfg = &state.config.voice.gemini;
                        if !gemini_cfg.enabled {
                            if last_engine_label == "none" {
                                fallback_reason = "gemini_disabled".into();
                            }
                            continue;
                        }

                        for &backend in &gemini_cfg.backend_order {
                            let cooldown_key = backend_cooldown_key(backend);
                            if self.is_in_cooldown(cooldown_key) {
                                fallback_reason = format!("{}_in_cooldown", backend.as_str());
                                continue;
                            }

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
                                fallback_reason = format!("{}_not_configured", backend.as_str());
                                continue;
                            }

                            let now = Utc::now();
                            let Ok(snap) = state
                                .voice_meter
                                .gemini_backend_spend_at(backend, budget, now)
                            else {
                                continue;
                            };
                            if !snap.can_start_session() {
                                fallback_reason = if snap.status == SpendStatus::Expired {
                                    format!("{}_trial_expired", backend.as_str())
                                } else {
                                    "gemini_credit_cap_reached".into()
                                };
                                continue;
                            }

                            if last_engine_label != "none" {
                                let _ = server_tx
                                    .send(LiveServerEvent::Meta(json!({
                                        "type": "meta",
                                        "engine": "gemini-live",
                                        "backend": backend.as_str(),
                                        "fallback_reason": fallback_reason,
                                        "gemini_credit_remaining_usd": snap.remaining_usd,
                                        "gemini_credit_cap_usd": snap.hard_stop_usd,
                                        "gemini_credit_status": snap.status.as_str(),
                                    })))
                                    .await;
                            }

                            last_engine_label = "gemini-live".into();
                            let params = GeminiLiveParams {
                                backend,
                                session_id: session_id.to_string(),
                                language: language.to_string(),
                                output_sample_rate,
                                voice_name: gemini_voice.clone(),
                                display_name: display_name.clone(),
                                speaker_name: Some(speaker_label.clone()),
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
                                    switched_to = Some(target);
                                    break 'engines;
                                }
                                EngineExitReason::Fallback {
                                    reason,
                                    cooldown_secs,
                                } => {
                                    self.record_cooldown(cooldown_key, cooldown_secs);
                                    fallback_reason = reason;
                                }
                            }
                        }
                    }

                    VoiceEngineId::GptLiveSubscription => {
                        let codex_cfg = &state.config.voice.codex_live;
                        if !codex_cfg.enabled {
                            if last_engine_label == "none" {
                                fallback_reason = "codex_live_disabled".into();
                            }
                            continue;
                        }
                        if self.is_in_cooldown(COOLDOWN_CODEX) {
                            fallback_reason = "codex_in_cooldown".into();
                            continue;
                        }
                        // Keep the weekly-quota snapshot fresh (honours `rate_limit_poll_seconds`);
                        // if it cannot be read the quota is unknown, so skip Codex (fail closed).
                        if refresh_codex_rate_limits_if_stale(codex_cfg, &state.voice_meter)
                            .await
                            .is_err()
                        {
                            self.record_cooldown(COOLDOWN_CODEX, 300);
                            fallback_reason = "codex_rate_limits_unavailable".into();
                            continue;
                        }
                        if let CodexQuotaDecision::Blocked {
                            reason,
                            cooldown_secs,
                        } = evaluate_codex_quota(codex_cfg, &state.voice_meter, 0.0)
                        {
                            self.record_cooldown(COOLDOWN_CODEX, cooldown_secs);
                            fallback_reason = reason;
                            continue;
                        }

                        if last_engine_label != "none" {
                            let ai_snap = state
                                .voice_meter
                                .gemini_backend_spend(
                                    GeminiBackendKind::AiStudio,
                                    &state.config.voice.gemini.ai_studio.budget,
                                )
                                .ok();
                            let _ = server_tx
                                .send(LiveServerEvent::Meta(json!({
                                    "type": "meta",
                                    "engine": "gpt-live-subscription",
                                    "fallback_reason": fallback_reason,
                                    "gemini_credit_remaining_usd": ai_snap.as_ref().map(|s| s.remaining_usd),
                                    "gemini_credit_cap_usd": ai_snap.as_ref().map(|s| s.hard_stop_usd),
                                    "gemini_credit_status": ai_snap.as_ref().map(|s| s.status.as_str()),
                                })))
                                .await;
                        }

                        last_engine_label = "gpt-live-subscription".into();
                        let params = CodexLiveParams {
                            session_id: session_id.to_string(),
                            language: language.to_string(),
                            output_sample_rate,
                            voice_name: codex_voice.clone(),
                            display_name: display_name.clone(),
                            speaker_name: Some(speaker_label.clone()),
                            persona: agent_cfg.voice.system_persona.clone(),
                        };

                        let exit = run_codex_live_session(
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
                                switched_to = Some(target);
                                break 'engines;
                            }
                            EngineExitReason::Fallback {
                                reason,
                                cooldown_secs,
                            } => {
                                self.record_cooldown(COOLDOWN_CODEX, cooldown_secs);
                                fallback_reason = reason;
                            }
                        }
                    }
                }
            }

            if let Some(target) = switched_to {
                requested = target.trim().to_ascii_lowercase();
                if requested.is_empty() {
                    requested = "auto".into();
                }
                continue;
            }

            // Exhausted all configured engines -> fall back cleanly to local-cascade
            let _ = server_tx
                .send(LiveServerEvent::EngineFallback {
                    from: last_engine_label,
                    to: "local-cascade".into(),
                    reason: fallback_reason,
                })
                .await;
            return;
        }
    }
}

fn backend_cooldown_key(backend: GeminiBackendKind) -> &'static str {
    match backend {
        GeminiBackendKind::Vertex => COOLDOWN_VERTEX,
        GeminiBackendKind::AiStudio => COOLDOWN_AI_STUDIO,
    }
}

fn build_engine_plan(requested: &str, default_order: &[VoiceEngineId]) -> Vec<VoiceEngineId> {
    if requested == "auto" {
        return default_order.to_vec();
    }
    if let Some(explicit) = VoiceEngineId::parse(requested) {
        if explicit == VoiceEngineId::LocalCascade {
            return vec![VoiceEngineId::LocalCascade];
        }
        return vec![explicit, VoiceEngineId::LocalCascade];
    }
    default_order.to_vec()
}
