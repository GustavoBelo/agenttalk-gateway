//! Multi-engine live voice subsystem (spend/quota metering, delegation, Gemini Live, Codex Live, orchestration).

pub mod bridge;
pub mod codex_live;
pub mod coding_dispatch;
pub mod delegation;
pub mod documents;
pub mod gcp_auth;
pub mod gemini_live;
pub mod meter;
pub mod orchestrator;
pub mod show_link;

use serde_json::{Value, json};

use crate::config::{GeminiBackendKind, VoiceEngineId};
use crate::voice::meter::SpendStatus;

#[derive(Debug, Clone)]
pub enum LiveClientEvent {
    AudioChunk(Vec<u8>),
    BargeIn,
    SwitchEngine { engine: String },
    Ping,
    Close,
}

#[derive(Debug, Clone)]
pub enum LiveServerEvent {
    AudioChunk(Vec<u8>),
    Ready {
        engine: VoiceEngineId,
        backend: Option<GeminiBackendKind>,
        output_sample_rate: u32,
        gemini_credit_remaining_usd: Option<f64>,
        gemini_credit_cap_usd: Option<f64>,
        gemini_credit_status: Option<SpendStatus>,
    },
    State {
        state: &'static str,
    },
    Transcript {
        role: String,
        text: String,
        is_final: bool,
    },
    PlaybackFlush,
    UsageUpdate {
        backend: GeminiBackendKind,
        spent_usd: f64,
        remaining_usd: f64,
        cap_usd: f64,
        status: SpendStatus,
    },
    Meta(Value),
    EngineFallback {
        from: String,
        to: String,
        reason: String,
    },
    Error {
        code: String,
        message: String,
    },
    Pong,
}

impl LiveServerEvent {
    pub fn to_control_json(&self) -> Option<Value> {
        match self {
            Self::AudioChunk(_) => None,
            Self::Ready {
                engine,
                backend,
                output_sample_rate,
                gemini_credit_remaining_usd,
                gemini_credit_cap_usd,
                gemini_credit_status,
            } => Some(json!({
                "type": "live.ready",
                "engine": engine.as_str(),
                "backend": backend.map(|b| b.as_str()),
                "output_sample_rate": output_sample_rate,
                "gemini_credit_remaining_usd": gemini_credit_remaining_usd,
                "gemini_credit_cap_usd": gemini_credit_cap_usd,
                "gemini_credit_status": gemini_credit_status.map(|s| s.as_str()),
            })),
            Self::State { state } => Some(json!({
                "type": "state",
                "state": state,
            })),
            Self::Transcript {
                role,
                text,
                is_final,
            } => Some(json!({
                "type": "transcript",
                "role": role,
                "text": text,
                "final": is_final,
            })),
            Self::PlaybackFlush => Some(json!({ "type": "playback.flush" })),
            Self::UsageUpdate {
                backend,
                spent_usd,
                remaining_usd,
                cap_usd,
                status,
            } => Some(json!({
                "type": "usage.update",
                "engine": "gemini-live",
                "backend": backend.as_str(),
                "spent_usd": spent_usd,
                "remaining_usd": remaining_usd,
                "cap_usd": cap_usd,
                "status": status.as_str(),
                "gemini_credit_remaining_usd": remaining_usd,
                "gemini_credit_cap_usd": cap_usd,
                "gemini_credit_status": status.as_str(),
            })),
            Self::Meta(v) => Some(v.clone()),
            Self::EngineFallback { from, to, reason } => Some(json!({
                "type": "engine.fallback",
                "from": from,
                "to": to,
                "reason": reason,
            })),
            Self::Error { code, message } => Some(json!({
                "type": "error",
                "code": code,
                "message": message,
            })),
            Self::Pong => Some(json!({ "type": "pong" })),
        }
    }
}

#[derive(Debug, Clone)]
pub enum EngineExitReason {
    ClientClosed,
    Fallback { reason: String, cooldown_secs: u64 },
    SwitchRequested { target: String },
}

/// Linear 3:2 decimator converting mono PCM16LE from 24 kHz to 16 kHz when a client
/// negotiates `output_rate=16000`.
pub fn resample_pcm16_24k_to_16k(pcm24k: &[u8]) -> Vec<u8> {
    let sample_count = pcm24k.len() / 2;
    if sample_count == 0 {
        return Vec::new();
    }
    let samples: Vec<i16> = pcm24k
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| i16::from_le_bytes([lo, hi]))
        .collect();

    let out_samples = (sample_count * 2).div_ceil(3);
    let mut out = Vec::with_capacity(out_samples * 2);
    let mut i = 0;
    while i < samples.len() {
        out.extend_from_slice(&samples[i].to_le_bytes());
        if i + 2 < samples.len() {
            let interp = ((samples[i + 1] as i32 + samples[i + 2] as i32) / 2) as i16;
            out.extend_from_slice(&interp.to_le_bytes());
        } else if i + 1 < samples.len() {
            out.extend_from_slice(&samples[i + 1].to_le_bytes());
        }
        i += 3;
    }
    out
}
