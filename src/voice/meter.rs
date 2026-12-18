//! Atomic SQLite spend & quota metering for Gemini Live (Vertex AI trial + AI Studio monthly)
//! and Codex GPT-Live subscription voice usage.

use std::fs;
use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use rusqlite::{Connection, params};
use serde::Serialize;
use serde_json::Value;

use crate::config::{
    GeminiBackendKind, GeminiPricingConfig, GeminiVoiceConfig, SpendBudgetConfig, SpendPeriod,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GeminiUsageTokens {
    pub audio_in: u64,
    pub audio_out: u64,
    pub text_in: u64,
    pub text_out: u64,
    pub thought: u64,
}

impl GeminiUsageTokens {
    pub fn total(&self) -> u64 {
        self.audio_in + self.audio_out + self.text_in + self.text_out + self.thought
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpendStatus {
    Ok,
    Warn,
    SoftStop,
    HardStop,
    Expired,
}

impl SpendStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::SoftStop => "soft_stop",
            Self::HardStop => "hard_stop",
            Self::Expired => "expired",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendSpendSnapshot {
    pub backend: GeminiBackendKind,
    pub period: SpendPeriod,
    pub period_key: String,
    pub spent_usd: f64,
    pub remaining_usd: f64,
    pub credit_usd: f64,
    pub warn_usd: f64,
    pub soft_stop_usd: f64,
    pub hard_stop_usd: f64,
    pub expires_at: Option<String>,
    pub status: SpendStatus,
}

impl BackendSpendSnapshot {
    /// New sessions are permitted only before soft_stop and before trial expiry.
    pub fn can_start_session(&self) -> bool {
        matches!(self.status, SpendStatus::Ok | SpendStatus::Warn)
    }

    /// Active sessions must terminate and fail over once hard_stop or expiry is reached.
    pub fn must_stop_active_session(&self) -> bool {
        matches!(self.status, SpendStatus::HardStop | SpendStatus::Expired)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CodexVoiceUsageSnapshot {
    pub rolling_5h_minutes: f64,
    pub rolling_24h_minutes: f64,
    pub rolling_7d_minutes: f64,
    pub sessions_5h: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CodexRateLimitSnapshot {
    pub plan_type: Option<String>,
    pub ordinary_usage_allowed: Option<bool>,
    pub primary_used_pct: Option<u32>,
    pub primary_resets_at: Option<i64>,
    pub secondary_used_pct: Option<u32>,
    pub secondary_resets_at: Option<i64>,
    pub fetched_at_epoch_secs: Option<i64>,
}

pub struct VoiceMeter {
    conn: Mutex<Connection>,
    codex_rate_limits: Mutex<Option<CodexRateLimitSnapshot>>,
}

pub fn month_utc_key(now: DateTime<Utc>) -> String {
    now.format("%Y-%m").to_string()
}

pub fn estimate_gemini_cost_usd(
    tokens: GeminiUsageTokens,
    pricing: &GeminiPricingConfig,
    safety_margin_multiplier: f64,
) -> f64 {
    let raw = (tokens.audio_in as f64 * pricing.audio_input_per_1m_usd
        + tokens.audio_out as f64 * pricing.audio_output_per_1m_usd
        + tokens.text_in as f64 * pricing.text_input_per_1m_usd
        + (tokens.text_out + tokens.thought) as f64 * pricing.text_output_per_1m_usd)
        / 1_000_000.0;
    let mult = if safety_margin_multiplier.is_finite() && safety_margin_multiplier >= 1.0 {
        safety_margin_multiplier
    } else {
        1.0
    };
    raw * mult
}

/// Adds one modality-detail array (`[{modality, tokenCount}]`) to the input or output counters.
/// Only an explicit `TEXT` modality is priced as text; a missing or unknown modality (AUDIO, IMAGE,
/// VIDEO, ...) is priced as audio (the 4x tier) so local metering never underestimates cost.
/// Returns whether at least one non-zero entry was seen.
fn add_modality_details(details: &Value, text: &mut u64, audio: &mut u64) -> bool {
    let Some(arr) = details.as_array() else {
        return false;
    };
    let mut saw = false;
    for item in arr {
        let count = item.get("tokenCount").and_then(Value::as_u64).unwrap_or(0);
        if count == 0 {
            continue;
        }
        saw = true;
        let is_text = item
            .get("modality")
            .and_then(Value::as_str)
            .is_some_and(|m| m.eq_ignore_ascii_case("TEXT"));
        if is_text {
            *text += count;
        } else {
            *audio += count;
        }
    }
    saw
}

/// Parses Gemini `usageMetadata` JSON into modality-separated token counts.
/// Falls back conservatively to audio pricing when the server omits modality details, accounts for
/// `toolUsePromptTokenCount`, and finally reconciles against `totalTokenCount` so any tokens the
/// frame reports but does not itemise are still billed (at the audio-output tier, the highest).
pub fn parse_usage_metadata(meta: &Value) -> Option<GeminiUsageTokens> {
    let obj = meta.as_object()?;
    let mut out = GeminiUsageTokens::default();

    let saw_prompt_details = obj
        .get("promptTokensDetails")
        .is_some_and(|d| add_modality_details(d, &mut out.text_in, &mut out.audio_in));
    if !saw_prompt_details
        && let Some(prompt_total) = obj.get("promptTokenCount").and_then(Value::as_u64)
    {
        out.audio_in += prompt_total;
    }

    let saw_tool_details = obj
        .get("toolUsePromptTokensDetails")
        .is_some_and(|d| add_modality_details(d, &mut out.text_in, &mut out.audio_in));
    if !saw_tool_details
        && let Some(tool_total) = obj.get("toolUsePromptTokenCount").and_then(Value::as_u64)
    {
        out.audio_in += tool_total;
    }

    let saw_resp_details = obj
        .get("responseTokensDetails")
        .or_else(|| obj.get("candidatesTokensDetails"))
        .is_some_and(|d| add_modality_details(d, &mut out.text_out, &mut out.audio_out));
    if !saw_resp_details
        && let Some(resp_total) = obj
            .get("responseTokenCount")
            .or_else(|| obj.get("candidatesTokenCount"))
            .and_then(Value::as_u64)
    {
        out.audio_out += resp_total;
    }

    if let Some(thoughts) = obj.get("thoughtsTokenCount").and_then(Value::as_u64) {
        out.thought += thoughts;
    }

    if let Some(total) = obj.get("totalTokenCount").and_then(Value::as_u64) {
        let accounted = out.total();
        if total > accounted {
            out.audio_out += total - accounted;
        }
    }

    if out.total() == 0 { None } else { Some(out) }
}

pub fn evaluate_spend_status(
    spent_usd: f64,
    budget: &SpendBudgetConfig,
    now: DateTime<Utc>,
) -> SpendStatus {
    // Fail-closed: Total/trial budgets (Vertex AI) MUST carry an active future cutoff date
    // so billing cannot spill onto the underlying card once promotional credit expires.
    if budget.period == SpendPeriod::Total {
        match budget.expires_at {
            Some(expiry) if now < expiry => {}
            _ => return SpendStatus::Expired,
        }
    } else if let Some(expiry) = budget.expires_at
        && now >= expiry
    {
        return SpendStatus::Expired;
    }

    if spent_usd >= budget.hard_stop_usd {
        SpendStatus::HardStop
    } else if spent_usd >= budget.soft_stop_usd {
        SpendStatus::SoftStop
    } else if spent_usd >= budget.warn_usd {
        SpendStatus::Warn
    } else {
        SpendStatus::Ok
    }
}

fn round_usd(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

impl VoiceMeter {
    pub fn open(db_path: &Path) -> rusqlite::Result<Self> {
        if let Some(parent) = db_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let conn = Connection::open(db_path)?;
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS gemini_usage_ledger (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 backend TEXT NOT NULL,
                 month_utc TEXT NOT NULL,
                 session_id TEXT NOT NULL,
                 model TEXT NOT NULL,
                 audio_in_tokens INTEGER NOT NULL DEFAULT 0,
                 audio_out_tokens INTEGER NOT NULL DEFAULT 0,
                 text_in_tokens INTEGER NOT NULL DEFAULT 0,
                 text_out_tokens INTEGER NOT NULL DEFAULT 0,
                 thought_tokens INTEGER NOT NULL DEFAULT 0,
                 estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_gemini_usage_backend_month
                 ON gemini_usage_ledger (backend, month_utc, created_at);
             CREATE TABLE IF NOT EXISTS codex_voice_usage (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 session_id TEXT NOT NULL,
                 audio_duration_ms INTEGER NOT NULL DEFAULT 0,
                 wall_duration_ms INTEGER NOT NULL DEFAULT 0,
                 created_at_epoch_ms INTEGER NOT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_codex_voice_usage_epoch
                 ON codex_voice_usage (created_at_epoch_ms DESC);",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
            codex_rate_limits: Mutex::new(None),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_gemini_usage(
        &self,
        backend: GeminiBackendKind,
        session_id: &str,
        model: &str,
        tokens: GeminiUsageTokens,
        pricing: &GeminiPricingConfig,
        safety_margin_multiplier: f64,
        budget: &SpendBudgetConfig,
    ) -> rusqlite::Result<BackendSpendSnapshot> {
        self.record_gemini_usage_at(
            backend,
            session_id,
            model,
            tokens,
            pricing,
            safety_margin_multiplier,
            budget,
            Utc::now(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_gemini_usage_at(
        &self,
        backend: GeminiBackendKind,
        session_id: &str,
        model: &str,
        tokens: GeminiUsageTokens,
        pricing: &GeminiPricingConfig,
        safety_margin_multiplier: f64,
        budget: &SpendBudgetConfig,
        now: DateTime<Utc>,
    ) -> rusqlite::Result<BackendSpendSnapshot> {
        let cost = estimate_gemini_cost_usd(tokens, pricing, safety_margin_multiplier);
        let month_key = month_utc_key(now);
        let created_at = now.format("%Y-%m-%dT%H:%M:%SZ").to_string();

        let conn = self.conn.lock().expect("voice meter sqlite lock");
        conn.execute(
            "INSERT INTO gemini_usage_ledger (
                backend, month_utc, session_id, model,
                audio_in_tokens, audio_out_tokens, text_in_tokens, text_out_tokens,
                thought_tokens, estimated_cost_usd, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                backend.as_str(),
                month_key,
                session_id,
                model,
                tokens.audio_in as i64,
                tokens.audio_out as i64,
                tokens.text_in as i64,
                tokens.text_out as i64,
                tokens.thought as i64,
                cost,
                created_at
            ],
        )?;
        Self::query_backend_spend_locked(&conn, backend, budget, now)
    }

    pub fn gemini_backend_spend(
        &self,
        backend: GeminiBackendKind,
        budget: &SpendBudgetConfig,
    ) -> rusqlite::Result<BackendSpendSnapshot> {
        self.gemini_backend_spend_at(backend, budget, Utc::now())
    }

    pub fn gemini_backend_spend_at(
        &self,
        backend: GeminiBackendKind,
        budget: &SpendBudgetConfig,
        now: DateTime<Utc>,
    ) -> rusqlite::Result<BackendSpendSnapshot> {
        let conn = self.conn.lock().expect("voice meter sqlite lock");
        Self::query_backend_spend_locked(&conn, backend, budget, now)
    }

    /// Total estimated Gemini Live spend across all backends in the UTC month of `now` (resets monthly).
    pub fn gemini_monthly_spent_usd_at(&self, now: DateTime<Utc>) -> rusqlite::Result<f64> {
        let conn = self.conn.lock().expect("voice meter sqlite lock");
        let mk = month_utc_key(now);
        let sum: f64 = conn.query_row(
            "SELECT COALESCE(SUM(estimated_cost_usd), 0.0)
             FROM gemini_usage_ledger
             WHERE month_utc = ?1",
            params![mk],
            |row| row.get(0),
        )?;
        Ok(round_usd(sum))
    }

    fn query_backend_spend_locked(
        conn: &Connection,
        backend: GeminiBackendKind,
        budget: &SpendBudgetConfig,
        now: DateTime<Utc>,
    ) -> rusqlite::Result<BackendSpendSnapshot> {
        let (spent_usd, period_key) = match budget.period {
            SpendPeriod::Total => {
                let sum: f64 = conn.query_row(
                    "SELECT COALESCE(SUM(estimated_cost_usd), 0.0)
                     FROM gemini_usage_ledger
                     WHERE backend = ?1",
                    params![backend.as_str()],
                    |row| row.get(0),
                )?;
                (sum, "total".to_string())
            }
            SpendPeriod::MonthlyUtc => {
                let mk = month_utc_key(now);
                let sum: f64 = conn.query_row(
                    "SELECT COALESCE(SUM(estimated_cost_usd), 0.0)
                     FROM gemini_usage_ledger
                     WHERE backend = ?1 AND month_utc = ?2",
                    params![backend.as_str(), mk],
                    |row| row.get(0),
                )?;
                (sum, mk)
            }
        };

        let status = evaluate_spend_status(spent_usd, budget, now);
        let remaining_usd = if status == SpendStatus::Expired {
            0.0
        } else {
            (budget.hard_stop_usd - spent_usd).max(0.0)
        };

        Ok(BackendSpendSnapshot {
            backend,
            period: budget.period,
            period_key,
            spent_usd: round_usd(spent_usd),
            remaining_usd: round_usd(remaining_usd),
            credit_usd: budget.credit_usd,
            warn_usd: budget.warn_usd,
            soft_stop_usd: budget.soft_stop_usd,
            hard_stop_usd: budget.hard_stop_usd,
            expires_at: budget
                .expires_at
                .map(|dt| dt.format("%Y-%m-%dT%H:%M:%SZ").to_string()),
            status,
        })
    }

    /// Selects the highest-priority Gemini backend that is enabled, configured, and within budget/expiry.
    pub fn select_gemini_backend_at(
        &self,
        gemini_cfg: &GeminiVoiceConfig,
        now: DateTime<Utc>,
    ) -> rusqlite::Result<Option<(GeminiBackendKind, BackendSpendSnapshot)>> {
        if !gemini_cfg.enabled {
            return Ok(None);
        }
        for &backend in &gemini_cfg.backend_order {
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
            let snap = self.gemini_backend_spend_at(backend, budget, now)?;
            if snap.can_start_session() {
                return Ok(Some((backend, snap)));
            }
        }
        Ok(None)
    }

    pub fn record_codex_voice_usage(
        &self,
        session_id: &str,
        audio_duration_ms: u64,
        wall_duration_ms: u64,
    ) -> rusqlite::Result<()> {
        self.record_codex_voice_usage_at(
            session_id,
            audio_duration_ms,
            wall_duration_ms,
            Utc::now(),
        )
    }

    pub fn record_codex_voice_usage_at(
        &self,
        session_id: &str,
        audio_duration_ms: u64,
        wall_duration_ms: u64,
        now: DateTime<Utc>,
    ) -> rusqlite::Result<()> {
        let epoch_ms = now.timestamp_millis();
        let created_at = now.format("%Y-%m-%dT%H:%M:%SZ").to_string();
        let conn = self.conn.lock().expect("voice meter sqlite lock");
        conn.execute(
            "INSERT INTO codex_voice_usage (
                session_id, audio_duration_ms, wall_duration_ms, created_at_epoch_ms, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                session_id,
                audio_duration_ms as i64,
                wall_duration_ms as i64,
                epoch_ms,
                created_at
            ],
        )?;
        Ok(())
    }

    pub fn codex_voice_usage(&self) -> rusqlite::Result<CodexVoiceUsageSnapshot> {
        self.codex_voice_usage_at(Utc::now())
    }

    pub fn codex_voice_usage_at(
        &self,
        now: DateTime<Utc>,
    ) -> rusqlite::Result<CodexVoiceUsageSnapshot> {
        let conn = self.conn.lock().expect("voice meter sqlite lock");
        let cutoff_5h = (now - Duration::hours(5)).timestamp_millis();
        let cutoff_24h = (now - Duration::hours(24)).timestamp_millis();
        let cutoff_7d = (now - Duration::days(7)).timestamp_millis();

        let (ms_5h, sessions_5h): (i64, i64) = conn.query_row(
            "SELECT COALESCE(SUM(MAX(audio_duration_ms, wall_duration_ms)), 0),
                    COUNT(DISTINCT session_id)
             FROM codex_voice_usage
             WHERE created_at_epoch_ms >= ?1",
            params![cutoff_5h],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let ms_24h: i64 = conn.query_row(
            "SELECT COALESCE(SUM(MAX(audio_duration_ms, wall_duration_ms)), 0)
             FROM codex_voice_usage
             WHERE created_at_epoch_ms >= ?1",
            params![cutoff_24h],
            |row| row.get(0),
        )?;
        let ms_7d: i64 = conn.query_row(
            "SELECT COALESCE(SUM(MAX(audio_duration_ms, wall_duration_ms)), 0)
             FROM codex_voice_usage
             WHERE created_at_epoch_ms >= ?1",
            params![cutoff_7d],
            |row| row.get(0),
        )?;

        Ok(CodexVoiceUsageSnapshot {
            rolling_5h_minutes: round_usd(ms_5h as f64 / 60_000.0),
            rolling_24h_minutes: round_usd(ms_24h as f64 / 60_000.0),
            rolling_7d_minutes: round_usd(ms_7d as f64 / 60_000.0),
            sessions_5h: sessions_5h.max(0) as u64,
        })
    }

    pub fn update_codex_rate_limits(&self, snapshot: CodexRateLimitSnapshot) {
        let mut guard = self
            .codex_rate_limits
            .lock()
            .expect("codex rate limits lock");
        *guard = Some(snapshot);
    }

    pub fn cached_codex_rate_limits(&self) -> Option<CodexRateLimitSnapshot> {
        self.codex_rate_limits
            .lock()
            .expect("codex rate limits lock")
            .clone()
    }
}
