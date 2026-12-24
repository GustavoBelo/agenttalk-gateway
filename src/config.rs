//! Server-side TOML configuration loader and validator.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Scopes a `[[tokens]]` entry may hold.
pub const VALID_SCOPES: &[&str] = &[
    "session:chat",
    "session:interrupt",
    "personal:read",
    "context:share",
    "notify:send",
];

/// Scopes a `[[web_users]]` entry may hold. `notify:send` is deliberately absent: `/v1/notify`
/// only accepts bearer tokens, so a cookie session could never use it.
pub const VALID_WEB_USER_SCOPES: &[&str] = &[
    "session:chat",
    "session:interrupt",
    "personal:read",
    "context:share",
];

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("config file not found: {0}")]
    NotFound(PathBuf),
    #[error("failed to read config: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid TOML config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("{0}")]
    Validation(String),
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub state_db: PathBuf,
    pub turn_timeout_seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterKind {
    Hermes,
    Mock,
}

impl AdapterKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hermes => "hermes",
            Self::Mock => "mock",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HermesTransport {
    Cli,
    Http,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoiceEngineId {
    #[serde(rename = "gemini-live")]
    GeminiLive,
    #[serde(rename = "gpt-live-subscription")]
    GptLiveSubscription,
    #[serde(rename = "local-cascade")]
    LocalCascade,
}

impl VoiceEngineId {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::GeminiLive => "gemini-live",
            Self::GptLiveSubscription => "gpt-live-subscription",
            Self::LocalCascade => "local-cascade",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gemini-live" => Some(Self::GeminiLive),
            "gpt-live-subscription" => Some(Self::GptLiveSubscription),
            "local-cascade" => Some(Self::LocalCascade),
            _ => None,
        }
    }

    pub fn is_cloud(&self) -> bool {
        matches!(self, Self::GeminiLive | Self::GptLiveSubscription)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GeminiBackendKind {
    #[serde(rename = "vertex")]
    Vertex,
    #[serde(rename = "ai-studio")]
    AiStudio,
}

impl GeminiBackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::AiStudio => "ai-studio",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vertex" | "vertex-ai" => Some(Self::Vertex),
            "ai-studio" | "aistudio" | "ai_studio" => Some(Self::AiStudio),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpendPeriod {
    Total,
    MonthlyUtc,
}

impl SpendPeriod {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Total => "total",
            Self::MonthlyUtc => "monthly_utc",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpendBudgetConfig {
    pub period: SpendPeriod,
    pub credit_usd: f64,
    pub warn_usd: f64,
    pub soft_stop_usd: f64,
    pub hard_stop_usd: f64,
    pub expires_at: Option<DateTime<Utc>>,
}

impl SpendBudgetConfig {
    pub fn default_vertex_trial() -> Self {
        // Fail-closed hard cutoff 2 days prior to trial expiry so billing lag cannot charge the card.
        let default_cutoff = DateTime::parse_from_rfc3339("2027-03-15T00:00:00Z")
            .expect("valid static RFC3339 cutoff")
            .with_timezone(&Utc);
        Self {
            period: SpendPeriod::Total,
            credit_usd: 250.0,
            warn_usd: 200.0,
            soft_stop_usd: 230.0,
            hard_stop_usd: 250.0,
            expires_at: Some(default_cutoff),
        }
    }

    pub fn default_ai_studio_monthly() -> Self {
        Self {
            period: SpendPeriod::MonthlyUtc,
            credit_usd: 10.0,
            warn_usd: 7.50,
            soft_stop_usd: 8.50,
            hard_stop_usd: 9.00,
            expires_at: None,
        }
    }

    fn validate(&self, label: &str) -> Result<(), ConfigError> {
        let vals = [
            ("credit_usd", self.credit_usd),
            ("warn_usd", self.warn_usd),
            ("soft_stop_usd", self.soft_stop_usd),
            ("hard_stop_usd", self.hard_stop_usd),
        ];
        for (name, v) in vals {
            if !v.is_finite() || v < 0.0 {
                return Err(ConfigError::Validation(format!(
                    "{label}.{name} must be a non-negative finite number"
                )));
            }
        }
        if self.warn_usd > self.soft_stop_usd {
            return Err(ConfigError::Validation(format!(
                "{label}.warn_usd must be <= soft_stop_usd"
            )));
        }
        if self.soft_stop_usd > self.hard_stop_usd {
            return Err(ConfigError::Validation(format!(
                "{label}.soft_stop_usd must be <= hard_stop_usd"
            )));
        }
        if self.credit_usd > 0.0 && self.hard_stop_usd > self.credit_usd {
            return Err(ConfigError::Validation(format!(
                "{label}.hard_stop_usd must be <= credit_usd"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct GeminiPricingConfig {
    pub audio_input_per_1m_usd: f64,
    pub audio_output_per_1m_usd: f64,
    pub text_input_per_1m_usd: f64,
    pub text_output_per_1m_usd: f64,
}

impl GeminiPricingConfig {
    /// Rejects NaN/inf/zero/negative rates: a zero or non-finite rate would silently disable the
    /// spend cap by pricing real usage at $0.
    pub fn validate(&self, label: &str) -> Result<(), ConfigError> {
        let vals = [
            ("audio_input_per_1m_usd", self.audio_input_per_1m_usd),
            ("audio_output_per_1m_usd", self.audio_output_per_1m_usd),
            ("text_input_per_1m_usd", self.text_input_per_1m_usd),
            ("text_output_per_1m_usd", self.text_output_per_1m_usd),
        ];
        for (name, v) in vals {
            if !v.is_finite() || v <= 0.0 {
                return Err(ConfigError::Validation(format!(
                    "{label}.{name} must be a finite number > 0"
                )));
            }
        }
        Ok(())
    }
}

impl Default for GeminiPricingConfig {
    fn default() -> Self {
        Self {
            audio_input_per_1m_usd: 3.00,
            audio_output_per_1m_usd: 12.00,
            text_input_per_1m_usd: 0.75,
            text_output_per_1m_usd: 4.50,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VertexBackendConfig {
    pub enabled: bool,
    pub project_id: String,
    pub location: String,
    pub endpoint: String,
    pub model: String,
    pub credentials_path: Option<PathBuf>,
    pub access_token_env: String,
    pub token_uri_override: Option<String>,
    pub budget: SpendBudgetConfig,
}

impl Default for VertexBackendConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            project_id: String::new(),
            location: "us-central1".into(),
            endpoint: String::new(),
            model: "gemini-live-2.5-flash-native-audio".into(),
            credentials_path: None,
            access_token_env: String::new(),
            token_uri_override: None,
            budget: SpendBudgetConfig::default_vertex_trial(),
        }
    }
}

impl VertexBackendConfig {
    pub fn resolved_endpoint(&self) -> String {
        if !self.endpoint.trim().is_empty() {
            return self.endpoint.trim().to_string();
        }
        let loc = if self.location.trim().is_empty() {
            "us-central1"
        } else {
            self.location.trim()
        };
        format!(
            "wss://{loc}-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent"
        )
    }

    pub fn resolved_model_resource(&self) -> String {
        let model = self.model.trim();
        if model.starts_with("projects/") {
            return model.to_string();
        }
        let clean_model = model.strip_prefix("models/").unwrap_or(model);
        let loc = if self.location.trim().is_empty() {
            "us-central1"
        } else {
            self.location.trim()
        };
        format!(
            "projects/{}/locations/{loc}/publishers/google/models/{clean_model}",
            self.project_id.trim()
        )
    }

    /// Checks whether credentials and project configuration appear available without reading secrets.
    pub fn is_configured(&self) -> bool {
        if !self.enabled || self.project_id.trim().is_empty() {
            return false;
        }
        if !self.access_token_env.is_empty()
            && env::var(&self.access_token_env)
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false)
        {
            return true;
        }
        if let Some(ref p) = self.credentials_path {
            return p.is_file();
        }
        if let Ok(env_path) = env::var("GOOGLE_APPLICATION_CREDENTIALS")
            && !env_path.trim().is_empty()
            && Path::new(env_path.trim()).is_file()
        {
            return true;
        }
        default_adc_path().is_some_and(|p| p.is_file())
    }
}

#[derive(Clone)]
pub struct AiStudioBackendConfig {
    pub enabled: bool,
    pub api_key_env: String,
    pub api_key_file: Option<PathBuf>,
    pub api_key: String,
    pub endpoint: String,
    pub model: String,
    pub budget: SpendBudgetConfig,
}

// Manual Debug so `{:?}` of the config (logs, panics, test failures) can never print the API key.
impl std::fmt::Debug for AiStudioBackendConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AiStudioBackendConfig")
            .field("enabled", &self.enabled)
            .field("api_key_env", &self.api_key_env)
            .field("api_key_file", &self.api_key_file)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    "<unset>"
                } else {
                    "<redacted>"
                },
            )
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("budget", &self.budget)
            .finish()
    }
}

impl Default for AiStudioBackendConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            api_key_env: "AGENTTALK_GEMINI_API_KEY".into(),
            api_key_file: None,
            api_key: String::new(),
            endpoint: "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent".into(),
            model: "models/gemini-2.5-flash-native-audio-preview-12-2025".into(),
            budget: SpendBudgetConfig::default_ai_studio_monthly(),
        }
    }
}

impl AiStudioBackendConfig {
    pub fn is_configured(&self) -> bool {
        self.enabled && !self.api_key.trim().is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct GeminiVoiceConfig {
    pub enabled: bool,
    pub backend_order: Vec<GeminiBackendKind>,
    pub voice: String,
    pub context_compression_trigger_tokens: u32,
    pub context_compression_target_tokens: u32,
    pub safety_margin_multiplier: f64,
    /// Native-audio models adapt tone to the user's emotional cues (`enableAffectiveDialog`).
    pub affective_dialog: bool,
    pub pricing: GeminiPricingConfig,
    pub vertex: VertexBackendConfig,
    pub ai_studio: AiStudioBackendConfig,
}

impl Default for GeminiVoiceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend_order: vec![GeminiBackendKind::Vertex, GeminiBackendKind::AiStudio],
            voice: "Charon".into(),
            context_compression_trigger_tokens: 10_000,
            context_compression_target_tokens: 4_000,
            safety_margin_multiplier: 1.15,
            affective_dialog: false,
            pricing: GeminiPricingConfig::default(),
            vertex: VertexBackendConfig::default(),
            ai_studio: AiStudioBackendConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CodexTransport {
    WebRtc,
    WebSocket,
}

impl CodexTransport {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::WebRtc => "webrtc",
            Self::WebSocket => "websocket",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CodexLiveConfig {
    pub enabled: bool,
    pub codex_bin: String,
    pub codex_home: Option<PathBuf>,
    pub transport: CodexTransport,
    pub webrtc_helper: Option<PathBuf>,
    pub webrtc_python_bin: Option<String>,
    pub protocol_version: String,
    pub voice: String,
    pub agent_model: Option<String>,
    pub delegation_ack_filler: bool,
    pub max_weekly_quota_pct: u32,
    pub max_5h_voice_minutes: f64,
    pub rate_limit_poll_seconds: u64,
}

impl Default for CodexLiveConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            codex_bin: "codex".into(),
            codex_home: None,
            // Default to WebRTC because codex-cli 0.177.4 rejects websocket transport on ChatGPT subscription auth.
            transport: CodexTransport::WebRtc,
            webrtc_helper: None,
            webrtc_python_bin: None,
            protocol_version: "v3".into(),
            voice: "cove".into(),
            agent_model: None,
            delegation_ack_filler: true,
            max_weekly_quota_pct: 85,
            max_5h_voice_minutes: 12.0,
            rate_limit_poll_seconds: 60,
        }
    }
}

/// Limits for documents a client attaches to a live voice session (see `voice::documents`).
#[derive(Debug, Clone)]
pub struct DocumentConfig {
    pub max_upload_bytes: usize,
    pub max_files_per_session: usize,
    pub max_extract_chars: usize,
    pub max_total_chars: usize,
    pub max_pdf_pages: u32,
    pub extract_timeout_seconds: u64,
    pub pdftotext_bin: String,
}

impl Default for DocumentConfig {
    fn default() -> Self {
        Self {
            max_upload_bytes: 8 * 1024 * 1024,
            max_files_per_session: 4,
            max_extract_chars: 12_000,
            max_total_chars: 30_000,
            max_pdf_pages: 40,
            extract_timeout_seconds: 10,
            pdftotext_bin: "pdftotext".into(),
        }
    }
}

impl DocumentConfig {
    // Hard ceilings: the loader refuses any `[voice.documents]` value above them, so a
    // misconfigured server still cannot allow unbounded uploads or extraction.
    pub const MAX_UPLOAD_BYTES_CEILING: usize = 32 * 1024 * 1024;
    pub const MAX_FILES_PER_SESSION_CEILING: usize = 8;
    pub const MAX_EXTRACT_CHARS_CEILING: usize = 60_000;
    pub const MAX_TOTAL_CHARS_CEILING: usize = 100_000;
    pub const MAX_PDF_PAGES_CEILING: u32 = 200;
    pub const MAX_EXTRACT_TIMEOUT_SECONDS_CEILING: u64 = 60;
}

#[derive(Debug, Clone)]
pub struct VoiceConfig {
    pub engine_order: Vec<VoiceEngineId>,
    pub default_language: String,
    pub max_delegation_reply_chars: usize,
    /// A stuck backend turn must not hold the call: past this limit the turn is dropped and
    /// the backend agent interrupted, so the next request runs instead of queueing behind it.
    pub delegation_timeout_seconds: f64,
    pub gemini: GeminiVoiceConfig,
    pub codex_live: CodexLiveConfig,
    pub documents: DocumentConfig,
    pub coding_dispatch: CodingDispatchConfig,
}

/// HMAC key bytes that never print: `{:?}` of the config must not leak the secret into logs.
#[derive(Clone, Default)]
pub struct SecretBytes(pub Vec<u8>);

impl std::fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretBytes(<redacted>)")
    }
}

/// Voice coding dispatch (`[voice.coding_dispatch]`): the voice model may *plan* a coding task,
/// and only the user's own spoken magic phrase, verified by the gateway, executes it.
#[derive(Debug, Clone)]
pub struct CodingDispatchConfig {
    pub enabled: bool,
    pub webhook_url: Option<String>,
    pub hmac_secret_file: Option<PathBuf>,
    pub hmac_secret_env: Option<String>,
    /// Resolved from the file or the environment variable when the config loads.
    pub hmac_secret: SecretBytes,
    /// Hex SHA-256 of the normalized phrase; the phrase itself is never stored.
    pub magic_phrase_sha256: Option<String>,
    pub allowed_projects: Vec<String>,
    pub allowed_subjects: Vec<String>,
    pub approval_ttl_secs: u64,
}

impl Default for CodingDispatchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            webhook_url: None,
            hmac_secret_file: None,
            hmac_secret_env: None,
            hmac_secret: SecretBytes::default(),
            magic_phrase_sha256: None,
            allowed_projects: vec![],
            allowed_subjects: vec![],
            approval_ttl_secs: 300,
        }
    }
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            engine_order: vec![
                VoiceEngineId::GeminiLive,
                VoiceEngineId::GptLiveSubscription,
                VoiceEngineId::LocalCascade,
            ],
            default_language: "pt-BR".into(),
            max_delegation_reply_chars: 3500,
            delegation_timeout_seconds: 60.0,
            gemini: GeminiVoiceConfig::default(),
            codex_live: CodexLiveConfig::default(),
            documents: DocumentConfig::default(),
            coding_dispatch: CodingDispatchConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct AgentVoiceConfig {
    pub display_name: Option<String>,
    pub engine_order: Option<Vec<VoiceEngineId>>,
    pub gemini_voice: Option<String>,
    pub codex_voice: Option<String>,
    pub allow_cloud_personal: bool,
    pub system_persona: Option<String>,
}

/// How much work a delegated request needs, which picks the backend model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DelegationDepth {
    /// Lookups, simple actions and CRUD.
    #[default]
    Quick,
    /// Multi-step planning, long analysis or hard reasoning.
    Deep,
}

impl DelegationDepth {
    /// Anything but an explicit "deep" is quick, so a malformed argument never upgrades a call
    /// to the more expensive model.
    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("deep") {
            Self::Deep
        } else {
            Self::Quick
        }
    }
}

/// Per-depth backend model and reasoning effort for one agent (`[agents.<name>.models]`).
/// Every field is optional; an unset one falls back to the agent's own `model` / `reasoning`.
#[derive(Debug, Clone, Default)]
pub struct AgentModelsConfig {
    pub quick: Option<String>,
    pub deep: Option<String>,
    pub quick_reasoning: Option<String>,
    pub deep_reasoning: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub name: String,
    pub adapter: AdapterKind,
    pub transport: HermesTransport,
    pub profile: String,
    pub ssh_host: String,
    pub hermes_bin: String,
    pub source_prefix: String,
    pub general_toolsets: Vec<String>,
    pub personal_read_toolsets: Vec<String>,
    pub read_only_guardrail: bool,
    pub reasoning: String,
    pub model: String,
    pub models: AgentModelsConfig,
    pub base_url: String,
    pub api_key_env: String,
    pub api_key: String,
    pub supports_interrupt: bool,
    pub mock_delay_ms: u64,
    pub voice: AgentVoiceConfig,
}

impl AgentConfig {
    /// Backend model for a delegation depth. Empty means the backend's own default.
    pub fn model_for(&self, depth: DelegationDepth) -> &str {
        let override_model = match depth {
            DelegationDepth::Quick => &self.models.quick,
            DelegationDepth::Deep => &self.models.deep,
        };
        override_model.as_deref().unwrap_or(self.model.as_str())
    }

    /// Reasoning effort for a delegation depth. Empty means the backend's own default.
    pub fn reasoning_for(&self, depth: DelegationDepth) -> &str {
        let override_reasoning = match depth {
            DelegationDepth::Quick => &self.models.quick_reasoning,
            DelegationDepth::Deep => &self.models.deep_reasoning,
        };
        override_reasoning
            .as_deref()
            .unwrap_or(self.reasoning.as_str())
    }
}

#[derive(Debug, Clone)]
pub struct WebConfig {
    pub enabled: bool,
    pub cookie_secure: bool,
    pub session_ttl_days: u64,
    pub app_title: String,
    pub push: WebPushConfig,
}

/// Web Push settings (`[web.push]`). Off unless `enabled = true`.
#[derive(Debug, Clone, Default)]
pub struct WebPushConfig {
    pub enabled: bool,
    pub vapid_public_key: String,
    pub vapid_private_key_file: Option<PathBuf>,
    pub subject: String,
    /// Test-only: accept `http://` and loopback/private push endpoints. Leaving this off keeps a
    /// logged-in user from turning the gateway into a request client for internal services.
    pub allow_private_endpoints: bool,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            cookie_secure: true,
            session_ttl_days: 30,
            app_title: "AgentTalk Voice".into(),
            push: WebPushConfig::default(),
        }
    }
}

#[derive(Clone)]
pub struct WebUserConfig {
    pub username: String,
    pub display_name: String,
    pub password_hash: String,
    pub subject: String,
    pub agent: String,
    pub channel: String,
    pub scopes: BTreeSet<String>,
    pub allowed_context_sources: Vec<String>,
}

// Manual Debug so `{:?}` of GatewayConfig never prints password hashes.
impl std::fmt::Debug for WebUserConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebUserConfig")
            .field("username", &self.username)
            .field("display_name", &self.display_name)
            .field(
                "password_hash",
                &if self.password_hash.is_empty() {
                    "<unset>"
                } else {
                    "<redacted>"
                },
            )
            .field("subject", &self.subject)
            .field("agent", &self.agent)
            .field("channel", &self.channel)
            .field("scopes", &self.scopes)
            .field("allowed_context_sources", &self.allowed_context_sources)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct TokenPrincipal {
    pub client_id: String,
    pub subject: String,
    pub display_name: Option<String>,
    pub token: String,
    pub channel: String,
    pub agent: String,
    pub scopes: BTreeSet<String>,
    pub allowed_context_sources: Vec<String>,
    pub allowed_notify_subjects: Vec<String>,
}

impl TokenPrincipal {
    pub fn has_scope(&self, scope: &str) -> bool {
        if scope == "session:interrupt" && self.scopes.contains("session:chat") {
            return true;
        }
        self.scopes.contains(scope)
    }

    pub fn speaker_label(&self) -> &str {
        self.display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(self.subject.as_str())
    }
}

#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub server: ServerConfig,
    pub voice: VoiceConfig,
    pub web: WebConfig,
    pub agents: BTreeMap<String, AgentConfig>,
    pub tokens: Vec<TokenPrincipal>,
    pub web_users: Vec<WebUserConfig>,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    #[serde(default)]
    server: RawServerConfig,
    #[serde(default)]
    voice: Option<RawVoiceConfig>,
    #[serde(default)]
    web: Option<RawWebConfig>,
    #[serde(default)]
    agents: BTreeMap<String, RawAgentConfig>,
    #[serde(default)]
    tokens: Vec<RawTokenConfig>,
    #[serde(default)]
    web_users: Vec<RawWebUserConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct RawWebConfig {
    enabled: Option<bool>,
    cookie_secure: Option<bool>,
    session_ttl_days: Option<u64>,
    app_title: Option<String>,
    push: Option<RawWebPushConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct RawWebPushConfig {
    enabled: Option<bool>,
    vapid_public_key: Option<String>,
    vapid_private_key_file: Option<String>,
    subject: Option<String>,
    allow_private_endpoints: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct RawServerConfig {
    host: Option<String>,
    port: Option<u16>,
    state_db: Option<String>,
    turn_timeout_seconds: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawVoiceConfig {
    engine_order: Option<Vec<String>>,
    default_language: Option<String>,
    max_delegation_reply_chars: Option<usize>,
    delegation_timeout_seconds: Option<f64>,
    gemini: Option<RawGeminiVoiceConfig>,
    codex_live: Option<RawCodexLiveConfig>,
    documents: Option<RawDocumentConfig>,
    coding_dispatch: Option<RawCodingDispatchConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct RawCodingDispatchConfig {
    enabled: Option<bool>,
    webhook_url: Option<String>,
    hmac_secret_file: Option<String>,
    hmac_secret_env: Option<String>,
    magic_phrase_sha256: Option<String>,
    #[serde(default)]
    allowed_projects: Vec<String>,
    #[serde(default)]
    allowed_subjects: Vec<String>,
    approval_ttl_secs: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawDocumentConfig {
    max_upload_bytes: Option<usize>,
    max_files_per_session: Option<usize>,
    max_extract_chars: Option<usize>,
    max_total_chars: Option<usize>,
    max_pdf_pages: Option<u32>,
    extract_timeout_seconds: Option<u64>,
    pdftotext_bin: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawGeminiPricingConfig {
    audio_input_per_1m_usd: Option<f64>,
    audio_output_per_1m_usd: Option<f64>,
    text_input_per_1m_usd: Option<f64>,
    text_output_per_1m_usd: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawVertexBackendConfig {
    enabled: Option<bool>,
    project_id: Option<String>,
    project_id_env: Option<String>,
    location: Option<String>,
    endpoint: Option<String>,
    model: Option<String>,
    credentials_path: Option<String>,
    access_token_env: Option<String>,
    token_uri_override: Option<String>,
    trial_credit_usd: Option<f64>,
    credit_usd: Option<f64>,
    warn_usd: Option<f64>,
    soft_stop_usd: Option<f64>,
    hard_stop_usd: Option<f64>,
    expires_at: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawAiStudioBackendConfig {
    enabled: Option<bool>,
    api_key_env: Option<String>,
    api_key_file: Option<String>,
    endpoint: Option<String>,
    model: Option<String>,
    monthly_credit_usd: Option<f64>,
    credit_usd: Option<f64>,
    warn_usd: Option<f64>,
    soft_stop_usd: Option<f64>,
    hard_stop_usd: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawGeminiVoiceConfig {
    enabled: Option<bool>,
    backend_order: Option<Vec<String>>,
    voice: Option<String>,
    context_compression_trigger_tokens: Option<u32>,
    context_compression_target_tokens: Option<u32>,
    safety_margin_multiplier: Option<f64>,
    affective_dialog: Option<bool>,
    pricing: Option<RawGeminiPricingConfig>,
    vertex: Option<RawVertexBackendConfig>,
    ai_studio: Option<RawAiStudioBackendConfig>,
    // Flat shorthand fields mapped to ai_studio when [voice.gemini.ai_studio] is omitted.
    api_key_env: Option<String>,
    endpoint: Option<String>,
    model: Option<String>,
    monthly_credit_usd: Option<f64>,
    warn_usd: Option<f64>,
    soft_stop_usd: Option<f64>,
    hard_stop_usd: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawCodexLiveConfig {
    enabled: Option<bool>,
    codex_bin: Option<String>,
    codex_home: Option<String>,
    transport: Option<String>,
    webrtc_helper: Option<String>,
    webrtc_python_bin: Option<String>,
    protocol_version: Option<String>,
    voice: Option<String>,
    agent_model: Option<String>,
    delegation_ack_filler: Option<bool>,
    max_weekly_quota_pct: Option<u32>,
    max_5h_voice_minutes: Option<f64>,
    rate_limit_poll_seconds: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawAgentVoiceConfig {
    display_name: Option<String>,
    engine_order: Option<Vec<String>>,
    gemini_voice: Option<String>,
    codex_voice: Option<String>,
    allow_cloud_personal: Option<bool>,
    system_persona: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawAgentConfig {
    adapter: String,
    transport: Option<String>,
    profile: Option<String>,
    ssh_host: Option<String>,
    hermes_bin: Option<String>,
    source_prefix: Option<String>,
    general_toolsets: Option<Vec<String>>,
    personal_read_toolsets: Option<Vec<String>>,
    read_only_guardrail: Option<bool>,
    reasoning: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    api_key_env: Option<String>,
    api_key: Option<String>,
    supports_interrupt: Option<bool>,
    mock_delay_ms: Option<u64>,
    voice: Option<RawAgentVoiceConfig>,
    models: Option<RawAgentModelsConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct RawAgentModelsConfig {
    quick: Option<String>,
    deep: Option<String>,
    quick_reasoning: Option<String>,
    deep_reasoning: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawTokenConfig {
    client_id: String,
    subject: String,
    display_name: Option<String>,
    token_env: Option<String>,
    token: Option<String>,
    channel: String,
    agent: String,
    #[serde(default)]
    scopes: Vec<String>,
    #[serde(default)]
    allowed_context_sources: Vec<String>,
    #[serde(default)]
    allowed_notify_subjects: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RawWebUserConfig {
    username: String,
    display_name: String,
    password_hash: String,
    subject: String,
    agent: String,
    channel: Option<String>,
    scopes: Option<Vec<String>>,
    #[serde(default)]
    allowed_context_sources: Vec<String>,
}

fn clean_list(items: Vec<String>) -> Vec<String> {
    items
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_agent_models(raw: Option<RawAgentModelsConfig>) -> AgentModelsConfig {
    fn clean(value: Option<String>) -> Option<String> {
        value
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
    let raw = raw.unwrap_or_default();
    AgentModelsConfig {
        quick: clean(raw.quick),
        deep: clean(raw.deep),
        quick_reasoning: clean(raw.quick_reasoning),
        deep_reasoning: clean(raw.deep_reasoning),
    }
}

pub fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/")
        && let Ok(home) = env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    if trimmed == "~"
        && let Ok(home) = env::var("HOME")
    {
        return PathBuf::from(home);
    }
    PathBuf::from(trimmed)
}

pub fn default_adc_path() -> Option<PathBuf> {
    let home = env::var("HOME").ok()?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("gcloud")
            .join("application_default_credentials.json"),
    )
}

fn parse_engine_order(raw: Vec<String>, field: &str) -> Result<Vec<VoiceEngineId>, ConfigError> {
    let mut out = Vec::with_capacity(raw.len());
    for entry in raw {
        let id = VoiceEngineId::parse(&entry).ok_or_else(|| {
            ConfigError::Validation(format!("Unknown voice engine '{entry}' in {field}"))
        })?;
        if !out.contains(&id) {
            out.push(id);
        }
    }
    if out.is_empty() {
        return Err(ConfigError::Validation(format!(
            "{field} must list at least one voice engine"
        )));
    }
    Ok(out)
}

fn parse_expiry(raw: Option<String>, label: &str) -> Result<Option<DateTime<Utc>>, ConfigError> {
    let Some(s) = raw.map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if let Ok(dt) = DateTime::parse_from_rfc3339(&s) {
        return Ok(Some(dt.with_timezone(&Utc)));
    }
    // Fail-closed: a date-only cutoff means the START of that UTC day, so the stated day itself is
    // already past the cutoff and billing can never spill into the last hours before credit expiry.
    if let Ok(date) = NaiveDate::parse_from_str(&s, "%Y-%m-%d")
        && let Some(ndt) = date.and_hms_opt(0, 0, 0)
    {
        return Ok(Some(DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc)));
    }
    Err(ConfigError::Validation(format!(
        "Invalid expiry date '{s}' in {label}.expires_at (expected RFC3339 or YYYY-MM-DD)"
    )))
}

fn parse_voice_config(
    raw_opt: Option<RawVoiceConfig>,
    base_dir: &Path,
) -> Result<VoiceConfig, ConfigError> {
    let mut cfg = VoiceConfig::default();
    let Some(raw) = raw_opt else {
        return Ok(cfg);
    };

    if let Some(order) = raw.engine_order {
        cfg.engine_order = parse_engine_order(order, "voice.engine_order")?;
    }
    if let Some(lang) = raw
        .default_language
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        cfg.default_language = lang;
    }
    if let Some(max_chars) = raw.max_delegation_reply_chars {
        if max_chars == 0 {
            return Err(ConfigError::Validation(
                "voice.max_delegation_reply_chars must be > 0".into(),
            ));
        }
        cfg.max_delegation_reply_chars = max_chars;
    }
    if let Some(secs) = raw.delegation_timeout_seconds {
        if !secs.is_finite() || !(5.0..=900.0).contains(&secs) {
            return Err(ConfigError::Validation(
                "voice.delegation_timeout_seconds must be between 5 and 900".into(),
            ));
        }
        cfg.delegation_timeout_seconds = secs;
    }

    if let Some(rg) = raw.gemini {
        let mut g = GeminiVoiceConfig {
            enabled: rg.enabled.unwrap_or(false),
            ..GeminiVoiceConfig::default()
        };
        if let Some(order) = rg.backend_order {
            let mut parsed = Vec::new();
            for item in order {
                let b = GeminiBackendKind::parse(&item).ok_or_else(|| {
                    ConfigError::Validation(format!(
                        "Unknown Gemini backend '{item}' in voice.gemini.backend_order"
                    ))
                })?;
                if !parsed.contains(&b) {
                    parsed.push(b);
                }
            }
            if parsed.is_empty() {
                return Err(ConfigError::Validation(
                    "voice.gemini.backend_order must not be empty".into(),
                ));
            }
            g.backend_order = parsed;
        }
        if let Some(voice) = rg
            .voice
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            g.voice = voice;
        }
        if let Some(v) = rg.context_compression_trigger_tokens {
            g.context_compression_trigger_tokens = v;
        }
        if let Some(v) = rg.context_compression_target_tokens {
            g.context_compression_target_tokens = v;
        }
        if let Some(v) = rg.affective_dialog {
            g.affective_dialog = v;
        }
        if let Some(mult) = rg.safety_margin_multiplier {
            if !mult.is_finite() || mult < 1.0 {
                return Err(ConfigError::Validation(
                    "voice.gemini.safety_margin_multiplier must be >= 1.0".into(),
                ));
            }
            g.safety_margin_multiplier = mult;
        }
        if let Some(rp) = rg.pricing {
            let mut p = GeminiPricingConfig::default();
            if let Some(v) = rp.audio_input_per_1m_usd {
                p.audio_input_per_1m_usd = v;
            }
            if let Some(v) = rp.audio_output_per_1m_usd {
                p.audio_output_per_1m_usd = v;
            }
            if let Some(v) = rp.text_input_per_1m_usd {
                p.text_input_per_1m_usd = v;
            }
            if let Some(v) = rp.text_output_per_1m_usd {
                p.text_output_per_1m_usd = v;
            }
            p.validate("voice.gemini.pricing")?;
            g.pricing = p;
        }

        if let Some(rv) = rg.vertex {
            let mut v = VertexBackendConfig {
                enabled: rv.enabled.unwrap_or(false),
                ..VertexBackendConfig::default()
            };
            let env_proj = rv
                .project_id_env
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|k| env::var(k).ok())
                .unwrap_or_default();
            v.project_id = if !env_proj.trim().is_empty() {
                env_proj.trim().to_string()
            } else {
                rv.project_id.unwrap_or_default().trim().to_string()
            };
            if let Some(loc) = rv
                .location
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                v.location = loc;
            }
            if let Some(ep) = rv
                .endpoint
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                v.endpoint = ep;
            }
            if let Some(m) = rv
                .model
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                v.model = m;
            }
            if let Some(cp) = rv
                .credentials_path
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                let expanded = expand_tilde(&cp);
                v.credentials_path = Some(if expanded.is_absolute() {
                    expanded
                } else {
                    base_dir.join(expanded)
                });
            }
            if let Some(tok_env) = rv
                .access_token_env
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                v.access_token_env = tok_env;
            }
            v.token_uri_override = rv
                .token_uri_override
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            if let Some(c) = rv.trial_credit_usd.or(rv.credit_usd) {
                v.budget.credit_usd = c;
            }
            if let Some(w) = rv.warn_usd {
                v.budget.warn_usd = w;
            }
            if let Some(ss) = rv.soft_stop_usd {
                v.budget.soft_stop_usd = ss;
            }
            if let Some(hs) = rv.hard_stop_usd {
                v.budget.hard_stop_usd = hs;
            }
            if rv.expires_at.is_some() {
                v.budget.expires_at = parse_expiry(rv.expires_at, "voice.gemini.vertex")?;
            }
            v.budget.validate("voice.gemini.vertex")?;
            g.vertex = v;
        }

        let has_flat_ai_studio = rg.api_key_env.is_some()
            || rg.endpoint.is_some()
            || rg.model.is_some()
            || rg.monthly_credit_usd.is_some()
            || rg.warn_usd.is_some()
            || rg.soft_stop_usd.is_some()
            || rg.hard_stop_usd.is_some();

        if rg.ai_studio.is_some() || has_flat_ai_studio {
            // An explicit (even empty) `[voice.gemini.ai_studio]` table never enables the backend by
            // itself; only the legacy flat shorthand inherits the parent `enabled` flag.
            let explicit_table = rg.ai_studio.is_some();
            let ra = rg.ai_studio.unwrap_or_default();
            let mut a = AiStudioBackendConfig {
                enabled: ra
                    .enabled
                    .unwrap_or(if explicit_table { false } else { g.enabled }),
                ..AiStudioBackendConfig::default()
            };
            if let Some(env_name) = ra
                .api_key_env
                .or(rg.api_key_env)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                a.api_key_env = env_name;
            }
            if let Some(key_file) = ra
                .api_key_file
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                let expanded = expand_tilde(&key_file);
                a.api_key_file = Some(if expanded.is_absolute() {
                    expanded
                } else {
                    base_dir.join(expanded)
                });
            }
            if !a.api_key_env.is_empty() {
                a.api_key = env::var(&a.api_key_env)
                    .unwrap_or_default()
                    .trim()
                    .to_string();
            }
            if a.api_key.is_empty()
                && let Some(ref key_path) = a.api_key_file
                && let Ok(content) = fs::read_to_string(key_path)
            {
                a.api_key = content.trim().to_string();
            }
            if let Some(ep) = ra
                .endpoint
                .or(rg.endpoint)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                a.endpoint = ep;
            }
            if let Some(m) = ra
                .model
                .or(rg.model)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                a.model = m;
            }
            if let Some(c) = ra
                .monthly_credit_usd
                .or(ra.credit_usd)
                .or(rg.monthly_credit_usd)
            {
                a.budget.credit_usd = c;
            }
            if let Some(w) = ra.warn_usd.or(rg.warn_usd) {
                a.budget.warn_usd = w;
            }
            if let Some(ss) = ra.soft_stop_usd.or(rg.soft_stop_usd) {
                a.budget.soft_stop_usd = ss;
            }
            if let Some(hs) = ra.hard_stop_usd.or(rg.hard_stop_usd) {
                a.budget.hard_stop_usd = hs;
            }
            a.budget.validate("voice.gemini.ai_studio")?;
            g.ai_studio = a;
        }

        cfg.gemini = g;
    }

    if let Some(rc) = raw.codex_live {
        let mut c = CodexLiveConfig {
            enabled: rc.enabled.unwrap_or(false),
            ..CodexLiveConfig::default()
        };
        if let Some(bin) = rc
            .codex_bin
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            c.codex_bin = expand_tilde(&bin).to_string_lossy().to_string();
        }
        if let Some(home) = rc
            .codex_home
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            let expanded = expand_tilde(&home);
            c.codex_home = Some(if expanded.is_absolute() {
                expanded
            } else {
                base_dir.join(expanded)
            });
        }
        if let Some(t) = rc.transport {
            c.transport = match t.trim().to_ascii_lowercase().as_str() {
                "webrtc" => CodexTransport::WebRtc,
                "websocket" | "ws" => CodexTransport::WebSocket,
                other => {
                    return Err(ConfigError::Validation(format!(
                        "Unsupported voice.codex_live.transport: '{other}'"
                    )));
                }
            };
        }
        if let Some(helper) = rc
            .webrtc_helper
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            let expanded = expand_tilde(&helper);
            c.webrtc_helper = Some(if expanded.is_absolute() {
                expanded
            } else {
                base_dir.join(expanded)
            });
        }
        c.webrtc_python_bin = rc
            .webrtc_python_bin
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if let Some(ver) = rc
            .protocol_version
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            c.protocol_version = ver;
        }
        if let Some(v) = rc
            .voice
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            c.voice = v;
        }
        c.agent_model = rc
            .agent_model
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if let Some(filler) = rc.delegation_ack_filler {
            c.delegation_ack_filler = filler;
        }
        if let Some(pct) = rc.max_weekly_quota_pct {
            if pct == 0 || pct > 100 {
                return Err(ConfigError::Validation(
                    "voice.codex_live.max_weekly_quota_pct must be between 1 and 100".into(),
                ));
            }
            c.max_weekly_quota_pct = pct;
        }
        if let Some(mins) = rc.max_5h_voice_minutes {
            if !mins.is_finite() || mins <= 0.0 {
                return Err(ConfigError::Validation(
                    "voice.codex_live.max_5h_voice_minutes must be > 0".into(),
                ));
            }
            c.max_5h_voice_minutes = mins;
        }
        if let Some(poll) = rc.rate_limit_poll_seconds {
            if poll == 0 {
                return Err(ConfigError::Validation(
                    "voice.codex_live.rate_limit_poll_seconds must be > 0".into(),
                ));
            }
            c.rate_limit_poll_seconds = poll;
        }
        // A shared/default CODEX_HOME would reuse another tool's ChatGPT login (and quota), so an
        // isolated home must be named explicitly before the engine can be enabled.
        if c.enabled && c.codex_home.is_none() {
            return Err(ConfigError::Validation(
                "voice.codex_live.codex_home is required when voice.codex_live.enabled = true"
                    .into(),
            ));
        }
        cfg.codex_live = c;
    }

    cfg.documents = parse_document_config(raw.documents)?;
    cfg.coding_dispatch = parse_coding_dispatch_config(raw.coding_dispatch, base_dir)?;

    Ok(cfg)
}

const MIN_HMAC_SECRET_BYTES: usize = 16;
const MAX_APPROVAL_TTL_SECS: u64 = 3600;

/// Validates `[voice.coding_dispatch]` up front: when it is enabled every piece needed to plan
/// and to verify an approval must be present, so a half-configured gateway never starts.
fn parse_coding_dispatch_config(
    raw_opt: Option<RawCodingDispatchConfig>,
    base_dir: &Path,
) -> Result<CodingDispatchConfig, ConfigError> {
    let mut cfg = CodingDispatchConfig::default();
    let Some(raw) = raw_opt else {
        return Ok(cfg);
    };
    const F: &str = "voice.coding_dispatch";
    let invalid = |msg: String| ConfigError::Validation(format!("{F}: {msg}"));
    cfg.enabled = raw.enabled.unwrap_or(false);
    // Parse the phrase hash even when coding dispatch is disabled so strong voice confirmations
    // can reuse it without a second config key.
    if let Some(hash) = raw
        .magic_phrase_sha256
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
    {
        if hash.len() != 64 || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(invalid(
                "magic_phrase_sha256 must be 64 hex characters".into(),
            ));
        }
        cfg.magic_phrase_sha256 = Some(hash);
    }
    if !cfg.enabled {
        return Ok(cfg);
    }

    let url = raw
        .webhook_url
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("webhook_url is required when enabled".into()))?;
    let parsed =
        reqwest::Url::parse(&url).map_err(|_| invalid("webhook_url is not a URL".into()))?;
    let loopback_http = parsed.scheme() == "http"
        && matches!(
            parsed.host_str().map(|h| h.trim_matches(['[', ']'])),
            Some("localhost" | "127.0.0.1" | "::1")
        );
    if parsed.scheme() != "https" && !loopback_http {
        return Err(invalid(
            "webhook_url must be https:// (http:// only to localhost)".into(),
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(invalid("webhook_url must not embed credentials".into()));
    }
    cfg.webhook_url = Some(url);

    let secret_file = raw
        .hmac_secret_file
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let secret_env = raw
        .hmac_secret_env
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let secret = match (secret_file, secret_env) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                "set only one of hmac_secret_file and hmac_secret_env".into(),
            ));
        }
        (None, None) => {
            return Err(invalid(
                "hmac_secret_file or hmac_secret_env is required when enabled".into(),
            ));
        }
        (Some(file), None) => {
            let expanded = expand_tilde(&file);
            let path = if expanded.is_absolute() {
                expanded
            } else {
                base_dir.join(expanded)
            };
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&path)
                    .map_err(|e| invalid(format!("hmac_secret_file: {e}")))?
                    .permissions()
                    .mode();
                if mode & 0o077 != 0 {
                    return Err(invalid(
                        "hmac_secret_file must not be accessible by group or others (chmod 0600)"
                            .into(),
                    ));
                }
            }
            let text = std::fs::read_to_string(&path)
                .map_err(|e| invalid(format!("hmac_secret_file: {e}")))?;
            cfg.hmac_secret_file = Some(path);
            text.trim().to_string()
        }
        (None, Some(name)) => {
            let value = env::var(&name).unwrap_or_default().trim().to_string();
            cfg.hmac_secret_env = Some(name.clone());
            if value.is_empty() {
                return Err(invalid(format!("environment variable '{name}' is not set")));
            }
            value
        }
    };
    if secret.len() < MIN_HMAC_SECRET_BYTES {
        return Err(invalid(format!(
            "the HMAC secret must be at least {MIN_HMAC_SECRET_BYTES} bytes"
        )));
    }
    cfg.hmac_secret = SecretBytes(secret.into_bytes());

    if cfg.magic_phrase_sha256.is_none() {
        return Err(invalid(
            "magic_phrase_sha256 is required (create it with `hash-phrase`)".into(),
        ));
    }

    cfg.allowed_projects = clean_list(raw.allowed_projects);
    cfg.allowed_subjects = clean_list(raw.allowed_subjects);
    if cfg.allowed_projects.is_empty() || cfg.allowed_subjects.is_empty() {
        return Err(invalid(
            "allowed_projects and allowed_subjects must not be empty when enabled".into(),
        ));
    }
    let ttl = raw.approval_ttl_secs.unwrap_or(cfg.approval_ttl_secs);
    if ttl == 0 || ttl > MAX_APPROVAL_TTL_SECS {
        return Err(invalid(format!(
            "approval_ttl_secs must be between 1 and {MAX_APPROVAL_TTL_SECS}"
        )));
    }
    cfg.approval_ttl_secs = ttl;
    Ok(cfg)
}

fn parse_document_config(
    raw_opt: Option<RawDocumentConfig>,
) -> Result<DocumentConfig, ConfigError> {
    let mut cfg = DocumentConfig::default();
    let Some(raw) = raw_opt else {
        return Ok(cfg);
    };
    const F: &str = "voice.documents";

    fn bounded<T: PartialOrd + Copy + std::fmt::Display>(
        field: &str,
        value: T,
        min: T,
        max: T,
    ) -> Result<T, ConfigError> {
        if value < min || value > max {
            return Err(ConfigError::Validation(format!(
                "{field} must be between {min} and {max}"
            )));
        }
        Ok(value)
    }

    if let Some(v) = raw.max_upload_bytes {
        cfg.max_upload_bytes = bounded(
            &format!("{F}.max_upload_bytes"),
            v,
            1,
            DocumentConfig::MAX_UPLOAD_BYTES_CEILING,
        )?;
    }
    if let Some(v) = raw.max_files_per_session {
        cfg.max_files_per_session = bounded(
            &format!("{F}.max_files_per_session"),
            v,
            1,
            DocumentConfig::MAX_FILES_PER_SESSION_CEILING,
        )?;
    }
    if let Some(v) = raw.max_extract_chars {
        cfg.max_extract_chars = bounded(
            &format!("{F}.max_extract_chars"),
            v,
            1,
            DocumentConfig::MAX_EXTRACT_CHARS_CEILING,
        )?;
    }
    if let Some(v) = raw.max_total_chars {
        cfg.max_total_chars = bounded(
            &format!("{F}.max_total_chars"),
            v,
            1,
            DocumentConfig::MAX_TOTAL_CHARS_CEILING,
        )?;
    }
    if let Some(v) = raw.max_pdf_pages {
        cfg.max_pdf_pages = bounded(
            &format!("{F}.max_pdf_pages"),
            v,
            1,
            DocumentConfig::MAX_PDF_PAGES_CEILING,
        )?;
    }
    if let Some(v) = raw.extract_timeout_seconds {
        cfg.extract_timeout_seconds = bounded(
            &format!("{F}.extract_timeout_seconds"),
            v,
            1,
            DocumentConfig::MAX_EXTRACT_TIMEOUT_SECONDS_CEILING,
        )?;
    }
    if let Some(bin) = raw
        .pdftotext_bin
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        cfg.pdftotext_bin = expand_tilde(&bin).to_string_lossy().to_string();
    }
    // A single document must fit in what one turn may carry, otherwise it could never be delivered.
    if cfg.max_extract_chars > cfg.max_total_chars {
        return Err(ConfigError::Validation(format!(
            "{F}.max_extract_chars must be <= {F}.max_total_chars"
        )));
    }

    Ok(cfg)
}

fn parse_web_config(
    raw_opt: Option<RawWebConfig>,
    base_dir: &Path,
) -> Result<WebConfig, ConfigError> {
    let mut cfg = WebConfig::default();
    let Some(raw) = raw_opt else {
        return Ok(cfg);
    };
    if let Some(enabled) = raw.enabled {
        cfg.enabled = enabled;
    }
    if let Some(cookie_secure) = raw.cookie_secure {
        cfg.cookie_secure = cookie_secure;
    }
    if let Some(ttl) = raw.session_ttl_days {
        if ttl == 0 || ttl > 3650 {
            return Err(ConfigError::Validation(
                "web.session_ttl_days must be between 1 and 3650".into(),
            ));
        }
        cfg.session_ttl_days = ttl;
    }
    if let Some(title) = raw
        .app_title
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        cfg.app_title = title;
    }
    cfg.push = parse_web_push_config(raw.push, base_dir, cfg.enabled)?;
    Ok(cfg)
}

/// Validates `[web.push]` up front (key file readable only by the service, key parses, subject
/// well-formed) so `check-config` catches a broken setup before it reaches a running server.
fn parse_web_push_config(
    raw_opt: Option<RawWebPushConfig>,
    base_dir: &Path,
    web_enabled: bool,
) -> Result<WebPushConfig, ConfigError> {
    let mut push = WebPushConfig::default();
    let Some(raw) = raw_opt else {
        return Ok(push);
    };
    push.enabled = raw.enabled.unwrap_or(false);
    push.allow_private_endpoints = raw.allow_private_endpoints.unwrap_or(false);
    if !push.enabled {
        return Ok(push);
    }
    if !web_enabled {
        return Err(ConfigError::Validation(
            "web.push.enabled requires web.enabled = true (pushes open the web app)".into(),
        ));
    }
    let key_file = raw
        .vapid_private_key_file
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| {
            let expanded = expand_tilde(&s);
            if expanded.is_absolute() {
                expanded
            } else {
                base_dir.join(expanded)
            }
        })
        .ok_or_else(|| {
            ConfigError::Validation(
                "web.push.enabled requires web.push.vapid_private_key_file".into(),
            )
        })?;
    let pair = crate::push::VapidKeyPair::load_from_file(&key_file)
        .map_err(|e| ConfigError::Validation(format!("web.push.vapid_private_key_file: {e}")))?;
    push.vapid_public_key = pair.public_key_b64();
    if let Some(configured) = raw
        .vapid_public_key
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        && configured != push.vapid_public_key
    {
        return Err(ConfigError::Validation(
            "web.push.vapid_public_key does not match the key in web.push.vapid_private_key_file"
                .into(),
        ));
    }
    push.subject = crate::push::validate_vapid_subject(raw.subject.as_deref().unwrap_or_default())
        .map_err(|e| ConfigError::Validation(e.to_string()))?;
    push.vapid_private_key_file = Some(key_file);
    Ok(push)
}

pub fn load_config(path: impl AsRef<Path>) -> Result<GatewayConfig, ConfigError> {
    let config_path = path.as_ref();
    if !config_path.is_file() {
        return Err(ConfigError::NotFound(config_path.to_path_buf()));
    }
    let abs_path = fs::canonicalize(config_path)?;
    let base_dir = abs_path.parent().unwrap_or_else(|| Path::new("."));
    let content = fs::read_to_string(&abs_path)?;
    let raw: RawConfig = toml::from_str(&content)?;

    let timeout = raw.server.turn_timeout_seconds.unwrap_or(90.0);
    if !timeout.is_finite() || timeout <= 0.0 {
        return Err(ConfigError::Validation(
            "server.turn_timeout_seconds must be > 0".into(),
        ));
    }

    let state_db_raw = PathBuf::from(
        raw.server
            .state_db
            .unwrap_or_else(|| "agenttalk-gateway.sqlite3".into()),
    );
    let state_db = if state_db_raw.is_absolute() {
        state_db_raw
    } else {
        base_dir.join(state_db_raw)
    };

    let server = ServerConfig {
        host: raw.server.host.unwrap_or_else(|| "127.0.0.1".into()),
        port: raw.server.port.unwrap_or(8787),
        state_db,
        turn_timeout_seconds: timeout,
    };

    let voice = parse_voice_config(raw.voice, base_dir)?;
    let web = parse_web_config(raw.web, base_dir)?;

    if raw.agents.is_empty() {
        return Err(ConfigError::Validation(
            "At least one [agents.<name>] entry is required".into(),
        ));
    }

    let mut agents = BTreeMap::new();
    for (name, entry) in raw.agents {
        let adapter = match entry.adapter.trim().to_ascii_lowercase().as_str() {
            "hermes" => AdapterKind::Hermes,
            "mock" => AdapterKind::Mock,
            other => {
                return Err(ConfigError::Validation(format!(
                    "Unsupported adapter for agent '{name}': '{other}'"
                )));
            }
        };

        let transport = match entry
            .transport
            .as_deref()
            .unwrap_or("cli")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "cli" => HermesTransport::Cli,
            "http" => HermesTransport::Http,
            other if adapter == AdapterKind::Hermes => {
                return Err(ConfigError::Validation(format!(
                    "Unsupported Hermes transport for '{name}': '{other}'"
                )));
            }
            _ => HermesTransport::Cli,
        };

        let api_key_env = entry.api_key_env.unwrap_or_default().trim().to_string();
        let api_key = if !api_key_env.is_empty() {
            env::var(&api_key_env).unwrap_or_default()
        } else {
            entry.api_key.unwrap_or_default()
        };

        let profile = entry
            .profile
            .unwrap_or_else(|| "default".into())
            .trim()
            .to_string();
        let hermes_bin = entry
            .hermes_bin
            .unwrap_or_else(|| "hermes".into())
            .trim()
            .to_string();
        let source_prefix = entry
            .source_prefix
            .unwrap_or_else(|| "agenttalk-proto".into())
            .trim()
            .to_string();

        let agent_voice = if let Some(rv) = entry.voice {
            let engine_order = match rv.engine_order {
                Some(order) => Some(parse_engine_order(
                    order,
                    &format!("agents.{name}.voice.engine_order"),
                )?),
                None => None,
            };
            AgentVoiceConfig {
                display_name: rv
                    .display_name
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                engine_order,
                gemini_voice: rv
                    .gemini_voice
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                codex_voice: rv
                    .codex_voice
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                allow_cloud_personal: rv.allow_cloud_personal.unwrap_or(false),
                system_persona: rv
                    .system_persona
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            }
        } else {
            AgentVoiceConfig::default()
        };

        agents.insert(
            name.clone(),
            AgentConfig {
                name,
                adapter,
                transport,
                profile: if profile.is_empty() {
                    "default".into()
                } else {
                    profile
                },
                ssh_host: entry.ssh_host.unwrap_or_default().trim().to_string(),
                hermes_bin: if hermes_bin.is_empty() {
                    "hermes".into()
                } else {
                    hermes_bin
                },
                source_prefix: if source_prefix.is_empty() {
                    "agenttalk-proto".into()
                } else {
                    source_prefix
                },
                general_toolsets: clean_list(entry.general_toolsets.unwrap_or_default()),
                personal_read_toolsets: clean_list(entry.personal_read_toolsets.unwrap_or_else(
                    || vec!["memory".into(), "session_search".into(), "skills".into()],
                )),
                read_only_guardrail: entry.read_only_guardrail.unwrap_or(true),
                reasoning: entry.reasoning.unwrap_or_default().trim().to_string(),
                model: entry.model.unwrap_or_default().trim().to_string(),
                models: parse_agent_models(entry.models),
                base_url: entry
                    .base_url
                    .unwrap_or_default()
                    .trim()
                    .trim_end_matches('/')
                    .to_string(),
                api_key_env,
                api_key,
                supports_interrupt: entry.supports_interrupt.unwrap_or(true),
                mock_delay_ms: entry.mock_delay_ms.unwrap_or(0),
                voice: agent_voice,
            },
        );
    }

    if raw.tokens.is_empty() && raw.web_users.is_empty() {
        return Err(ConfigError::Validation(
            "At least one [[tokens]] or [[web_users]] entry is required".into(),
        ));
    }

    let mut tokens = Vec::with_capacity(raw.tokens.len());
    let mut seen_clients = BTreeSet::new();

    for (idx, entry) in raw.tokens.into_iter().enumerate() {
        let client_id = entry.client_id.trim().to_string();
        let subject = entry.subject.trim().to_string();
        let display_name = entry
            .display_name
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let channel = entry.channel.trim().to_string();
        let agent = entry.agent.trim().to_string();
        if client_id.is_empty() || subject.is_empty() || channel.is_empty() || agent.is_empty() {
            return Err(ConfigError::Validation(format!(
                "tokens[{idx}] requires client_id, subject, channel, and agent"
            )));
        }
        if !seen_clients.insert(client_id.clone()) {
            return Err(ConfigError::Validation(format!(
                "Duplicate client_id: '{client_id}'"
            )));
        }
        if !agents.contains_key(&agent) {
            return Err(ConfigError::Validation(format!(
                "tokens[{idx}] references unknown agent '{agent}'"
            )));
        }

        let token_val = if let Some(env_name) = entry
            .token_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let val = env::var(env_name).unwrap_or_default().trim().to_string();
            if val.is_empty() {
                return Err(ConfigError::Validation(format!(
                    "Environment variable '{env_name}' for client '{client_id}' is not set"
                )));
            }
            val
        } else {
            let val = entry.token.unwrap_or_default().trim().to_string();
            if val.is_empty() {
                return Err(ConfigError::Validation(format!(
                    "tokens[{idx}] requires token_env or token"
                )));
            }
            val
        };

        let mut scopes = BTreeSet::new();
        for scope in clean_list(entry.scopes) {
            if !VALID_SCOPES.contains(&scope.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "Unknown scope '{scope}' for client '{client_id}'"
                )));
            }
            scopes.insert(scope);
        }

        tokens.push(TokenPrincipal {
            client_id,
            subject,
            display_name,
            token: token_val,
            channel,
            agent,
            scopes,
            allowed_context_sources: clean_list(entry.allowed_context_sources),
            allowed_notify_subjects: clean_list(entry.allowed_notify_subjects),
        });
    }

    let mut web_users = Vec::with_capacity(raw.web_users.len());
    let mut seen_usernames = BTreeSet::new();

    for (idx, entry) in raw.web_users.into_iter().enumerate() {
        let username = entry.username.trim().to_string();
        let display_name = entry.display_name.trim().to_string();
        let password_hash = entry.password_hash.trim().to_string();
        let subject = entry.subject.trim().to_string();
        let agent = entry.agent.trim().to_string();
        let channel = entry
            .channel
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "voice-web".into());

        if username.is_empty()
            || display_name.is_empty()
            || password_hash.is_empty()
            || subject.is_empty()
            || agent.is_empty()
        {
            return Err(ConfigError::Validation(format!(
                "web_users[{idx}] requires username, display_name, password_hash, subject, and agent"
            )));
        }
        if !seen_usernames.insert(username.to_ascii_lowercase()) {
            return Err(ConfigError::Validation(format!(
                "Duplicate web_users username: '{username}'"
            )));
        }
        if !agents.contains_key(&agent) {
            return Err(ConfigError::Validation(format!(
                "web_users[{idx}] ('{username}') references unknown agent '{agent}'"
            )));
        }
        let parsed_hash = argon2::PasswordHash::new(&password_hash).map_err(|e| {
            ConfigError::Validation(format!(
                "web_users[{idx}] ('{username}') has invalid password_hash: {e}"
            ))
        })?;
        if parsed_hash.algorithm.as_str() != "argon2id" {
            return Err(ConfigError::Validation(format!(
                "web_users[{idx}] ('{username}') password_hash must use argon2id"
            )));
        }

        let raw_scopes = entry
            .scopes
            .unwrap_or_else(|| vec!["session:chat".into(), "personal:read".into()]);
        let mut scopes = BTreeSet::new();
        for scope in clean_list(raw_scopes) {
            if !VALID_WEB_USER_SCOPES.contains(&scope.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "Unknown scope '{scope}' for web user '{username}'"
                )));
            }
            scopes.insert(scope);
        }

        web_users.push(WebUserConfig {
            username,
            display_name,
            password_hash,
            subject,
            agent,
            channel,
            scopes,
            allowed_context_sources: clean_list(entry.allowed_context_sources),
        });
    }

    Ok(GatewayConfig {
        server,
        voice,
        web,
        agents,
        tokens,
        web_users,
    })
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;

    use super::*;

    fn write_cfg(extra: &str) -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("gw.toml");
        let body = format!(
            r#"
[server]
state_db = "./gw.sqlite3"

{extra}

[agents.assistant]
adapter = "mock"

[[tokens]]
client_id = "c1"
subject = "owner"
token = "tok1"
channel = "voice"
agent = "assistant"
scopes = ["session:chat"]
"#
        );
        fs::write(&path, body).unwrap();
        (tmp, path)
    }

    #[test]
    fn date_only_expiry_is_start_of_utc_day_while_rfc3339_is_exact() {
        let date_only = parse_expiry(Some("2027-03-15".into()), "t")
            .unwrap()
            .unwrap();
        assert_eq!(
            date_only,
            Utc.with_ymd_and_hms(2027, 3, 15, 0, 0, 0).unwrap(),
            "date-only cutoff must fail closed at 00:00:00Z of that day"
        );

        let rfc = parse_expiry(Some("2027-03-15T12:30:00+02:00".into()), "t")
            .unwrap()
            .unwrap();
        assert_eq!(rfc, Utc.with_ymd_and_hms(2027, 3, 15, 10, 30, 0).unwrap());

        assert!(parse_expiry(None, "t").unwrap().is_none());
        assert!(parse_expiry(Some("  ".into()), "t").unwrap().is_none());
        assert!(parse_expiry(Some("15/03/2027".into()), "t").is_err());
    }

    #[test]
    fn ai_studio_debug_output_redacts_api_key() {
        let cfg = AiStudioBackendConfig {
            api_key: "super-secret-key-123".into(),
            ..AiStudioBackendConfig::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-key-123"), "{dbg}");
        assert!(dbg.contains("<redacted>"));

        // Nested in the whole voice config as well.
        let mut voice = VoiceConfig::default();
        voice.gemini.ai_studio = cfg;
        assert!(!format!("{voice:?}").contains("super-secret-key-123"));
    }

    #[test]
    fn empty_voice_tables_default_to_disabled() {
        let (_tmp, path) = write_cfg(
            r#"
[voice.gemini]
[voice.gemini.vertex]
[voice.gemini.ai_studio]
[voice.codex_live]
"#,
        );
        let cfg = load_config(&path).unwrap();
        assert!(!cfg.voice.gemini.enabled);
        assert!(!cfg.voice.gemini.vertex.enabled);
        assert!(!cfg.voice.gemini.ai_studio.enabled);
        assert!(!cfg.voice.codex_live.enabled);
    }

    #[test]
    fn codex_live_enabled_requires_explicit_codex_home() {
        let (_tmp, path) = write_cfg("[voice.codex_live]\nenabled = true\n");
        let err = load_config(&path).unwrap_err().to_string();
        assert!(err.contains("codex_home"), "{err}");

        let (_tmp2, path2) =
            write_cfg("[voice.codex_live]\nenabled = true\ncodex_home = \"./codex-home\"\n");
        let cfg = load_config(&path2).unwrap();
        assert!(cfg.voice.codex_live.enabled);
        assert!(cfg.voice.codex_live.codex_home.unwrap().is_absolute());

        // Disabled engines do not need a home.
        let (_tmp3, path3) = write_cfg("[voice.codex_live]\nenabled = false\n");
        assert!(load_config(&path3).is_ok());
    }

    #[test]
    fn document_limits_default_safely_and_never_exceed_their_ceiling() {
        let (_tmp, path) = write_cfg(
            "[voice.documents]\nmax_files_per_session = 2\npdftotext_bin = \"~/bin/pdftotext\"\n",
        );
        let cfg = load_config(&path).unwrap();
        assert_eq!(cfg.voice.documents.max_files_per_session, 2);
        assert_eq!(
            cfg.voice.documents.max_upload_bytes,
            DocumentConfig::default().max_upload_bytes
        );
        assert!(Path::new(&cfg.voice.documents.pdftotext_bin).is_absolute()); // `~` expanded

        for (field, value) in [
            ("max_upload_bytes", "33554433"),
            ("max_files_per_session", "9"),
            ("max_files_per_session", "0"),
            ("max_extract_chars", "60001"),
            ("max_total_chars", "100001"),
            ("max_pdf_pages", "201"),
            ("extract_timeout_seconds", "61"),
        ] {
            let (_t, bad) = write_cfg(&format!("[voice.documents]\n{field} = {value}\n"));
            let err = load_config(&bad).unwrap_err().to_string();
            assert!(err.contains(field), "{field}={value} was accepted: {err}");
        }

        // One document can never be larger than what a single turn is allowed to carry.
        let (_t2, bad2) =
            write_cfg("[voice.documents]\nmax_extract_chars = 20000\nmax_total_chars = 10000\n");
        let err = load_config(&bad2).unwrap_err().to_string();
        assert!(err.contains("max_total_chars"), "{err}");
    }

    #[test]
    fn pricing_values_must_be_finite_and_positive() {
        for bad in ["0.0", "-1.0", "nan", "inf"] {
            let (_tmp, path) = write_cfg(&format!(
                "[voice.gemini]\nenabled = true\n[voice.gemini.pricing]\naudio_output_per_1m_usd = {bad}\n"
            ));
            let err = load_config(&path).unwrap_err().to_string();
            assert!(err.contains("audio_output_per_1m_usd"), "{bad}: {err}");
        }
        let (_tmp, ok) = write_cfg(
            "[voice.gemini]\nenabled = true\n[voice.gemini.pricing]\naudio_output_per_1m_usd = 12.5\n",
        );
        let cfg = load_config(&ok).unwrap();
        assert_eq!(cfg.voice.gemini.pricing.audio_output_per_1m_usd, 12.5);
    }

    #[test]
    fn web_config_and_users_parse_defaults_and_redact_hash() {
        let hash = crate::auth::hash_password("test-pass-123").unwrap();
        let (_tmp, path) = write_cfg(&format!(
            r#"
[web]
enabled = true
cookie_secure = false
session_ttl_days = 14
app_title = "Household Voice"

[[web_users]]
username = "alice"
display_name = "Alice"
password_hash = "{hash}"
subject = "alice"
agent = "assistant"
"#
        ));
        let cfg = load_config(&path).unwrap();
        assert!(cfg.web.enabled);
        assert!(!cfg.web.cookie_secure);
        assert_eq!(cfg.web.session_ttl_days, 14);
        assert_eq!(cfg.web.app_title, "Household Voice");
        assert_eq!(cfg.web_users.len(), 1);
        assert_eq!(cfg.web_users[0].channel, "voice-web");
        assert!(cfg.web_users[0].scopes.contains("session:chat"));
        assert!(cfg.web_users[0].scopes.contains("personal:read"));
        let dbg = format!("{:?}", cfg.web_users[0]);
        assert!(!dbg.contains(&hash));
        assert!(dbg.contains("<redacted>"));
    }

    #[test]
    fn web_users_reject_duplicate_username_and_bad_hash() {
        let hash = crate::auth::hash_password("secret").unwrap();
        let (_tmp, dup) = write_cfg(&format!(
            r#"
[[web_users]]
username = "alice"
display_name = "Alice"
password_hash = "{hash}"
subject = "alice"
agent = "assistant"

[[web_users]]
username = "ALICE"
display_name = "Alice 2"
password_hash = "{hash}"
subject = "alice2"
agent = "assistant"
"#
        ));
        assert!(
            load_config(&dup)
                .unwrap_err()
                .to_string()
                .contains("Duplicate web_users username")
        );

        let (_tmp2, bad) = write_cfg(
            r#"
[[web_users]]
username = "bob"
display_name = "Bob"
password_hash = "not-a-phc-hash"
subject = "bob"
agent = "assistant"
"#,
        );
        assert!(
            load_config(&bad)
                .unwrap_err()
                .to_string()
                .contains("invalid password_hash")
        );
    }

    #[test]
    fn web_push_is_off_by_default_and_validates_keys_when_enabled() {
        use crate::push::{VapidKeyPair, generate_vapid_keys_into};

        let (_tmp, off) = write_cfg("[web]\n[web.push]\nvapid_private_key_file = \"none\"\n");
        let cfg = load_config(&off).unwrap();
        assert!(!cfg.web.push.enabled);
        assert!(cfg.web.push.vapid_private_key_file.is_none());

        // Key paths resolve against the config file, like every other path.
        let on_tmp = write_cfg("");
        let keys = generate_vapid_keys_into(&on_tmp.0.path().join("keys")).unwrap();
        let public = VapidKeyPair::load_from_file(&keys.0)
            .unwrap()
            .public_key_b64();
        let other_public = VapidKeyPair::generate().unwrap().public_key_b64();
        let on = write_cfg(&format!(
            "[web]\n[web.push]\nenabled = true\nvapid_private_key_file = \"keys/vapid.key\"\n\
             vapid_public_key = \"{public}\"\nsubject = \"https://example.com/contact\"\n\
             allow_private_endpoints = true\n"
        ));
        // Copy the key next to this config so the relative path points at a real file.
        std::fs::create_dir_all(on.0.path().join("keys")).unwrap();
        std::fs::copy(&keys.0, on.0.path().join("keys/vapid.key")).unwrap();
        let cfg = load_config(&on.1).unwrap();
        assert!(cfg.web.push.enabled);
        assert_eq!(cfg.web.push.vapid_public_key, public);
        assert_eq!(cfg.web.push.subject, "https://example.com/contact");
        assert!(cfg.web.push.allow_private_endpoints);
        assert!(cfg.web.push.vapid_private_key_file.unwrap().is_absolute());

        let key_line = "vapid_private_key_file = \"keys/vapid.key\"\n";
        for (body, needle) in [
            ("enabled = true\n".to_string(), "vapid_private_key_file"),
            (format!("enabled = true\n{key_line}"), "subject"),
            (
                format!("enabled = true\n{key_line}subject = \"http://example.com\"\n"),
                "subject",
            ),
            (
                format!("enabled = true\n{key_line}vapid_public_key = \"{other_public}\"\nsubject = \"mailto:ops@example.com\"\n"),
                "does not match",
            ),
            (
                "enabled = true\nvapid_private_key_file = \"keys/missing.key\"\nsubject = \"mailto:ops@example.com\"\n".to_string(),
                "vapid_private_key_file",
            ),
        ] {
            let (_t, bad) = write_cfg(&format!("[web]\n[web.push]\n{body}"));
            std::fs::create_dir_all(bad.parent().unwrap().join("keys")).unwrap();
            std::fs::copy(&keys.0, bad.parent().unwrap().join("keys/vapid.key")).unwrap();
            let err = load_config(&bad).unwrap_err().to_string();
            assert!(err.contains(needle), "{body}: {err}");
        }

        // Pushes open the web app, so they cannot run while it is disabled.
        let (_t2, no_web) = write_cfg(
            "[web]\nenabled = false\n[web.push]\nenabled = true\n\
             vapid_private_key_file = \"keys/vapid.key\"\nsubject = \"mailto:ops@example.com\"\n",
        );
        std::fs::create_dir_all(no_web.parent().unwrap().join("keys")).unwrap();
        std::fs::copy(&keys.0, no_web.parent().unwrap().join("keys/vapid.key")).unwrap();
        assert!(
            load_config(&no_web)
                .unwrap_err()
                .to_string()
                .contains("requires web.enabled")
        );
    }

    #[test]
    fn agent_models_parse_per_depth_and_fall_back_to_the_agent_defaults() {
        let (_tmp, path) = write_cfg(
            "[agents.planner]\nadapter = \"mock\"\nmodel = \"agent-default\"\nreasoning = \"medium\"\n\
             [agents.planner.models]\nquick = \"fast-model\"\ndeep = \"strong-model\"\n\
             quick_reasoning = \"low\"\n",
        );
        let cfg = load_config(&path).unwrap();
        let plain = &cfg.agents["assistant"];
        assert_eq!(plain.model_for(DelegationDepth::Quick), "");
        assert_eq!(plain.reasoning_for(DelegationDepth::Deep), "");

        let planner = &cfg.agents["planner"];
        assert_eq!(planner.model_for(DelegationDepth::Quick), "fast-model");
        assert_eq!(planner.reasoning_for(DelegationDepth::Quick), "low");
        assert_eq!(planner.model_for(DelegationDepth::Deep), "strong-model");
        // deep_reasoning is unset, so the agent's own effort applies.
        assert_eq!(planner.reasoning_for(DelegationDepth::Deep), "medium");

        assert_eq!(DelegationDepth::parse("deep"), DelegationDepth::Deep);
        assert_eq!(DelegationDepth::parse(" Deep "), DelegationDepth::Deep);
        assert_eq!(DelegationDepth::parse("quick"), DelegationDepth::Quick);
        assert_eq!(DelegationDepth::parse("thorough"), DelegationDepth::Quick);
    }

    #[test]
    fn coding_dispatch_is_off_by_default_and_fully_validated_when_enabled() {
        let (_t, off) = write_cfg("[voice.coding_dispatch]\nenabled = false\n");
        assert!(!load_config(&off).unwrap().voice.coding_dispatch.enabled);

        let hash = "a".repeat(64);
        // Phrase hash is parsed and validated even when coding dispatch is disabled, so strong
        // voice confirmations can reuse it without enabling coding dispatch.
        let (_t_phrase, off_phrase) = write_cfg(&format!(
            "[voice.coding_dispatch]\nenabled = false\nmagic_phrase_sha256 = \"{hash}\"\n"
        ));
        let off_cfg = load_config(&off_phrase).unwrap().voice.coding_dispatch;
        assert!(!off_cfg.enabled);
        assert_eq!(off_cfg.magic_phrase_sha256.as_deref(), Some(hash.as_str()));

        let (_t_bad, off_bad) = write_cfg(
            "[voice.coding_dispatch]\nenabled = false\nmagic_phrase_sha256 = \"not-hex\"\n",
        );
        assert!(load_config(&off_bad).is_err());
        let good = |extra: &str| {
            format!(
                "[voice.coding_dispatch]\nenabled = true\nwebhook_url = \"https://hooks.example.com/x\"\n\
                 hmac_secret_file = \"secret\"\nmagic_phrase_sha256 = \"{hash}\"\n\
                 allowed_projects = [\"api\"]\nallowed_subjects = [\"alice\"]\n{extra}"
            )
        };
        let write_with_secret = |body: &str, mode: u32| {
            let (tmp, path) = write_cfg(body);
            let secret = tmp.path().join("secret");
            std::fs::write(&secret, "0123456789abcdef0123\n").unwrap();
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(mode)).unwrap();
            (tmp, path)
        };

        let (_a, ok) = write_with_secret(&good("approval_ttl_secs = 120\n"), 0o600);
        let cfg = load_config(&ok).unwrap().voice.coding_dispatch;
        assert!(cfg.enabled);
        assert_eq!(cfg.approval_ttl_secs, 120);
        assert_eq!(cfg.hmac_secret.0, b"0123456789abcdef0123");
        assert!(!format!("{cfg:?}").contains("0123456789"));
        assert_eq!(
            load_config(&write_with_secret(&good(""), 0o600).1)
                .unwrap()
                .voice
                .coding_dispatch
                .approval_ttl_secs,
            300
        );

        for (label, body, mode, needle) in [
            ("world-readable secret", good(""), 0o644, "chmod 0600"),
            (
                "ttl too large",
                good("approval_ttl_secs = 99999\n"),
                0o600,
                "approval_ttl_secs",
            ),
            (
                "ttl zero",
                good("approval_ttl_secs = 0\n"),
                0o600,
                "approval_ttl_secs",
            ),
            (
                "plain http",
                good("").replace("https://hooks.example.com/x", "http://hooks.example.com/x"),
                0o600,
                "https://",
            ),
            ("bad hash", good("").replace(&hash, "xyz"), 0o600, "64 hex"),
            (
                "no projects",
                good("").replace("allowed_projects = [\"api\"]", "allowed_projects = []"),
                0o600,
                "must not be empty",
            ),
            (
                "no subjects",
                good("").replace("allowed_subjects = [\"alice\"]", "allowed_subjects = []"),
                0o600,
                "must not be empty",
            ),
        ] {
            let (_t, path) = write_with_secret(&body, mode);
            let err = load_config(&path).unwrap_err().to_string();
            assert!(err.contains(needle), "{label}: {err}");
        }

        let (_t, missing) = write_cfg(
            "[voice.coding_dispatch]\nenabled = true\nwebhook_url = \"https://h.example.com/\"\n",
        );
        assert!(
            load_config(&missing)
                .unwrap_err()
                .to_string()
                .contains("hmac_secret")
        );
    }

    #[test]
    fn notify_scope_is_token_only() {
        let hash = crate::auth::hash_password("secret").unwrap();
        let (_tmp, ok) = write_cfg(
            "[[tokens]]\nclient_id = \"notifier\"\nsubject = \"home\"\ntoken = \"tok-n\"\n\
             channel = \"automation\"\nagent = \"assistant\"\nscopes = [\"notify:send\"]\n",
        );
        let cfg = load_config(&ok).unwrap();
        let notifier = cfg
            .tokens
            .iter()
            .find(|t| t.client_id == "notifier")
            .expect("notifier token");
        assert_eq!(
            notifier.scopes.iter().collect::<Vec<_>>(),
            vec!["notify:send"]
        );

        let (_t2, bad) = write_cfg(&format!(
            "[[web_users]]\nusername = \"alice\"\ndisplay_name = \"Alice\"\npassword_hash = \"{hash}\"\n\
             subject = \"alice\"\nagent = \"assistant\"\nscopes = [\"session:chat\", \"notify:send\"]\n"
        ));
        assert!(
            load_config(&bad)
                .unwrap_err()
                .to_string()
                .contains("notify:send")
        );
    }
}
