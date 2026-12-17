//! Tests for voice config parsing, dual-backend Gemini spend metering, Codex usage windows,
//! and GET /v1/voice/status security/contract.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::Arc;

use chrono::{Duration, TimeZone, Utc};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;

use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, AiStudioBackendConfig,
    CodexLiveConfig, CodexTransport, GatewayConfig, GeminiBackendKind, GeminiPricingConfig,
    GeminiVoiceConfig, HermesTransport, ServerConfig, SpendBudgetConfig, SpendPeriod,
    TokenPrincipal, VertexBackendConfig, VoiceConfig, VoiceEngineId, WebConfig, load_config,
};
use agenttalk_gateway::server::{GatewayState, build_router};
use agenttalk_gateway::voice::meter::{
    CodexRateLimitSnapshot, GeminiUsageTokens, SpendStatus, VoiceMeter, estimate_gemini_cost_usd,
    parse_usage_metadata,
};

#[test]
fn gemini_cost_estimation_and_conservative_fallback() {
    let pricing = GeminiPricingConfig::default();

    // Detailed modalities
    let meta = json!({
        "promptTokensDetails": [
            { "modality": "AUDIO", "tokenCount": 100_000 },
            { "modality": "TEXT", "tokenCount": 200_000 }
        ],
        "responseTokensDetails": [
            { "modality": "AUDIO", "tokenCount": 50_000 },
            { "modality": "TEXT", "tokenCount": 100_000 }
        ],
        "thoughtsTokenCount": 50_000
    });
    let tokens = parse_usage_metadata(&meta).expect("parsed tokens");
    assert_eq!(tokens.audio_in, 100_000);
    assert_eq!(tokens.text_in, 200_000);
    assert_eq!(tokens.audio_out, 50_000);
    assert_eq!(tokens.text_out, 100_000);
    assert_eq!(tokens.thought, 50_000);

    // Raw = 0.1*3 + 0.2*0.75 + 0.05*12 + 0.15*4.5 = 0.30 + 0.15 + 0.60 + 0.675 = 1.725
    // With 1.15 margin = 1.98375
    let cost = estimate_gemini_cost_usd(tokens, &pricing, 1.15);
    assert!((cost - 1.98375).abs() < 1e-6, "unexpected cost {cost}");

    // Conservative fallback when server omits modality details
    let fallback_meta = json!({
        "promptTokenCount": 10_000,
        "candidatesTokenCount": 5_000
    });
    let fb = parse_usage_metadata(&fallback_meta).expect("fallback parsed");
    assert_eq!(fb.audio_in, 10_000);
    assert_eq!(fb.audio_out, 5_000);
    assert_eq!(fb.text_in, 0);
    assert_eq!(fb.text_out, 0);
}

#[test]
fn usage_metadata_prices_missing_or_unknown_modality_as_audio() {
    // Only an explicit TEXT modality is priced as text; missing/unknown modalities are audio (4x).
    let meta = json!({
        "promptTokensDetails": [
            { "modality": "TEXT", "tokenCount": 10 },
            { "tokenCount": 20 },
            { "modality": "IMAGE", "tokenCount": 30 },
            { "modality": "audio", "tokenCount": 40 }
        ],
        "responseTokensDetails": [
            { "modality": "TEXT", "tokenCount": 1 },
            { "modality": "SOMETHING_NEW", "tokenCount": 2 },
            { "tokenCount": 3 }
        ]
    });
    let t = parse_usage_metadata(&meta).expect("parsed");
    assert_eq!(t.text_in, 10);
    assert_eq!(t.audio_in, 90);
    assert_eq!(t.text_out, 1);
    assert_eq!(t.audio_out, 5);
}

#[test]
fn usage_metadata_accounts_for_tool_use_prompt_tokens() {
    // Scalar fallback: tool-use prompt tokens are billed conservatively as audio input.
    let scalar = json!({ "promptTokenCount": 100, "toolUsePromptTokenCount": 40 });
    let t = parse_usage_metadata(&scalar).expect("parsed");
    assert_eq!(t.audio_in, 140);

    // Itemised tool-use details keep their TEXT modality.
    let detailed = json!({
        "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 100 }],
        "toolUsePromptTokensDetails": [{ "modality": "TEXT", "tokenCount": 40 }],
        "toolUsePromptTokenCount": 40
    });
    let t = parse_usage_metadata(&detailed).expect("parsed");
    assert_eq!(t.audio_in, 100);
    assert_eq!(t.text_in, 40);
}

#[test]
fn usage_metadata_falls_back_to_total_token_count() {
    // No itemisation at all: the whole total is billed at the (highest) audio-output tier.
    let only_total = json!({ "totalTokenCount": 500 });
    let t = parse_usage_metadata(&only_total).expect("parsed");
    assert_eq!(t.total(), 500);
    assert_eq!(t.audio_out, 500);

    // Partially itemised: the unaccounted remainder is still billed.
    let partial = json!({
        "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 100 }],
        "totalTokenCount": 130
    });
    let t = parse_usage_metadata(&partial).expect("parsed");
    assert_eq!(t.audio_in, 100);
    assert_eq!(t.audio_out, 30);

    // A consistent total never double counts.
    let consistent = json!({
        "promptTokenCount": 100,
        "candidatesTokenCount": 20,
        "thoughtsTokenCount": 5,
        "totalTokenCount": 125
    });
    assert_eq!(parse_usage_metadata(&consistent).unwrap().total(), 125);

    assert!(parse_usage_metadata(&json!({})).is_none());
}

#[test]
fn ai_studio_monthly_thresholds_and_month_rollover() {
    let tmp = TempDir::new().expect("tempdir");
    let meter = VoiceMeter::open(&tmp.path().join("meter.sqlite3")).expect("open meter");
    let budget = SpendBudgetConfig::default_ai_studio_monthly();
    // Pricing of $1,000,000 per 1M audio_in tokens makes 1 token = $1 for exact threshold checks.
    let unit_pricing = GeminiPricingConfig {
        audio_input_per_1m_usd: 1_000_000.0,
        audio_output_per_1m_usd: 0.0,
        text_input_per_1m_usd: 0.0,
        text_output_per_1m_usd: 0.0,
    };

    let dec = Utc.with_ymd_and_hms(2026, 12, 17, 12, 0, 0).unwrap();
    let s0 = meter
        .gemini_backend_spend_at(GeminiBackendKind::AiStudio, &budget, dec)
        .unwrap();
    assert_eq!(s0.status, SpendStatus::Ok);
    assert!(s0.can_start_session());
    assert_eq!(s0.period_key, "2026-12");

    // Record $7.49 -> still Ok
    let s1 = meter
        .record_gemini_usage_at(
            GeminiBackendKind::AiStudio,
            "sess_1",
            "models/test",
            GeminiUsageTokens {
                audio_in: 7,
                ..Default::default()
            },
            &unit_pricing,
            1.0,
            &budget,
            dec,
        )
        .unwrap();
    assert_eq!(s1.status, SpendStatus::Ok);

    // Add $0.50 -> $7.50 -> Warn (still allowed to start)
    let half_pricing = GeminiPricingConfig {
        audio_input_per_1m_usd: 500_000.0,
        ..unit_pricing.clone()
    };
    let s2 = meter
        .record_gemini_usage_at(
            GeminiBackendKind::AiStudio,
            "sess_1",
            "models/test",
            GeminiUsageTokens {
                audio_in: 1,
                ..Default::default()
            },
            &half_pricing,
            1.0,
            &budget,
            dec,
        )
        .unwrap();
    assert_eq!(s2.status, SpendStatus::Warn);
    assert!(s2.can_start_session());
    assert!(!s2.must_stop_active_session());

    // Add $1.00 -> $8.50 -> SoftStop (blocks new sessions, active session may finish)
    let s3 = meter
        .record_gemini_usage_at(
            GeminiBackendKind::AiStudio,
            "sess_1",
            "models/test",
            GeminiUsageTokens {
                audio_in: 1,
                ..Default::default()
            },
            &unit_pricing,
            1.0,
            &budget,
            dec,
        )
        .unwrap();
    assert_eq!(s3.status, SpendStatus::SoftStop);
    assert!(!s3.can_start_session());
    assert!(!s3.must_stop_active_session());

    // Add $0.50 -> $9.00 -> HardStop (must terminate active session)
    let s4 = meter
        .record_gemini_usage_at(
            GeminiBackendKind::AiStudio,
            "sess_1",
            "models/test",
            GeminiUsageTokens {
                audio_in: 1,
                ..Default::default()
            },
            &half_pricing,
            1.0,
            &budget,
            dec,
        )
        .unwrap();
    assert_eq!(s4.status, SpendStatus::HardStop);
    assert!(!s4.can_start_session());
    assert!(s4.must_stop_active_session());
    assert_eq!(s4.remaining_usd, 0.0);

    // Month rollover: Jan 2027 resets AI Studio monthly ledger back to $0 / Ok
    let jan = Utc.with_ymd_and_hms(2027, 1, 1, 0, 0, 1).unwrap();
    let s_jan = meter
        .gemini_backend_spend_at(GeminiBackendKind::AiStudio, &budget, jan)
        .unwrap();
    assert_eq!(s_jan.status, SpendStatus::Ok);
    assert_eq!(s_jan.spent_usd, 0.0);
    assert_eq!(s_jan.period_key, "2027-01");
}

#[test]
fn vertex_trial_total_period_expiry_and_backend_failover_order() {
    let tmp = TempDir::new().expect("tempdir");
    let meter = VoiceMeter::open(&tmp.path().join("meter.sqlite3")).expect("open meter");

    // Create a dummy credentials file so Vertex is_configured() returns true
    let creds_file = tmp.path().join("dummy-adc.json");
    fs::write(&creds_file, "{}").unwrap();

    let dec = Utc.with_ymd_and_hms(2026, 12, 17, 12, 0, 0).unwrap();
    let expiry = Utc.with_ymd_and_hms(2027, 3, 17, 0, 0, 0).unwrap();

    let mut gemini_cfg = GeminiVoiceConfig {
        enabled: true,
        backend_order: vec![GeminiBackendKind::Vertex, GeminiBackendKind::AiStudio],
        ..GeminiVoiceConfig::default()
    };
    gemini_cfg.vertex = VertexBackendConfig {
        enabled: true,
        project_id: "demo-project".into(),
        credentials_path: Some(creds_file),
        budget: SpendBudgetConfig {
            period: SpendPeriod::Total,
            credit_usd: 250.0,
            warn_usd: 200.0,
            soft_stop_usd: 230.0,
            hard_stop_usd: 245.0,
            expires_at: Some(expiry),
        },
        ..VertexBackendConfig::default()
    };
    gemini_cfg.ai_studio = AiStudioBackendConfig {
        enabled: true,
        api_key: "mock-ai-studio-key".into(),
        ..AiStudioBackendConfig::default()
    };

    // Initially selects Vertex (trial active & under budget)
    let (chosen, snap) = meter
        .select_gemini_backend_at(&gemini_cfg, dec)
        .unwrap()
        .expect("selected backend");
    assert_eq!(chosen, GeminiBackendKind::Vertex);
    assert_eq!(snap.period, SpendPeriod::Total);
    assert_eq!(snap.period_key, "total");

    // Record $235 on Vertex in Dec -> crosses soft_stop (230) and persists across months
    let unit_pricing = GeminiPricingConfig {
        audio_input_per_1m_usd: 1_000_000.0,
        audio_output_per_1m_usd: 0.0,
        text_input_per_1m_usd: 0.0,
        text_output_per_1m_usd: 0.0,
    };
    meter
        .record_gemini_usage_at(
            GeminiBackendKind::Vertex,
            "sess_v",
            "gemini-live",
            GeminiUsageTokens {
                audio_in: 235,
                ..Default::default()
            },
            &unit_pricing,
            1.0,
            &gemini_cfg.vertex.budget,
            dec,
        )
        .unwrap();

    // Even in Jan 2027, Vertex total spend is STILL $235 (SoftStop), so AI Studio is selected!
    let jan = Utc.with_ymd_and_hms(2027, 1, 5, 12, 0, 0).unwrap();
    let v_jan = meter
        .gemini_backend_spend_at(GeminiBackendKind::Vertex, &gemini_cfg.vertex.budget, jan)
        .unwrap();
    assert_eq!(v_jan.status, SpendStatus::SoftStop);
    assert_eq!(v_jan.spent_usd, 235.0);

    let (chosen2, _) = meter
        .select_gemini_backend_at(&gemini_cfg, jan)
        .unwrap()
        .expect("should fall through to ai-studio");
    assert_eq!(chosen2, GeminiBackendKind::AiStudio);

    // After trial expiry date, Vertex status is Expired even if spend were zero
    let after_expiry = Utc.with_ymd_and_hms(2027, 3, 18, 0, 0, 0).unwrap();
    let v_exp = meter
        .gemini_backend_spend_at(
            GeminiBackendKind::Vertex,
            &gemini_cfg.vertex.budget,
            after_expiry,
        )
        .unwrap();
    assert_eq!(v_exp.status, SpendStatus::Expired);
    assert!(v_exp.must_stop_active_session());
    assert_eq!(v_exp.remaining_usd, 0.0);
}

#[test]
fn concurrent_gemini_ledger_writes_and_codex_rolling_windows() {
    let tmp = TempDir::new().expect("tempdir");
    let meter = Arc::new(VoiceMeter::open(&tmp.path().join("concurrent.sqlite3")).unwrap());
    let budget = SpendBudgetConfig::default_ai_studio_monthly();
    let pricing = GeminiPricingConfig {
        audio_input_per_1m_usd: 100_000.0, // $0.10 per 1 token
        audio_output_per_1m_usd: 0.0,
        text_input_per_1m_usd: 0.0,
        text_output_per_1m_usd: 0.0,
    };
    let now = Utc.with_ymd_and_hms(2026, 12, 17, 15, 0, 0).unwrap();

    let mut handles = Vec::new();
    for i in 0..8 {
        let m = Arc::clone(&meter);
        let b = budget.clone();
        let p = pricing.clone();
        handles.push(std::thread::spawn(move || {
            for j in 0..5 {
                m.record_gemini_usage_at(
                    GeminiBackendKind::AiStudio,
                    &format!("sess_{i}_{j}"),
                    "models/test",
                    GeminiUsageTokens {
                        audio_in: 1,
                        ..Default::default()
                    },
                    &p,
                    1.0,
                    &b,
                    now,
                )
                .unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // 8 * 5 * $0.10 = $4.00
    let snap = meter
        .gemini_backend_spend_at(GeminiBackendKind::AiStudio, &budget, now)
        .unwrap();
    assert!((snap.spent_usd - 4.0).abs() < 1e-4);

    // Codex rolling windows: 6 min inside 5h, 10 min at 10h ago, 20 min at 3d ago, 30 min at 9d ago
    meter
        .record_codex_voice_usage_at("c1", 360_000, 300_000, now - Duration::hours(1))
        .unwrap();
    meter
        .record_codex_voice_usage_at("c2", 600_000, 500_000, now - Duration::hours(10))
        .unwrap();
    meter
        .record_codex_voice_usage_at("c3", 1_200_000, 1_000_000, now - Duration::days(3))
        .unwrap();
    meter
        .record_codex_voice_usage_at("c4", 1_800_000, 1_800_000, now - Duration::days(9))
        .unwrap();

    let usage = meter.codex_voice_usage_at(now).unwrap();
    assert!((usage.rolling_5h_minutes - 6.0).abs() < 1e-3);
    assert!((usage.rolling_24h_minutes - 16.0).abs() < 1e-3);
    assert!((usage.rolling_7d_minutes - 36.0).abs() < 1e-3);
    assert_eq!(usage.sessions_5h, 1);
}

#[test]
fn toml_voice_config_loads_dual_backends_and_validates_guards() {
    let tmp = TempDir::new().expect("tempdir");
    let cfg_path = tmp.path().join("gateway.toml");
    fs::write(
        &cfg_path,
        r#"
[server]
host = "127.0.0.1"
port = 8787
state_db = "./gw.sqlite3"

[voice]
engine_order = ["gemini-live", "gpt-live-subscription", "local-cascade"]
default_language = "pt-BR"
max_delegation_reply_chars = 3200

[voice.gemini]
enabled = true
backend_order = ["vertex", "ai-studio"]
voice = "Charon"
safety_margin_multiplier = 1.15

[voice.gemini.vertex]
enabled = true
project_id = "example-gcp-project"
location = "us-central1"
model = "gemini-live-2.5-flash-native-audio"
trial_credit_usd = 280.0
warn_usd = 200.0
soft_stop_usd = 240.0
hard_stop_usd = 260.0
expires_at = "2027-03-17"

[voice.gemini.ai_studio]
enabled = true
api_key_env = "NONEXISTENT_TEST_GEMINI_KEY"
monthly_credit_usd = 10.0
warn_usd = 7.5
soft_stop_usd = 8.5
hard_stop_usd = 9.0

[voice.codex_live]
enabled = true
codex_bin = "codex"
codex_home = "./codex-home"
transport = "webrtc"
max_weekly_quota_pct = 85
max_5h_voice_minutes = 12.0

[agents.assistant]
adapter = "mock"

[agents.assistant.voice]
display_name = "Assistant"
allow_cloud_personal = true
gemini_voice = "Charon"
codex_voice = "cove"

[[tokens]]
client_id = "voice-1"
subject = "owner"
token = "tok-secret"
channel = "voice-desktop"
agent = "assistant"
scopes = ["session:chat", "personal:read"]
"#,
    )
    .unwrap();

    let cfg = load_config(&cfg_path).expect("valid config");
    assert_eq!(
        cfg.voice.engine_order,
        vec![
            VoiceEngineId::GeminiLive,
            VoiceEngineId::GptLiveSubscription,
            VoiceEngineId::LocalCascade
        ]
    );
    assert_eq!(
        cfg.voice.gemini.backend_order,
        vec![GeminiBackendKind::Vertex, GeminiBackendKind::AiStudio]
    );
    assert_eq!(cfg.voice.gemini.vertex.project_id, "example-gcp-project");
    assert_eq!(cfg.voice.gemini.vertex.budget.hard_stop_usd, 260.0);
    assert!(cfg.voice.gemini.vertex.budget.expires_at.is_some());
    assert_eq!(cfg.voice.gemini.ai_studio.budget.hard_stop_usd, 9.0);
    assert_eq!(cfg.voice.codex_live.transport, CodexTransport::WebRtc);
    assert_eq!(cfg.voice.codex_live.max_weekly_quota_pct, 85);
    assert_eq!(cfg.voice.codex_live.max_5h_voice_minutes, 12.0);
    assert!(cfg.voice.codex_live.codex_home.is_some());
    assert!(cfg.agents["assistant"].voice.allow_cloud_personal);
}

#[tokio::test]
async fn voice_status_endpoint_requires_auth_and_never_leaks_secrets() {
    let tmp = TempDir::new().expect("tempdir");
    let mut agents = BTreeMap::new();
    agents.insert(
        "assistant".into(),
        AgentConfig {
            name: "assistant".into(),
            adapter: AdapterKind::Mock,
            transport: HermesTransport::Cli,
            profile: "default".into(),
            ssh_host: String::new(),
            hermes_bin: "hermes".into(),
            source_prefix: "agenttalk-proto".into(),
            general_toolsets: vec![],
            personal_read_toolsets: vec!["memory".into()],
            read_only_guardrail: true,
            reasoning: String::new(),
            model: String::new(),
            base_url: String::new(),
            api_key_env: String::new(),
            api_key: String::new(),
            supports_interrupt: true,
            mock_delay_ms: 0,
            models: AgentModelsConfig::default(),
            voice: AgentVoiceConfig {
                display_name: Some("Assistant".into()),
                allow_cloud_personal: true,
                ..AgentVoiceConfig::default()
            },
        },
    );

    let secret_key = "SUPER_SECRET_GEMINI_API_KEY_99999";
    let mut voice = VoiceConfig::default();
    voice.gemini.enabled = true;
    voice.gemini.ai_studio.enabled = true;
    voice.gemini.ai_studio.api_key = secret_key.into();
    voice.codex_live = CodexLiveConfig {
        enabled: true,
        codex_home: Some(tmp.path().join("isolated-codex-home")),
        ..CodexLiveConfig::default()
    };

    let mut scopes = BTreeSet::new();
    scopes.insert("session:chat".into());

    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("status.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice,
        web: WebConfig::default(),
        agents,
        tokens: vec![TokenPrincipal {
            client_id: "voice-1".into(),
            subject: "owner".into(),
            display_name: None,
            token: "tok-status-test".into(),
            channel: "voice-desktop".into(),
            agent: "assistant".into(),
            scopes,
            allowed_context_sources: vec![],
            allowed_notify_subjects: vec![],
        }],
        web_users: vec![],
    };

    let state = GatewayState::new(cfg).unwrap();
    state
        .voice_meter
        .update_codex_rate_limits(CodexRateLimitSnapshot {
            plan_type: Some("plus".into()),
            ordinary_usage_allowed: Some(true),
            primary_used_pct: Some(20),
            primary_resets_at: Some(1_800_000_000),
            secondary_used_pct: Some(42),
            secondary_resets_at: Some(1_800_500_000),
            fetched_at_epoch_secs: Some(1_799_999_000),
        });

    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Unauthenticated rejected
    let unauth = client
        .get(format!("{base}/v1/voice/status"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Authenticated returns structured status without leaking secrets
    let resp = client
        .get(format!("{base}/v1/voice/status"))
        .bearer_auth("tok-status-test")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let raw_body = resp.text().await.unwrap();
    assert!(
        !raw_body.contains(secret_key),
        "secret API key must never appear in /v1/voice/status"
    );
    assert!(
        !raw_body.contains("isolated-codex-home"),
        "raw filesystem paths must not leak in /v1/voice/status"
    );

    let body: Value = serde_json::from_str(&raw_body).unwrap();
    assert_eq!(body["agent"], "assistant");
    assert_eq!(
        body["engines"]["gemini-live"]["selected_backend"],
        "ai-studio"
    );
    assert_eq!(
        body["engines"]["gemini-live"]["backends"]["ai-studio"]["spend"]["hard_stop_usd"],
        9.0
    );
    assert_eq!(
        body["engines"]["gpt-live-subscription"]["codex_home_isolated"],
        true
    );
    assert_eq!(
        body["engines"]["gpt-live-subscription"]["rate_limits"]["secondary_used_pct"],
        42
    );

    handle.abort();
}

#[test]
fn vertex_fail_closed_hard_cutoff_date_and_cumulative_cap_with_safety_margin() {
    let tmp = TempDir::new().expect("tempdir");
    let meter = VoiceMeter::open(&tmp.path().join("vertex-guard.sqlite3")).unwrap();

    // 1. Default Vertex trial budget enforces 2027-03-15 UTC cutoff and $250 hard cap
    let default_budget = SpendBudgetConfig::default_vertex_trial();
    assert_eq!(default_budget.period, SpendPeriod::Total);
    assert_eq!(default_budget.hard_stop_usd, 250.0);
    assert_eq!(
        default_budget.expires_at,
        Some(Utc.with_ymd_and_hms(2027, 3, 15, 0, 0, 0).unwrap())
    );

    // Before cutoff: Ok
    let before = Utc.with_ymd_and_hms(2027, 3, 14, 23, 59, 59).unwrap();
    let s_before = meter
        .gemini_backend_spend_at(GeminiBackendKind::Vertex, &default_budget, before)
        .unwrap();
    assert_eq!(s_before.status, SpendStatus::Ok);
    assert!(s_before.can_start_session());

    // At and after 2027-03-15 00:00:00Z: fail-closed Expired even at $0 spend!
    let at_cutoff = Utc.with_ymd_and_hms(2027, 3, 15, 0, 0, 0).unwrap();
    let s_cutoff = meter
        .gemini_backend_spend_at(GeminiBackendKind::Vertex, &default_budget, at_cutoff)
        .unwrap();
    assert_eq!(s_cutoff.status, SpendStatus::Expired);
    assert!(!s_cutoff.can_start_session());
    assert!(s_cutoff.must_stop_active_session());
    assert_eq!(s_cutoff.remaining_usd, 0.0);

    // 2. Missing cutoff date (expires_at = None) on Total budget MUST fail closed as Expired
    let missing_cutoff = SpendBudgetConfig {
        expires_at: None,
        ..default_budget.clone()
    };
    let s_missing = meter
        .gemini_backend_spend_at(GeminiBackendKind::Vertex, &missing_cutoff, before)
        .unwrap();
    assert_eq!(s_missing.status, SpendStatus::Expired);
    assert!(!s_missing.can_start_session());
    assert!(s_missing.must_stop_active_session());

    // 3. Cumulative Vertex cap with 1.15 safety margin:
    // $220 raw * 1.15 = $253.00 >= $250.00 -> HardStop before raw spend reaches $250!
    let unit_pricing = GeminiPricingConfig {
        audio_input_per_1m_usd: 1_000_000.0,
        audio_output_per_1m_usd: 0.0,
        text_input_per_1m_usd: 0.0,
        text_output_per_1m_usd: 0.0,
    };
    let s_cap = meter
        .record_gemini_usage_at(
            GeminiBackendKind::Vertex,
            "sess_trial",
            "gemini-live",
            GeminiUsageTokens {
                audio_in: 220,
                ..Default::default()
            },
            &unit_pricing,
            1.15,
            &default_budget,
            before,
        )
        .unwrap();
    assert!((s_cap.spent_usd - 253.0).abs() < 1e-4);
    assert_eq!(s_cap.status, SpendStatus::HardStop);
    assert!(s_cap.must_stop_active_session());
    assert_eq!(s_cap.remaining_usd, 0.0);
}

#[test]
fn ai_studio_loads_api_key_from_api_key_file() {
    let tmp = TempDir::new().unwrap();
    let key_file = tmp.path().join("aistudio.key");
    fs::write(&key_file, "file-loaded-mock-key\n").unwrap();

    let cfg_path = tmp.path().join("gw.toml");
    fs::write(
        &cfg_path,
        format!(
            r#"
[server]
state_db = "./gw.sqlite3"

[voice.gemini]
enabled = true

[voice.gemini.ai_studio]
enabled = true
api_key_env = "UNSET_ENV_FOR_FILE_TEST"
api_key_file = {:?}

[agents.assistant]
adapter = "mock"

[[tokens]]
client_id = "c1"
subject = "owner"
token = "tok1"
channel = "voice"
agent = "assistant"
scopes = ["session:chat"]
"#,
            key_file.to_string_lossy()
        ),
    )
    .unwrap();

    let cfg = load_config(&cfg_path).unwrap();
    assert!(cfg.voice.gemini.ai_studio.is_configured());
    assert_eq!(cfg.voice.gemini.ai_studio.api_key, "file-loaded-mock-key");
}
