//! Shared fixture for the web inbox / push / notify integration tests.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use reqwest::StatusCode;
use serde_json::json;
use tempfile::TempDir;
use tokio::net::TcpListener;

use agenttalk_gateway::auth::hash_password;
use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, GatewayConfig, HermesTransport,
    ServerConfig, TokenPrincipal, VoiceConfig, WebConfig, WebPushConfig, WebUserConfig,
};
use agenttalk_gateway::push::generate_vapid_keys_into;
use agenttalk_gateway::server::{GatewayState, build_router};

pub fn web_user(username: &str, password: &str) -> WebUserConfig {
    WebUserConfig {
        username: username.into(),
        display_name: username.to_uppercase(),
        password_hash: hash_password(password).expect("hash"),
        subject: username.into(),
        agent: "assistant".into(),
        channel: "voice-web".into(),
        scopes: ["session:chat", "personal:read"]
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>(),
        allowed_context_sources: vec![],
    }
}

pub fn notify_token(client_id: &str, token: &str, subject: &str, scope: &str) -> TokenPrincipal {
    TokenPrincipal {
        client_id: client_id.into(),
        subject: subject.into(),
        display_name: None,
        token: token.into(),
        channel: "automation".into(),
        agent: "assistant".into(),
        scopes: [scope.to_string()].into_iter().collect(),
        allowed_context_sources: vec![],
        allowed_notify_subjects: vec![],
    }
}

pub struct Fixture {
    pub base: String,
    pub state: Arc<GatewayState>,
    pub _tmp: TempDir,
}

pub struct Options {
    pub push: bool,
    pub allow_private: bool,
    pub tokens: Vec<TokenPrincipal>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            push: true,
            allow_private: false,
            tokens: vec![],
        }
    }
}

pub fn agent() -> AgentConfig {
    AgentConfig {
        name: "assistant".into(),
        adapter: AdapterKind::Mock,
        transport: HermesTransport::Cli,
        profile: "default".into(),
        ssh_host: String::new(),
        hermes_bin: "hermes".into(),
        source_prefix: "agenttalk-proto".into(),
        general_toolsets: vec![],
        personal_read_toolsets: vec![],
        read_only_guardrail: true,
        reasoning: String::new(),
        model: String::new(),
        models: AgentModelsConfig::default(),
        base_url: String::new(),
        api_key_env: String::new(),
        api_key: String::new(),
        supports_interrupt: true,
        mock_delay_ms: 0,
        voice: AgentVoiceConfig::default(),
    }
}

pub async fn spawn(opts: Options) -> Fixture {
    spawn_with(opts, |_| {}).await
}

pub async fn spawn_with(opts: Options, tweak: impl FnOnce(&mut GatewayConfig)) -> Fixture {
    let tmp = TempDir::new().expect("tempdir");
    let mut push = WebPushConfig::default();
    if opts.push {
        let (priv_path, _) = generate_vapid_keys_into(&tmp.path().join("keys")).expect("keys");
        push.enabled = true;
        push.vapid_private_key_file = Some(priv_path);
        push.subject = "https://example.invalid/contact".into();
        push.allow_private_endpoints = opts.allow_private;
    }
    let mut agents = BTreeMap::new();
    agents.insert("assistant".into(), agent());
    let mut cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("gateway.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig::default(),
        web: WebConfig {
            push,
            ..WebConfig::default()
        },
        agents,
        tokens: opts.tokens,
        web_users: vec![web_user("alice", "alice-pass"), web_user("bob", "bob-pass")],
    };
    tweak(&mut cfg);
    let state = GatewayState::new(cfg).expect("state");
    let app = build_router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Fixture {
        base: format!("http://{addr}"),
        state,
        _tmp: tmp,
    }
}

/// Logs in and returns the `agenttalk_session=<token>` pair for a `Cookie` header.
pub async fn cookie(base: &str, user: &str, pass: &str) -> String {
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/web/login"))
        .json(&json!({ "username": user, "password": pass }))
        .send()
        .await
        .expect("login");
    assert_eq!(resp.status(), StatusCode::OK);
    resp.headers()[reqwest::header::SET_COOKIE]
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_string()
}
