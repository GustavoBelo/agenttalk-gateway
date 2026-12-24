//! Web login, cookie sessions, subject isolation and the embedded PWA routes.

use std::collections::{BTreeMap, BTreeSet};

use reqwest::StatusCode;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;

use agenttalk_gateway::auth::hash_password;
use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, GatewayConfig, HermesTransport,
    ServerConfig, TokenPrincipal, VoiceConfig, WebConfig, WebUserConfig,
};
use agenttalk_gateway::server::{GatewayState, build_router};

fn web_user(username: &str, display_name: &str, password: &str) -> WebUserConfig {
    WebUserConfig {
        username: username.into(),
        display_name: display_name.into(),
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

async fn spawn(web: WebConfig) -> (String, TempDir) {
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
            personal_read_toolsets: vec![],
            read_only_guardrail: true,
            reasoning: String::new(),
            model: String::new(),
            base_url: String::new(),
            api_key_env: String::new(),
            api_key: String::new(),
            supports_interrupt: true,
            mock_delay_ms: 0,
            models: AgentModelsConfig::default(),
            voice: AgentVoiceConfig::default(),
        },
    );
    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("gateway.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig::default(),
        web,
        agents,
        tokens: vec![],
        web_users: vec![
            web_user("alice", "Alice", "alice-pass"),
            web_user("bob", "Bob", "bob-pass"),
        ],
    };
    let app = build_router(GatewayState::new(cfg).expect("state"));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), tmp)
}

async fn login(base: &str, user: &str, pass: &str) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{base}/v1/web/login"))
        .json(&json!({ "username": user, "password": pass }))
        .send()
        .await
        .expect("login request")
}

/// Returns the `agenttalk_session=<token>` pair to send back as a `Cookie` header.
async fn session_cookie(base: &str, user: &str, pass: &str) -> String {
    let resp = login(base, user, pass).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let set = resp.headers()[reqwest::header::SET_COOKIE]
        .to_str()
        .unwrap();
    set.split(';').next().unwrap().to_string()
}

#[tokio::test]
async fn login_sets_hardened_cookie_and_rejects_bad_credentials() {
    let (base, _tmp) = spawn(WebConfig::default()).await;

    let ok = login(&base, "alice", "alice-pass").await;
    assert_eq!(ok.status(), StatusCode::OK);
    let set = ok.headers()[reqwest::header::SET_COOKIE]
        .to_str()
        .unwrap()
        .to_string();
    for attr in [
        "agenttalk_session=",
        "HttpOnly",
        "SameSite=Lax",
        "Path=/",
        "Max-Age=2592000",
        "Secure",
    ] {
        assert!(set.contains(attr), "missing {attr} in {set}");
    }
    let body: Value = ok.json().await.unwrap();
    assert_eq!(body["display_name"], "Alice");
    assert!(body.get("password_hash").is_none());

    assert_eq!(
        login(&base, "alice", "wrong").await.status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        login(&base, "nobody", "whatever").await.status(),
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn cookie_is_not_marked_secure_when_disabled() {
    let web = WebConfig {
        cookie_secure: false,
        ..WebConfig::default()
    };
    let (base, _tmp) = spawn(web).await;
    let resp = login(&base, "alice", "alice-pass").await;
    let set = resp.headers()[reqwest::header::SET_COOKIE]
        .to_str()
        .unwrap();
    assert!(!set.contains("Secure"));
}

#[tokio::test]
async fn login_is_rate_limited_per_username() {
    let (base, _tmp) = spawn(WebConfig::default()).await;
    for _ in 0..10 {
        assert_eq!(
            login(&base, "mallory", "guess").await.status(),
            StatusCode::UNAUTHORIZED
        );
    }
    assert_eq!(
        login(&base, "mallory", "guess").await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    // Another username has its own bucket.
    assert_eq!(
        login(&base, "alice", "alice-pass").await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn me_and_logout_follow_the_cookie_lifecycle() {
    let (base, _tmp) = spawn(WebConfig::default()).await;
    let client = reqwest::Client::new();

    let anon = client
        .get(format!("{base}/v1/web/me"))
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);

    let cookie = session_cookie(&base, "alice", "alice-pass").await;
    let me: Value = client
        .get(format!("{base}/v1/web/me"))
        .header("Cookie", &cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me["display_name"], "Alice");
    assert_eq!(me["channel"], "voice-web");
    assert_eq!(me["app_title"], "AgentTalk Voice");

    let out = client
        .post(format!("{base}/v1/web/logout"))
        .header("Cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(out.status(), StatusCode::OK);
    assert!(
        out.headers()[reqwest::header::SET_COOKIE]
            .to_str()
            .unwrap()
            .contains("Max-Age=0")
    );

    let after = client
        .get(format!("{base}/v1/web/me"))
        .header("Cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(after.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn cookie_auth_covers_sessions_voice_status_and_subject_isolation() {
    let (base, _tmp) = spawn(WebConfig::default()).await;
    let client = reqwest::Client::new();
    let alice = session_cookie(&base, "alice", "alice-pass").await;
    let bob = session_cookie(&base, "bob", "bob-pass").await;

    let status = client
        .get(format!("{base}/v1/voice/status"))
        .header("Cookie", &alice)
        .send()
        .await
        .unwrap();
    assert_eq!(status.status(), StatusCode::OK);
    let anon = client
        .get(format!("{base}/v1/voice/status"))
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);

    let created = client
        .post(format!("{base}/v1/sessions"))
        .header("Cookie", &alice)
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::CREATED);
    let sid = created.json::<Value>().await.unwrap()["session_id"]
        .as_str()
        .unwrap()
        .to_string();

    let own = client
        .get(format!("{base}/v1/sessions/{sid}"))
        .header("Cookie", &alice)
        .send()
        .await
        .unwrap();
    assert_eq!(own.status(), StatusCode::OK);

    let other = client
        .get(format!("{base}/v1/sessions/{sid}"))
        .header("Cookie", &bob)
        .send()
        .await
        .unwrap();
    assert!(
        matches!(
            other.status(),
            StatusCode::FORBIDDEN | StatusCode::NOT_FOUND
        ),
        "bob must not read alice's session, got {}",
        other.status()
    );
}

#[tokio::test]
async fn pwa_routes_serve_expected_content_types_and_csp() {
    let (base, _tmp) = spawn(WebConfig::default()).await;
    let client = reqwest::Client::new();
    for (path, ctype) in [
        ("/", "text/html"),
        ("/manifest.webmanifest", "application/manifest+json"),
        ("/sw.js", "text/javascript"),
        ("/icon.svg", "image/svg+xml"),
        ("/apple-touch-icon.png", "image/png"),
        ("/icon-512.png", "image/png"),
        ("/worklet.js", "text/javascript"),
        ("/fillers.pcm", "application/octet-stream"),
        ("/app.js", "text/javascript"),
        ("/styles.css", "text/css"),
    ] {
        let resp = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{path}");
        let got = resp.headers()[reqwest::header::CONTENT_TYPE]
            .to_str()
            .unwrap();
        assert!(got.starts_with(ctype), "{path}: {got}");
        assert!(
            resp.headers().contains_key("content-security-policy"),
            "{path} lacks CSP"
        );
    }
    let html = client
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(html.contains("apple-mobile-web-app-capable"));

    // The document picker ships inside the binary and only offers what the gateway can extract.
    assert!(html.contains("id=\"doc-add\""));
    assert!(html.contains("accept=\".txt,.md,.markdown,.pdf\""));
    let app_js = client
        .get(format!("{base}/app.js"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(app_js.contains("/documents"));

    // The inbox, link cards, push toggle and screen wake lock ship in the same bundle, and the
    // page never renders a card URL outside the scheme allowlist.
    assert!(html.contains("id=\"panel-messages\""));
    assert!(html.contains("id=\"push-toggle\""));
    assert!(html.contains("id=\"engine-warning\""));
    assert!(app_js.contains("wakeLock.request('screen')"));
    assert!(app_js.contains("noopener noreferrer"));
    assert!(app_js.contains("CARD_SCHEMES"));
    assert!(app_js.contains("Diga a sua frase de confirmação ou toque em Confirmar."));
    assert!(app_js.contains("cancelOpenConfirmCards"));
    assert!(!app_js.contains("innerHTML"));
    let sw = client
        .get(format!("{base}/sw.js"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sw.contains("addEventListener('push'"));
    assert!(sw.contains("notificationclick"));
}

#[tokio::test]
async fn pwa_routes_are_absent_when_web_is_disabled() {
    let web = WebConfig {
        enabled: false,
        ..WebConfig::default()
    };
    let (base, _tmp) = spawn(web).await;
    let resp = reqwest::get(format!("{base}/")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn cookie_mutations_and_ws_upgrade_enforce_same_origin() {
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
            personal_read_toolsets: vec![],
            read_only_guardrail: true,
            reasoning: String::new(),
            model: String::new(),
            base_url: String::new(),
            api_key_env: String::new(),
            api_key: String::new(),
            supports_interrupt: true,
            mock_delay_ms: 0,
            models: AgentModelsConfig::default(),
            voice: AgentVoiceConfig::default(),
        },
    );
    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("gateway.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig::default(),
        web: WebConfig::default(),
        agents,
        tokens: vec![TokenPrincipal {
            client_id: "cli".into(),
            subject: "alice".into(),
            display_name: None,
            token: "tok-alice".into(),
            channel: "voice-web".into(),
            agent: "assistant".into(),
            scopes: ["session:chat"].into_iter().map(String::from).collect(),
            allowed_context_sources: vec![],
            allowed_notify_subjects: vec![],
        }],
        web_users: vec![web_user("alice", "Alice", "alice-pass")],
    };
    let app = build_router(GatewayState::new(cfg).expect("state"));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}");

    let client = reqwest::Client::new();
    let alice = session_cookie(&base, "alice", "alice-pass").await;

    // Cross-origin POST /v1/sessions rejected with 403.
    let cross_create = client
        .post(format!("{base}/v1/sessions"))
        .header("Cookie", &alice)
        .header("Origin", "https://evil.example")
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap();
    assert_eq!(cross_create.status(), StatusCode::FORBIDDEN);

    // Cross-origin POST /v1/web/messages rejected with 403.
    let cross_msg = client
        .post(format!("{base}/v1/web/messages"))
        .header("Cookie", &alice)
        .header("Origin", "https://evil.example")
        .json(&json!({ "text": "csrf" }))
        .send()
        .await
        .unwrap();
    assert_eq!(cross_msg.status(), StatusCode::FORBIDDEN);

    // Cross-origin POST /v1/web/logout rejected with 403 and does not invalidate session.
    let cross_logout = client
        .post(format!("{base}/v1/web/logout"))
        .header("Cookie", &alice)
        .header("Origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_logout.status(), StatusCode::FORBIDDEN);

    // Same-origin POST /v1/sessions succeeds.
    let created = client
        .post(format!("{base}/v1/sessions"))
        .header("Cookie", &alice)
        .header("Origin", &base)
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::CREATED);
    let sid = created.json::<Value>().await.unwrap()["session_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Cross-origin DELETE /v1/sessions/{sid} rejected with 403.
    let cross_del = client
        .delete(format!("{base}/v1/sessions/{sid}"))
        .header("Cookie", &alice)
        .header("Origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_del.status(), StatusCode::FORBIDDEN);

    // Cookie-authenticated WS upgrade without Origin returns 403.
    let ws_no_origin = client
        .get(format!("{base}/v1/sessions/{sid}/live"))
        .header("Cookie", &alice)
        .send()
        .await
        .unwrap();
    assert_eq!(ws_no_origin.status(), StatusCode::FORBIDDEN);

    // Cookie-authenticated WS upgrade with cross-origin Origin returns 403.
    let ws_cross_origin = client
        .get(format!("{base}/v1/sessions/{sid}/live"))
        .header("Cookie", &alice)
        .header("Origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(ws_cross_origin.status(), StatusCode::FORBIDDEN);

    // Cookie-authenticated WS upgrade with matching Origin passes same-origin check (reaches
    // WebSocketUpgrade check, returning 400 because reqwest did not send Upgrade headers).
    let ws_same_origin = client
        .get(format!("{base}/v1/sessions/{sid}/live"))
        .header("Cookie", &alice)
        .header("Origin", &base)
        .send()
        .await
        .unwrap();
    assert_eq!(ws_same_origin.status(), StatusCode::BAD_REQUEST);

    // Bearer-authenticated WS request without Origin remains allowed (reaches WS upgrade check).
    let ws_bearer_no_origin = client
        .get(format!("{base}/v1/sessions/{sid}/live"))
        .header("Authorization", "Bearer tok-alice")
        .send()
        .await
        .unwrap();
    assert_eq!(ws_bearer_no_origin.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn cookie_auth_uses_live_config_claims_and_rejects_subject_mismatch() {
    let tmp = TempDir::new().expect("tempdir");
    let db_path = tmp.path().join("gateway.sqlite3");

    let build_cfg = |alice: WebUserConfig| {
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
                personal_read_toolsets: vec![],
                read_only_guardrail: true,
                reasoning: String::new(),
                model: String::new(),
                base_url: String::new(),
                api_key_env: String::new(),
                api_key: String::new(),
                supports_interrupt: true,
                mock_delay_ms: 0,
                models: AgentModelsConfig::default(),
                voice: AgentVoiceConfig::default(),
            },
        );
        GatewayConfig {
            server: ServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                state_db: db_path.clone(),
                turn_timeout_seconds: 10.0,
            },
            voice: VoiceConfig::default(),
            web: WebConfig::default(),
            agents,
            tokens: vec![],
            web_users: vec![alice],
        }
    };

    // 1. Log in with initial config.
    let initial_alice = web_user("alice", "Alice", "alice-pass");
    let state1 = GatewayState::new(build_cfg(initial_alice.clone())).expect("state1");
    let listener1 = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr1 = listener1.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener1, build_router(state1)).await;
    });
    let base1 = format!("http://{addr1}");
    let cookie = session_cookie(&base1, "alice", "alice-pass").await;

    // 2. Restart gateway with updated display_name, channel, and revoked personal:read scope.
    let mut updated_alice = initial_alice.clone();
    updated_alice.display_name = "Alice Updated".into();
    updated_alice.channel = "voice-web-v2".into();
    updated_alice.scopes = ["session:chat"].into_iter().map(String::from).collect();
    let state2 = GatewayState::new(build_cfg(updated_alice)).expect("state2");
    let listener2 = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr2 = listener2.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener2, build_router(state2)).await;
    });
    let base2 = format!("http://{addr2}");

    let client = reqwest::Client::new();
    let me: Value = client
        .get(format!("{base2}/v1/web/me"))
        .header("Cookie", &cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me["display_name"], "Alice Updated");
    assert_eq!(me["channel"], "voice-web-v2");

    let caps: Value = client
        .get(format!("{base2}/v1/capabilities"))
        .header("Cookie", &cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(caps["channel"], "voice-web-v2");
    assert_eq!(caps["features"]["personal_read"], false);

    // 3. Restart gateway where username "alice" now maps to a different subject -> 401 & deleted.
    let mut renamed_subject = initial_alice;
    renamed_subject.subject = "alice-v2".into();
    let state3 = GatewayState::new(build_cfg(renamed_subject)).expect("state3");
    let state3_check = state3.clone();
    let listener3 = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr3 = listener3.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener3, build_router(state3)).await;
    });
    let base3 = format!("http://{addr3}");

    let rejected = client
        .get(format!("{base3}/v1/web/me"))
        .header("Cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::UNAUTHORIZED);

    let raw_tok = cookie.strip_prefix("agenttalk_session=").unwrap();
    let hash = agenttalk_gateway::auth::hash_session_token(raw_tok);
    assert!(
        state3_check
            .store
            .get_valid_web_session(&hash)
            .unwrap()
            .is_none()
    );
}
