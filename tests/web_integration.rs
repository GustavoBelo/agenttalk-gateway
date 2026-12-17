//! Web login, cookie sessions, subject isolation and the embedded PWA routes.

use std::collections::{BTreeMap, BTreeSet};

use reqwest::StatusCode;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;

use agenttalk_gateway::auth::hash_password;
use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, GatewayConfig, HermesTransport,
    ServerConfig, VoiceConfig, WebConfig, WebUserConfig,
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
