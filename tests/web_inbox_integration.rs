//! Text inbox, deep-link cards and `/v1/notify` (including Web Push delivery to a fake push
//! service on loopback).

mod common;

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode as AxStatus};
use axum::routing::post;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use reqwest::StatusCode;
use ring::agreement::{ECDH_P256, EphemeralPrivateKey};
use ring::rand::SystemRandom;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use common::{Options, cookie, notify_token, spawn};

fn opts() -> Options {
    let mut multi_notifier = notify_token("notifier-all", "tok-notify-all", "alice", "notify:send");
    multi_notifier.allowed_notify_subjects = vec!["bob".into(), "nobody".into()];
    Options {
        allow_private: true,
        tokens: vec![
            notify_token("notifier", "tok-notify", "alice", "notify:send"),
            multi_notifier,
            notify_token("chatter", "tok-chat", "alice", "session:chat"),
        ],
        ..Options::default()
    }
}

async fn notify(base: &str, token: &str, body: Value) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{base}/v1/notify"))
        .header("Authorization", format!("Bearer {token}"))
        .json(&body)
        .send()
        .await
        .unwrap()
}

async fn messages(base: &str, ck: &str) -> Vec<Value> {
    let body: Value = reqwest::Client::new()
        .get(format!("{base}/v1/web/messages"))
        .header("Cookie", ck)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    body["messages"].as_array().unwrap().clone()
}

#[tokio::test]
async fn notify_requires_a_bearer_token_with_the_notify_scope() {
    let fx = spawn(opts()).await;
    let body = json!({ "text": "hello" });
    let client = reqwest::Client::new();

    let anon = client
        .post(format!("{}/v1/notify", fx.base))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);

    // A browser session is not a notifier.
    let ck = cookie(&fx.base, "alice", "alice-pass").await;
    let cookie_only = client
        .post(format!("{}/v1/notify", fx.base))
        .header("Cookie", &ck)
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(cookie_only.status(), StatusCode::UNAUTHORIZED);

    assert_eq!(
        notify(&fx.base, "tok-chat", body.clone()).await.status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        notify(&fx.base, "tok-notify", body).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn notify_stores_cards_per_subject_and_validates_them() {
    let fx = spawn(opts()).await;
    let alice = cookie(&fx.base, "alice", "alice-pass").await;
    let bob = cookie(&fx.base, "bob", "bob-pass").await;

    let ok = notify(
        &fx.base,
        "tok-notify",
        json!({
            "text": "Saia agora para chegar a tempo.",
            "cards": [
                { "title": "Abrir no Waze", "subtitle": "Escritório", "kind": "waze",
                  "url": "waze://?ll=-23.55,-46.63&navigate=yes" },
                { "title": "Ligar", "kind": "tel", "url": "tel:+5511999990000" },
                { "title": "Detalhes", "kind": "link", "url": "https://example.com/x" }
            ]
        }),
    )
    .await;
    assert_eq!(ok.status(), StatusCode::OK);
    let reply: Value = ok.json().await.unwrap();
    assert_eq!(reply["push"]["attempted"], 0);

    let mine = messages(&fx.base, &alice).await;
    assert_eq!(mine.len(), 1);
    assert_eq!(mine[0]["role"], "assistant");
    assert_eq!(mine[0]["cards"].as_array().unwrap().len(), 3);
    assert_eq!(mine[0]["cards"][0]["kind"], "waze");
    // Another subject never sees it.
    assert!(messages(&fx.base, &bob).await.is_empty());

    for (kind, url) in [
        ("link", "javascript:alert(1)"),
        ("link", "data:text/html;base64,AAAA"),
        ("link", "file:///etc/passwd"),
        ("link", "http://example.com/"),
        ("tel", "https://example.com/"),
    ] {
        let bad = notify(
            &fx.base,
            "tok-notify",
            json!({ "text": "x", "cards": [{ "title": "t", "kind": kind, "url": url }] }),
        )
        .await;
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST, "{url}");
    }
    let unknown_field = notify(
        &fx.base,
        "tok-notify",
        json!({ "text": "x", "cards": [{ "title": "t", "kind": "link",
                 "url": "https://example.com/", "onclick": "x" }] }),
    )
    .await;
    assert!(unknown_field.status().is_client_error());
    assert_eq!(messages(&fx.base, &alice).await.len(), 1);

    // Explicit subject: denied unless allowlisted on the token AND configured as a web user.
    let denied_bob = notify(
        &fx.base,
        "tok-notify",
        json!({ "text": "para o bob sem allowlist", "subject": "bob" }),
    )
    .await;
    assert_eq!(denied_bob.status(), StatusCode::FORBIDDEN);
    assert!(messages(&fx.base, &bob).await.is_empty());

    let to_bob = notify(
        &fx.base,
        "tok-notify-all",
        json!({ "text": "para o bob", "subject": "bob" }),
    )
    .await;
    assert_eq!(to_bob.status(), StatusCode::OK);
    assert_eq!(messages(&fx.base, &bob).await.len(), 1);
    let stranger = notify(
        &fx.base,
        "tok-notify-all",
        json!({ "text": "x", "subject": "nobody" }),
    )
    .await;
    assert_eq!(stranger.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn text_messages_reach_the_agent_and_persist_in_order() {
    let fx = spawn(opts()).await;
    let alice = cookie(&fx.base, "alice", "alice-pass").await;
    let client = reqwest::Client::new();

    let anon = client
        .post(format!("{}/v1/web/messages", fx.base))
        .json(&json!({ "text": "oi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);
    let empty = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice)
        .json(&json!({ "text": "   " }))
        .send()
        .await
        .unwrap();
    assert_eq!(empty.status(), StatusCode::BAD_REQUEST);

    let first: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice)
        .json(&json!({ "text": "primeira" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(first["user"]["role"], "user");
    assert_eq!(first["reply"]["role"], "assistant");
    assert_eq!(first["reply"]["body"], "[general] primeira");

    // The second text continues the same backend session.
    let second: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice)
        .json(&json!({ "text": "segunda" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        second["reply"]["body"]
            .as_str()
            .unwrap()
            .contains("[resumed:")
    );

    let all = messages(&fx.base, &alice).await;
    let bodies: Vec<&str> = all.iter().map(|m| m["body"].as_str().unwrap()).collect();
    assert_eq!(bodies[0], "primeira");
    assert_eq!(bodies[2], "segunda");
    assert_eq!(all.len(), 4);

    // `after` returns only newer messages.
    let after_id = all[1]["id"].as_str().unwrap();
    let newer: Value = client
        .get(format!("{}/v1/web/messages?after={after_id}", fx.base))
        .header("Cookie", &alice)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(newer["messages"].as_array().unwrap().len(), 2);
}

type Received = Arc<Mutex<Vec<(HeaderMap, usize)>>>;

/// A push service that answers with `status` and records what it was sent.
async fn fake_push_service(status: AxStatus) -> (String, Received) {
    let received: Received = Arc::new(Mutex::new(vec![]));
    async fn handler(
        State((status, log)): State<(AxStatus, Received)>,
        headers: HeaderMap,
        body: axum::body::Bytes,
    ) -> AxStatus {
        log.lock().unwrap().push((headers, body.len()));
        status
    }
    let app = Router::new()
        .route("/push/{id}", post(handler))
        .with_state((status, received.clone()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/push"), received)
}

fn ua_keys() -> Value {
    let rng = SystemRandom::new();
    let private = EphemeralPrivateKey::generate(&ECDH_P256, &rng).unwrap();
    let public = private.compute_public_key().unwrap();
    json!({
        "p256dh": URL_SAFE_NO_PAD.encode(public.as_ref()),
        "auth": URL_SAFE_NO_PAD.encode([3u8; 16]),
    })
}

#[tokio::test]
async fn notify_delivers_an_encrypted_push_and_drops_expired_subscriptions() {
    let fx = spawn(opts()).await;
    let alice = cookie(&fx.base, "alice", "alice-pass").await;
    let client = reqwest::Client::new();
    let (ok_base, ok_log) = fake_push_service(AxStatus::CREATED).await;
    let (gone_base, _gone_log) = fake_push_service(AxStatus::GONE).await;

    for endpoint in [format!("{ok_base}/live"), format!("{gone_base}/dead")] {
        let resp = client
            .post(format!("{}/v1/web/push/subscriptions", fx.base))
            .header("Cookie", &alice)
            .json(&json!({ "endpoint": endpoint, "keys": ua_keys() }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
    }
    assert_eq!(
        fx.state
            .store
            .list_push_subscriptions("alice")
            .unwrap()
            .len(),
        2
    );

    let reply: Value = notify(
        &fx.base,
        "tok-notify",
        json!({ "text": "Chegou o pacote." }),
    )
    .await
    .json()
    .await
    .unwrap();
    assert_eq!(reply["push"]["attempted"], 2);
    assert_eq!(reply["push"]["delivered"], 1);
    assert_eq!(reply["push"]["expired"], 1);

    let log = ok_log.lock().unwrap();
    assert_eq!(log.len(), 1);
    let (headers, len) = &log[0];
    assert_eq!(headers["content-encoding"], "aes128gcm");
    assert!(
        headers["authorization"]
            .to_str()
            .unwrap()
            .starts_with("vapid ")
    );
    assert!(*len > 100);
    drop(log);

    let remaining = fx.state.store.list_push_subscriptions("alice").unwrap();
    assert_eq!(remaining.len(), 1);
    assert!(remaining[0].endpoint.contains("/live"));
}

/// The zero-dependency helper an agent runs to post into the inbox.
#[tokio::test]
async fn the_notify_helper_script_posts_cards() {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/agenttalk-notify.py");
    if std::process::Command::new("python3")
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("python3 not found; skipping");
        return;
    }
    let fx = spawn(opts()).await;
    let alice = cookie(&fx.base, "alice", "alice-pass").await;
    let base = fx.base.clone();
    let out = tokio::task::spawn_blocking(move || {
        std::process::Command::new("python3")
            .args([
                "-I",
                script,
                "Saia agora",
                "--waze",
                "Waze::-23.55,-46.63::Destino",
                "--tel",
                "Ligar::+55 11 99999-0000",
                "--link",
                "Detalhes::https://example.com/x",
            ])
            .env("AGENTTALK_URL", base)
            .env("AGENTTALK_TOKEN", "tok-notify")
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let msgs = messages(&fx.base, &alice).await;
    assert_eq!(msgs.len(), 1);
    let cards = msgs[0]["cards"].as_array().unwrap();
    assert_eq!(cards.len(), 3);
    assert_eq!(cards[0]["subtitle"], "Destino");
    assert_eq!(cards[1]["url"], "tel:+551199999-0000");

    let bad = tokio::task::spawn_blocking(move || {
        std::process::Command::new("python3")
            .args(["-I", script, "x", "--link", "t::javascript:alert(1)"])
            .env("AGENTTALK_URL", "http://127.0.0.1:1")
            .env("AGENTTALK_TOKEN", "tok-notify")
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(!bad.status.success());

    let spoofed_host = tokio::task::spawn_blocking(move || {
        std::process::Command::new("python3")
            .args(["-I", script, "x"])
            .env("AGENTTALK_URL", "http://localhost.evil.example")
            .env("AGENTTALK_TOKEN", "tok-notify")
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(!spoofed_host.status.success());
    assert!(
        String::from_utf8_lossy(&spoofed_host.stderr).contains("AGENTTALK_URL must be https://")
    );
}
