//! Voice coding dispatch end to end: a mock Gemini Live server drives the tool call and the
//! user's transcripts, a mock webhook records the signed events.

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::post;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::{accept_async, connect_async};

use agenttalk_gateway::config::{
    AiStudioBackendConfig, CodingDispatchConfig, GatewayConfig, GeminiBackendKind,
    GeminiVoiceConfig, SecretBytes, ServerConfig, VoiceConfig, WebConfig,
};
use agenttalk_gateway::server::{GatewayState, build_router};
use agenttalk_gateway::voice::coding_dispatch::{phrase_sha256_hex, sign_body};

const SECRET: &[u8] = b"test-hmac-secret-0123456789";
const PHRASE: &str = "lua azul de cobre";

type Calls = Arc<Mutex<Vec<(String, Value)>>>;

struct Hook {
    url: String,
    calls: Calls,
}

/// Records every POST whose signature verifies; unsigned or mis-signed ones are kept as `null`.
async fn spawn_hook(status: axum::http::StatusCode) -> Hook {
    let calls: Calls = Arc::new(Mutex::new(vec![]));
    async fn handler(
        State((status, calls)): State<(axum::http::StatusCode, Calls)>,
        headers: HeaderMap,
        body: Bytes,
    ) -> axum::http::StatusCode {
        let sig = headers
            .get("x-agenttalk-signature")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let parsed = if sig == sign_body(SECRET, &body) {
            serde_json::from_slice(&body).unwrap_or(Value::Null)
        } else {
            Value::Null
        };
        calls.lock().unwrap().push((sig, parsed));
        status
    }
    let app = Router::new()
        .route("/hook", post(handler))
        .with_state((status, calls.clone()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Hook {
        url: format!("http://{addr}/hook"),
        calls,
    }
}

struct MockGemini {
    addr: std::net::SocketAddr,
    setups: Arc<Mutex<Vec<Value>>>,
    tool_responses: Arc<Mutex<Vec<Value>>>,
    cmd_tx: mpsc::UnboundedSender<Value>,
}

/// A Gemini Live server for one connection that sends whatever the test queues.
async fn spawn_gemini() -> MockGemini {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let setups = Arc::new(Mutex::new(vec![]));
    let tool_responses = Arc::new(Mutex::new(vec![]));
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<Value>();
    let (s, t) = (setups.clone(), tool_responses.clone());
    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let ws = accept_async(stream).await.unwrap();
        let (mut tx, mut rx) = ws.split();
        if let Some(Ok(WsMessage::Text(txt))) = rx.next().await {
            s.lock().unwrap().push(serde_json::from_str(&txt).unwrap());
        }
        tx.send(WsMessage::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        loop {
            tokio::select! {
                cmd = cmd_rx.recv() => match cmd {
                    Some(v) => { tx.send(WsMessage::Text(v.to_string().into())).await.unwrap(); }
                    None => break,
                },
                msg = rx.next() => match msg {
                    Some(Ok(WsMessage::Text(txt))) => {
                        let v: Value = serde_json::from_str(&txt).unwrap();
                        if v.get("toolResponse").is_some() { t.lock().unwrap().push(v); }
                    }
                    Some(Ok(_)) => {}
                    _ => break,
                },
            }
        }
    });
    MockGemini {
        addr,
        setups,
        tool_responses,
        cmd_tx,
    }
}

struct Gateway {
    base: String,
    _tmp: TempDir,
}

async fn spawn_gateway(gemini: std::net::SocketAddr, hook_url: &str, ttl_secs: u64) -> Gateway {
    let tmp = TempDir::new().unwrap();
    let mut agents = std::collections::BTreeMap::new();
    let mut agent = common::agent();
    // Web users hold personal:read, which otherwise keeps the call off cloud engines.
    agent.voice.allow_cloud_personal = true;
    agents.insert("assistant".into(), agent);
    let voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::AiStudio],
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "test-key".into(),
                endpoint: format!("ws://{gemini}"),
                model: "models/gemini-test".into(),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        coding_dispatch: CodingDispatchConfig {
            enabled: true,
            webhook_url: Some(hook_url.into()),
            hmac_secret: SecretBytes(SECRET.to_vec()),
            magic_phrase_sha256: Some(phrase_sha256_hex(PHRASE)),
            allowed_projects: vec!["api".into(), "web".into()],
            allowed_subjects: vec!["alice".into()],
            approval_ttl_secs: ttl_secs,
            ..CodingDispatchConfig::default()
        },
        ..VoiceConfig::default()
    };
    let mut owner_token = common::notify_token("bearer", "tok-bearer", "alice", "session:chat");
    owner_token.channel = "voice-web".into();
    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("gw.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice,
        web: WebConfig::default(),
        agents,
        tokens: vec![owner_token],
        web_users: vec![
            common::web_user("alice", "alice-pass"),
            common::web_user("bob", "bob-pass"),
        ],
    };
    let state = GatewayState::new(cfg).unwrap();
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Gateway {
        base: format!("http://{addr}"),
        _tmp: tmp,
    }
}

type Client =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

enum Who<'a> {
    Web(&'a str, &'a str),
    Bearer(&'a str),
}

async fn connect_voice(gw: &Gateway, who: Who<'_>) -> Client {
    let is_web = matches!(who, Who::Web(_, _));
    let (auth_name, auth_value) = match who {
        Who::Web(user, pass) => ("cookie", common::cookie(&gw.base, user, pass).await),
        Who::Bearer(tok) => ("authorization", format!("Bearer {tok}")),
    };
    let created: Value = reqwest::Client::new()
        .post(format!("{}/v1/sessions", gw.base))
        .header(auth_name, &auth_value)
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = created["session_id"].as_str().unwrap();
    let url = format!(
        "{}/v1/sessions/{sid}/live?engine=gemini-live",
        gw.base.replace("http://", "ws://")
    );
    let mut req = url.into_client_request().unwrap();
    req.headers_mut()
        .insert(auth_name, HeaderValue::from_str(&auth_value).unwrap());
    if is_web {
        req.headers_mut()
            .insert("origin", HeaderValue::from_str(&gw.base).unwrap());
    }
    let (stream, _) = connect_async(req).await.expect("ws");
    stream
}

/// Reads control frames until one has `type == kind`.
async fn wait_event(client: &mut Client, kind: &str) -> Value {
    let found = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match client.next().await {
                Some(Ok(WsMessage::Text(t))) => {
                    let v: Value = serde_json::from_str(&t).unwrap();
                    if v["type"] == kind {
                        return v;
                    }
                }
                Some(Ok(_)) => {}
                other => panic!("socket ended waiting for {kind}: {other:?}"),
            }
        }
    })
    .await;
    found.unwrap_or_else(|_| panic!("timed out waiting for {kind}"))
}

fn say(gemini: &MockGemini, text: &str) {
    gemini
        .cmd_tx
        .send(json!({ "serverContent": { "inputTranscription": { "text": text } } }))
        .unwrap();
}

fn plan_call(gemini: &MockGemini, project: &str) {
    gemini
        .cmd_tx
        .send(json!({ "toolCall": { "functionCalls": [{
            "id": "call_plan",
            "name": "dispatch_coding_plan",
            "args": { "project": project, "title": "Fix login", "prompt": "Make login faster" }
        }]}}))
        .unwrap();
}

fn declared_tools(gemini: &MockGemini) -> Vec<String> {
    gemini.setups.lock().unwrap()[0]["setup"]["tools"][0]["functionDeclarations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["name"].as_str().unwrap().to_string())
        .collect()
}

fn count(hook: &Hook, event: &str) -> usize {
    hook.calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, v)| v["event"] == event)
        .count()
}

#[tokio::test]
async fn plan_is_signed_and_only_the_spoken_phrase_executes_it_once() {
    let hook = spawn_hook(axum::http::StatusCode::OK).await;
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr, &hook.url, 300).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    // The model is offered the plan and read-only status tools (nothing that approves), and never sees the phrase.
    assert_eq!(
        declared_tools(&gemini),
        [
            "delegate_to_hermes",
            "dispatch_coding_plan",
            "check_coding_dispatch_status",
        ]
    );
    let setup_text = gemini.setups.lock().unwrap()[0].to_string();
    assert!(!setup_text.contains(&phrase_sha256_hex(PHRASE)));
    assert!(!setup_text.contains("lua azul"));
    assert!(!setup_text.contains("coding.execute"));

    plan_call(&gemini, "API");
    let planned = wait_event(&mut client, "coding.planned").await;
    assert_eq!(planned["project"], "api");
    assert_eq!(planned["title"], "Fix login");
    assert!(planned.get("prompt").is_none());

    {
        let calls = hook.calls.lock().unwrap();
        let (sig, body) = &calls[0];
        assert!(sig.starts_with("sha256="));
        assert_eq!(body["event"], "coding.plan");
        assert_eq!(body["mode"], "plan");
        assert_eq!(body["subject"], "alice");
        assert_eq!(body["project"], "api");
        assert_eq!(body["prompt"], "Make login faster");
        assert_eq!(body["dispatch_id"], planned["dispatch_id"]);
    }
    // The model got the plan result as its tool response.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(gemini.tool_responses.lock().unwrap().len(), 1);

    // Speech without the phrase, and the phrase only half said, do nothing.
    say(&gemini, "pode mandar executar isso");
    say(&gemini, " lua azul");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(count(&hook, "coding.execute"), 0);

    // The phrase arrives split over fragments inside natural speech.
    say(&gemini, " de");
    say(&gemini, " cobre, obrigado");
    let executed = wait_event(&mut client, "coding.executed").await;
    assert_eq!(executed["dispatch_id"], planned["dispatch_id"]);
    {
        let calls = hook.calls.lock().unwrap();
        let (_, body) = calls
            .iter()
            .find(|(_, v)| v["event"] == "coding.execute")
            .unwrap();
        assert_eq!(body["mode"], "execute");
        assert_eq!(body["dispatch_id"], planned["dispatch_id"]);
        assert_eq!(body["prompt"], "Make login faster");
        assert_eq!(body["subject"], "alice");
    }

    // The approval was consumed: saying the phrase again runs nothing.
    say(&gemini, " lua azul de cobre");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(count(&hook, "coding.execute"), 1);
    assert_eq!(count(&hook, "coding.plan"), 1);
}

#[tokio::test]
async fn the_phrase_alone_or_from_the_assistant_or_forged_tools_never_executes() {
    let hook = spawn_hook(axum::http::StatusCode::OK).await;
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr, &hook.url, 300).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    // No plan yet: the phrase means nothing.
    say(&gemini, " lua azul de cobre");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(count(&hook, "coding.execute"), 0);

    plan_call(&gemini, "web");
    wait_event(&mut client, "coding.planned").await;

    // The phrase said by the assistant (output transcription) is not the user's approval.
    gemini
        .cmd_tx
        .send(
            json!({ "serverContent": { "outputTranscription": { "text": "lua azul de cobre" } } }),
        )
        .unwrap();
    // Neither is a made-up tool call from the model.
    gemini
        .cmd_tx
        .send(json!({ "toolCall": { "functionCalls": [{
            "id": "call_forged", "name": "dispatch_coding_execute",
            "args": { "dispatch_id": "x", "request": "run it" }
        }]}}))
        .unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(count(&hook, "coding.execute"), 0);
}

#[tokio::test]
async fn an_expired_plan_cannot_be_approved() {
    let hook = spawn_hook(axum::http::StatusCode::OK).await;
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr, &hook.url, 1).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    plan_call(&gemini, "api");
    wait_event(&mut client, "coding.planned").await;
    tokio::time::sleep(Duration::from_millis(1300)).await;
    say(&gemini, " lua azul de cobre");
    let expired = wait_event(&mut client, "coding.expired").await;
    assert_eq!(expired["title"], "Fix login");
    assert_eq!(count(&hook, "coding.execute"), 0);
}

#[tokio::test]
async fn disallowed_projects_never_reach_the_webhook() {
    let hook = spawn_hook(axum::http::StatusCode::OK).await;
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr, &hook.url, 300).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    plan_call(&gemini, "secrets-repo");
    let failed = wait_event(&mut client, "coding.plan_failed").await;
    assert_eq!(failed["code"], "project_not_allowed");
    assert_eq!(count(&hook, "coding.plan"), 0);

    // Nothing is pending, so even the right phrase has nothing to run.
    say(&gemini, " lua azul de cobre");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(hook.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_rejecting_webhook_leaves_nothing_pending() {
    let hook = spawn_hook(axum::http::StatusCode::INTERNAL_SERVER_ERROR).await;
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr, &hook.url, 300).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    plan_call(&gemini, "api");
    let failed = wait_event(&mut client, "coding.plan_failed").await;
    assert_eq!(failed["code"], "webhook_rejected");
    say(&gemini, " lua azul de cobre");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(count(&hook, "coding.execute"), 0);
}

#[tokio::test]
async fn other_subjects_and_bearer_clients_get_no_dispatch_tool() {
    let hook = spawn_hook(axum::http::StatusCode::OK).await;

    // A web user outside allowed_subjects.
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr, &hook.url, 300).await;
    let mut bob = connect_voice(&gw, Who::Web("bob", "bob-pass")).await;
    wait_event(&mut bob, "live.ready").await;
    assert_eq!(declared_tools(&gemini), ["delegate_to_hermes"]);
    assert!(
        !gemini.setups.lock().unwrap()[0]
            .to_string()
            .contains("CODING TASKS")
    );

    // An allowed subject, but over a bearer token instead of the web session.
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr, &hook.url, 300).await;
    let mut bearer = connect_voice(&gw, Who::Bearer("tok-bearer")).await;
    wait_event(&mut bearer, "live.ready").await;
    assert_eq!(declared_tools(&gemini), ["delegate_to_hermes"]);

    // Even a forged call and the right phrase from them do nothing.
    plan_call(&gemini, "api");
    say(&gemini, " lua azul de cobre");
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(hook.calls.lock().unwrap().is_empty());
}
