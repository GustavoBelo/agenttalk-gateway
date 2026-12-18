//! Instant link cards during a live call: the voice model shows a card in the PWA without
//! delegating to the backend agent.

mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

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
    AiStudioBackendConfig, CodexLiveConfig, CodexTransport, GatewayConfig, GeminiBackendKind,
    GeminiVoiceConfig, ServerConfig, TokenPrincipal, VoiceConfig, WebConfig,
};
use agenttalk_gateway::server::{GatewayState, build_router};
use agenttalk_gateway::voice::codex_live::{CodexLiveParams, run_codex_live_session};
use agenttalk_gateway::voice::delegation::TranscriptRingBuffer;
use agenttalk_gateway::voice::{LiveClientEvent, LiveServerEvent};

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

async fn spawn_gateway(gemini: std::net::SocketAddr) -> Gateway {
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
    connect_voice_lang(gw, who, None).await
}

async fn connect_voice_lang(gw: &Gateway, who: Who<'_>, language: Option<&str>) -> Client {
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
    let mut url = format!(
        "{}/v1/sessions/{sid}/live?engine=gemini-live",
        gw.base.replace("http://", "ws://")
    );
    if let Some(language) = language {
        url.push_str(&format!("&language={language}"));
    }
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

/// Waits until the gateway sent Gemini the `toolResponse` for call `id`; returns that response.
async fn wait_tool_response(gemini: &MockGemini, id: &str) -> Value {
    let found = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let hit = gemini.tool_responses.lock().unwrap().iter().find_map(|v| {
                v["toolResponse"]["functionResponses"]
                    .as_array()?
                    .iter()
                    .find(|r| r["id"] == id)
                    .cloned()
            });
            if let Some(r) = hit {
                return r;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    found.unwrap_or_else(|_| panic!("no toolResponse for {id}"))
}

fn result_text(response: &Value) -> String {
    response["response"]["result"].as_str().unwrap().to_string()
}

fn show_link_call(gemini: &MockGemini, id: &str, args: Value) {
    gemini
        .cmd_tx
        .send(json!({ "toolCall": { "functionCalls": [{
            "id": id, "name": "show_link", "args": args
        }]}}))
        .unwrap();
}

async fn inbox(gw: &Gateway, user: &str, pass: &str) -> Vec<Value> {
    let cookie = common::cookie(&gw.base, user, pass).await;
    let body: Value = reqwest::Client::new()
        .get(format!("{}/v1/web/messages", gw.base))
        .header("cookie", cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    body["messages"].as_array().unwrap().clone()
}

#[tokio::test]
async fn show_link_stores_the_card_sends_the_frame_and_answers_the_model() {
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    // The declaration is a blocking tool offered even though coding dispatch is off.
    let setup = gemini.setups.lock().unwrap()[0].clone();
    let decls = setup["setup"]["tools"][0]["functionDeclarations"]
        .as_array()
        .unwrap()
        .clone();
    let decl = decls.iter().find(|d| d["name"] == "show_link").unwrap();
    assert!(decl.get("behavior").is_none());
    assert!(
        setup["setup"]["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .unwrap()
            .contains("show_link")
    );

    show_link_call(
        &gemini,
        "c1",
        json!({ "title": "Docs", "url": "https://example.com/a", "text": "Aqui", "kind": "link" }),
    );
    let frame = wait_event(&mut client, "link.card").await;
    assert_eq!(frame["message"]["body"], "Aqui");
    assert_eq!(frame["message"]["role"], "assistant");
    assert_eq!(
        frame["message"]["cards"],
        json!([{ "title": "Docs", "url": "https://example.com/a", "kind": "link" }])
    );
    let resp = wait_tool_response(&gemini, "c1").await;
    assert!(result_text(&resp).contains("Cartão mostrado"), "{resp}");
    assert!(resp.get("scheduling").is_none(), "{resp}");

    let msgs = inbox(&gw, "alice", "alice-pass").await;
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0]["id"], frame["message"]["id"]);
    assert_eq!(msgs[0]["cards"][0]["url"], "https://example.com/a");
    assert!(inbox(&gw, "bob", "bob-pass").await.is_empty());
}

#[tokio::test]
async fn show_link_builds_waze_and_maps_urls_from_places() {
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    show_link_call(
        &gemini,
        "w1",
        json!({ "title": "Rota", "url": "Av Paulista 1000, São Paulo", "kind": "waze" }),
    );
    let f = wait_event(&mut client, "link.card").await;
    assert_eq!(f["message"]["body"], "Rota");
    assert_eq!(
        f["message"]["cards"][0]["url"],
        "https://waze.com/ul?q=Av+Paulista+1000%2C+S%C3%A3o+Paulo"
    );
    assert_eq!(f["message"]["cards"][0]["kind"], "waze");

    show_link_call(
        &gemini,
        "w2",
        json!({ "title": "Casa", "url": "-23.55,-46.63", "kind": "waze" }),
    );
    let f = wait_event(&mut client, "link.card").await;
    assert_eq!(
        f["message"]["cards"][0]["url"],
        "https://waze.com/ul?ll=-23.55,-46.63&navigate=yes"
    );

    show_link_call(
        &gemini,
        "m1",
        json!({ "title": "Café", "url": "Padaria Estrela", "kind": "maps" }),
    );
    let f = wait_event(&mut client, "link.card").await;
    assert_eq!(
        f["message"]["cards"][0]["url"],
        "https://www.google.com/maps/search/?api=1&query=Padaria+Estrela"
    );
    wait_tool_response(&gemini, "m1").await;
}

#[tokio::test]
async fn show_link_rejects_disallowed_schemes_without_storing() {
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr).await;
    let mut client = connect_voice(&gw, Who::Web("alice", "alice-pass")).await;
    wait_event(&mut client, "live.ready").await;

    for (id, url) in [
        ("b1", "javascript:alert(1)"),
        ("b2", "http://example.com/x"),
    ] {
        show_link_call(
            &gemini,
            id,
            json!({ "title": "X", "url": url, "kind": "link" }),
        );
        let resp = wait_tool_response(&gemini, id).await;
        assert!(result_text(&resp).starts_with("Erro"), "{resp}");
    }
    assert!(inbox(&gw, "alice", "alice-pass").await.is_empty());
}

#[tokio::test]
async fn show_link_without_a_web_subject_is_a_tool_error() {
    let gemini = spawn_gemini().await;
    let gw = spawn_gateway(gemini.addr).await;
    let mut client = connect_voice(&gw, Who::Bearer("tok-bearer")).await;
    wait_event(&mut client, "live.ready").await;

    show_link_call(
        &gemini,
        "n1",
        json!({ "title": "Docs", "url": "https://example.com", "kind": "link" }),
    );
    let resp = wait_tool_response(&gemini, "n1").await;
    assert!(result_text(&resp).contains("sessão autenticada"), "{resp}");
    assert!(inbox(&gw, "alice", "alice-pass").await.is_empty());
}

#[tokio::test]
async fn codex_show_link_marker_stores_the_card_and_answers_the_model() {
    let tmp = TempDir::new().unwrap();
    let helper_log = tmp.path().join("helper_log.jsonl");
    let write = |path: &std::path::Path, content: &str| {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, content).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let fake_codex = tmp.path().join("fake_codex.py");
    write(
        &fake_codex,
        r#"#!/usr/bin/env python3
import json, sys
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    rid, m = msg.get("id"), msg.get("method")
    if m == "initialize":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif m == "account/rateLimits/read":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"ordinaryUsageAllowed": True, "rateLimits": {
            "planType": "plus",
            "primary": {"usedPercent": 1, "windowDurationMins": 300, "resetsAt": 1800000000},
            "secondary": {"usedPercent": 1, "windowDurationMins": 10080, "resetsAt": 1800500000}}}})
    elif m == "thread/start":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"thread": {"id": "thr_1"}}})
    elif m == "thread/realtime/start":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
        emit({"jsonrpc": "2.0", "method": "thread/realtime/started", "params": {"threadId": "thr_1"}})
        emit({"jsonrpc": "2.0", "method": "thread/realtime/sdp", "params": {"threadId": "thr_1", "sdp": "v=0\r\n"}})
    elif m in ("turn/interrupt", "thread/realtime/stop", "account/voiceSettings/write"):
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
"#,
    );
    let fake_helper = tmp.path().join("fake_helper.py");
    write(
        &fake_helper,
        &format!(
            r#"#!/usr/bin/env python3
import json, sys
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
emit({{"type": "offer", "sdp": "v=0\r\n"}})
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    cmd = json.loads(line)
    with open({log:?}, "a") as f: f.write(json.dumps(cmd) + "\n")
    t = cmd.get("type")
    if t == "answer":
        emit({{"type": "ready"}})
        # A slow backend delegation is still running when the card is asked for.
        emit({{"type": "oai_event", "event": {{"type": "delegation.created", "item": {{
            "id": "item_slow", "type": "delegation",
            "content": [{{"type": "input_text", "text": "Pesquise com calma a história do Parque Ibirapuera"}}]}}}}}})
        emit({{"type": "oai_event", "event": {{"type": "delegation.created", "item": {{
            "id": "item_link", "type": "delegation",
            "content": [{{"type": "input_text", "text": "SHOW_LINK waze | Casa | Rua das Flores 10 | Rota para casa"}}]}}}}}})
        # A status check while the slow delegation runs is answered, not queued.
        emit({{"type": "oai_event", "event": {{"type": "delegation.created", "item": {{
            "id": "item_status", "type": "delegation",
            "content": [{{"type": "input_text", "text": "CODING_STATUS"}}]}}}}}})
    elif t == "oai_send" and cmd["event"].get("delegation_item_id") == "item_link":
        emit({{"type": "oai_event", "event": {{"type": "delegation.created", "item": {{
            "id": "item_bad", "type": "delegation",
            "content": [{{"type": "input_text", "text": "SHOW_LINK link | Ruim | javascript:alert(1) | x"}}]}}}}}})
    elif t == "close":
        break
"#,
            log = helper_log.to_string_lossy()
        ),
    );

    let mut agents = std::collections::BTreeMap::new();
    let mut agent = common::agent();
    agent.voice.allow_cloud_personal = true;
    agent.mock_delay_ms = 4_000;
    agents.insert("assistant".into(), agent);
    let principal = TokenPrincipal {
        client_id: "web:alice".into(),
        subject: "alice".into(),
        display_name: Some("Alice".into()),
        token: String::new(),
        channel: "voice-web".into(),
        agent: "assistant".into(),
        scopes: ["session:chat"]
            .into_iter()
            .map(String::from)
            .collect::<BTreeSet<_>>(),
        allowed_context_sources: vec![],
        allowed_notify_subjects: vec![],
    };
    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("gw.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig {
            codex_live: CodexLiveConfig {
                enabled: true,
                codex_bin: fake_codex.to_string_lossy().into_owned(),
                codex_home: Some(tmp.path().join("home")),
                transport: CodexTransport::WebRtc,
                webrtc_helper: Some(fake_helper),
                webrtc_python_bin: Some("python3".into()),
                ..CodexLiveConfig::default()
            },
            ..VoiceConfig::default()
        },
        web: WebConfig::default(),
        agents,
        tokens: vec![],
        web_users: vec![],
    };
    let state = GatewayState::new(cfg).unwrap();
    let sess = state
        .store
        .create_session("alice", "voice-web", "assistant", "live", &[])
        .unwrap();

    let (client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(8);
    let (server_tx, mut server_rx) = mpsc::channel::<LiveServerEvent>(64);
    let params = CodexLiveParams {
        session_id: sess.session_id.clone(),
        language: "pt-BR".into(),
        output_sample_rate: 24_000,
        voice_name: "cove".into(),
        display_name: "Assistant".into(),
        speaker_name: None,
        persona: None,
    };
    let runner_state = Arc::clone(&state);
    let buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(6)));
    let runner = tokio::spawn(async move {
        run_codex_live_session(
            runner_state,
            principal,
            params,
            &mut client_rx,
            &server_tx,
            buf,
        )
        .await
    });

    let frame = tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            if let Some(LiveServerEvent::Meta(v)) = server_rx.recv().await
                && v["type"] == "link.card"
            {
                return v;
            }
        }
    })
    .await
    .expect("link.card frame");
    assert_eq!(frame["message"]["body"], "Rota para casa");
    assert_eq!(
        frame["message"]["cards"][0]["url"],
        "https://waze.com/ul?q=Rua+das+Flores+10"
    );

    // Both handoffs are answered by the gateway; neither reaches the backend agent.
    let answers = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let log = std::fs::read_to_string(&helper_log).unwrap_or_default();
            if log.contains("item_link") && log.contains("item_bad") && log.contains("item_status")
            {
                return log;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("both handoffs answered");
    assert!(answers.contains("mostrado na tela"), "{answers}");
    assert!(!answers.contains("em andamento"), "{answers}");
    assert!(answers.contains(" ativo"), "{answers}");
    assert!(answers.contains("recusado"), "{answers}");

    let stored = state.store.list_web_messages("alice", 10, None).unwrap();
    assert_eq!(stored.len(), 1);
    assert!(stored[0].cards_json.contains("waze.com/ul"));

    client_tx.send(LiveClientEvent::Close).await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(5), runner).await;
}
