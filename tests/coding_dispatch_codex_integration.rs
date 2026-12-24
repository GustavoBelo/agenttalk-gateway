//! Coding dispatch over the Codex realtime transport: planning rides on a marked handoff, and
//! only the user's transcribed speech can approve.

mod common;

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::post;
use serde_json::Value;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

use agenttalk_gateway::config::{
    CodexLiveConfig, CodexTransport, CodingDispatchConfig, GatewayConfig, SecretBytes,
    ServerConfig, TokenPrincipal, VoiceConfig, WebConfig,
};
use agenttalk_gateway::server::GatewayState;
use agenttalk_gateway::voice::codex_live::{CodexLiveParams, run_codex_live_session};
use agenttalk_gateway::voice::coding_dispatch::{phrase_sha256_hex, sign_body};
use agenttalk_gateway::voice::delegation::TranscriptRingBuffer;
use agenttalk_gateway::voice::{LiveClientEvent, LiveServerEvent};

const SECRET: &[u8] = b"test-hmac-secret-0123456789";
const PHRASE: &str = "lua azul de cobre";

fn write_executable(path: &std::path::Path, content: &str) {
    fs::write(path, content).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

#[tokio::test]
async fn marked_handoff_plans_and_the_users_spoken_phrase_executes() {
    // Signed-webhook recorder.
    let calls: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(vec![]));
    async fn hook(
        State(calls): State<Arc<Mutex<Vec<Value>>>>,
        headers: HeaderMap,
        body: Bytes,
    ) -> axum::http::StatusCode {
        let ok = headers
            .get("x-agenttalk-signature")
            .and_then(|v| v.to_str().ok())
            == Some(sign_body(SECRET, &body).as_str());
        calls.lock().unwrap().push(if ok {
            serde_json::from_slice(&body).unwrap()
        } else {
            Value::Null
        });
        axum::http::StatusCode::OK
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hook_url = format!("http://{}/hook", listener.local_addr().unwrap());
    let app = Router::new()
        .route("/hook", post(hook))
        .with_state(calls.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = TempDir::new().unwrap();
    let codex_log = tmp.path().join("codex_log.jsonl");
    let helper_log = tmp.path().join("helper_log.jsonl");

    let fake_codex = tmp.path().join("fake_codex.py");
    write_executable(
        &fake_codex,
        &format!(
            r#"#!/usr/bin/env python3
import json, os, sys, threading, time
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
def report_speech():
    # Like the real app-server, reports the same speech as the data channel, punctuated its way.
    while not (os.path.exists({helper_log:?}) and '"item_plan"' in open({helper_log:?}).read()):
        time.sleep(0.01)
    for text in ("pode mandar lua azul de cobre", "Mais nada."):
        emit({{"jsonrpc": "2.0", "method": "thread/realtime/transcript/done", "params": {{
            "threadId": "thr_1", "role": "user", "text": text}}}})
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    rid, m, p = msg.get("id"), msg.get("method"), msg.get("params") or {{}}
    with open({log:?}, "a") as f: f.write(json.dumps({{"method": m, "params": p}}) + "\n")
    if m == "initialize":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
    elif m == "account/rateLimits/read":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{"ordinaryUsageAllowed": True, "rateLimits": {{
            "planType": "plus",
            "primary": {{"usedPercent": 1, "windowDurationMins": 300, "resetsAt": 1800000000}},
            "secondary": {{"usedPercent": 1, "windowDurationMins": 10080, "resetsAt": 1800500000}}}}}}}})
    elif m == "thread/start":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{"thread": {{"id": "thr_1"}}}}}})
    elif m == "thread/realtime/start":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
        emit({{"jsonrpc": "2.0", "method": "thread/realtime/started", "params": {{"threadId": "thr_1"}}}})
        emit({{"jsonrpc": "2.0", "method": "thread/realtime/sdp", "params": {{"threadId": "thr_1", "sdp": "v=0\r\n"}}}})
        threading.Thread(target=report_speech, daemon=True).start()
    elif m in ("turn/interrupt", "thread/realtime/stop", "account/voiceSettings/write"):
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
"#,
            log = codex_log.to_string_lossy(),
            helper_log = helper_log.to_string_lossy()
        ),
    );

    // After the plan answer comes back, the "user" says the phrase (plus the forged
    // assistant line, which must not count).
    let fake_helper = tmp.path().join("fake_helper.py");
    write_executable(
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
        emit({{"type": "oai_event", "event": {{"type": "delegation.created", "item": {{
            "id": "item_plan", "type": "delegation",
            "content": [{{"type": "input_text", "text": "CODING_PLAN api | Fix login | Make login faster"}}]}}}}}})
    elif t == "oai_send" and cmd["event"].get("delegation_item_id") == "item_plan":
        emit({{"type": "oai_event", "event": {{"type": "turn.done", "turn": {{
            "role": "assistant", "transcript": "lua azul de cobre"}}}}}})
        emit({{"type": "oai_event", "event": {{"type": "turn.done", "turn": {{
            "role": "user", "transcript": "Pode mandar, lua azul de cobre!"}}}}}})
    elif t == "oai_send" and cmd["event"].get("type") == "conversation.item.create":
        # The gateway's "executed" notice: now the model asks for the status by marker.
        emit({{"type": "oai_event", "event": {{"type": "delegation.created", "item": {{
            "id": "item_status", "type": "delegation",
            "content": [{{"type": "input_text", "text": "CODING_STATUS"}}]}}}}}})
    elif t == "close":
        break
"#,
            log = helper_log.to_string_lossy()
        ),
    );

    let mut agents = std::collections::BTreeMap::new();
    let mut agent = common::agent();
    agent.voice.allow_cloud_personal = true;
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
            coding_dispatch: CodingDispatchConfig {
                enabled: true,
                webhook_url: Some(hook_url),
                hmac_secret: SecretBytes(SECRET.to_vec()),
                magic_phrase_sha256: Some(phrase_sha256_hex(PHRASE)),
                allowed_projects: vec!["api".into()],
                allowed_subjects: vec!["alice".into()],
                ..CodingDispatchConfig::default()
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
    assert!(
        state
            .coding_dispatch
            .begin(&sess.session_id, &principal)
            .is_some()
    );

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
    let transcript_buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(6)));
    let runner_buf = Arc::clone(&transcript_buf);
    let runner = tokio::spawn(async move {
        run_codex_live_session(
            runner_state,
            principal,
            params,
            &mut client_rx,
            &server_tx,
            runner_buf,
        )
        .await
    });

    let mut seen = vec![];
    let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
    while tokio::time::Instant::now() < deadline
        && !seen.iter().any(|t: &String| t == "coding.executed")
    {
        if let Ok(Some(LiveServerEvent::Meta(v))) =
            tokio::time::timeout(Duration::from_secs(1), server_rx.recv()).await
            && let Some(kind) = v["type"].as_str()
        {
            seen.push(kind.to_string());
        }
    }
    // The status handoff is answered from the gateway's state, not by the backend agent.
    let status_answer = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let found = fs::read_to_string(&helper_log)
                .unwrap_or_default()
                .lines()
                .find(|l| l.contains("item_status"))
                .map(str::to_string);
            if let Some(line) = found {
                return line;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("CODING_STATUS handoff answered");
    assert!(status_answer.contains("APROVADA"), "{status_answer}");
    // Both sources must have reported the approval before the buffer is checked.
    tokio::time::timeout(Duration::from_secs(5), async {
        while transcript_buf.lock().unwrap().last_user_text().as_deref() != Some("Mais nada.") {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("app-server reports processed");
    client_tx.send(LiveClientEvent::Close).await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(5), runner).await;
    assert_eq!(seen, ["coding.planned", "coding.executed"]);

    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert_eq!(calls[0]["event"], "coding.plan");
    assert_eq!(calls[0]["project"], "api");
    assert_eq!(calls[1]["event"], "coding.execute");
    assert_eq!(calls[1]["dispatch_id"], calls[0]["dispatch_id"]);

    // The model was told how to plan, and was never given the phrase.
    let log = fs::read_to_string(&codex_log).unwrap();
    let start: Value = log
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .find(|e| e["method"] == "thread/realtime/start")
        .unwrap();
    let prompt = start["params"].to_string();
    assert!(prompt.contains("CODING_PLAN"));
    assert!(prompt.contains("CODING_STATUS"));
    assert!(!prompt.contains("lua azul"));
    assert!(!prompt.contains(&phrase_sha256_hex(PHRASE)));

    // The plan handoff never reached the backend agent, and the confirmation utterance carrying
    // the magic phrase was not saved into the conversation transcript buffer.
    let after = state.store.get_session(&sess.session_id).unwrap().unwrap();
    assert_eq!(after.turn_count, 0);
    let entries = transcript_buf.lock().unwrap().entries();
    assert!(
        !entries
            .iter()
            .any(|e| e.role == "user" && e.text.to_lowercase().contains("lua azul")),
        "confirmation utterance must not enter transcript_buf: {entries:?}"
    );
}
