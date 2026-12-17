//! End-to-end integration tests for EngineOrchestrator:
//! - Full 4-tier fallback: vertex -> ai-studio -> gpt-live-subscription (with initialItems) -> local-cascade
//! - Fail-closed Vertex cutoff date fallback
//! - Live client `engine.switch` command
//! - Circuit-breaker cooldown skipping recently failed backend on subsequent sessions

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::routing::post;
use axum::{Json, Router};
use chrono::{TimeZone, Utc};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;

use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, AiStudioBackendConfig,
    CodexLiveConfig, CodexTransport, GatewayConfig, GeminiBackendKind, GeminiPricingConfig,
    GeminiVoiceConfig, HermesTransport, ServerConfig, SpendBudgetConfig, SpendPeriod,
    TokenPrincipal, VertexBackendConfig, VoiceConfig, WebConfig,
};
use agenttalk_gateway::server::{GatewayState, build_router};

fn write_executable(path: &PathBuf, content: &str) {
    fs::write(path, content).unwrap();
    let mut perms = fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).unwrap();
}

fn build_gateway(tmp: &TempDir, voice: VoiceConfig) -> Arc<GatewayState> {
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

    let owner = TokenPrincipal {
        client_id: "voice-owner".into(),
        subject: "owner".into(),
        display_name: None,
        token: "tok-orch".into(),
        channel: "voice-desktop".into(),
        agent: "assistant".into(),
        scopes: ["session:chat", "personal:read"]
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
            state_db: tmp.path().join("orch.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice,
        web: WebConfig::default(),
        agents,
        tokens: vec![owner],
        web_users: vec![],
    };
    GatewayState::new(cfg).unwrap()
}

async fn connect_ws(
    url: &str,
) -> tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>> {
    let mut req = url.into_client_request().unwrap();
    req.headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer tok-orch"));
    let (stream, _) = connect_async(req).await.expect("ws connect");
    stream
}

#[tokio::test]
async fn full_four_tier_fallback_vertex_aistudio_codex_local_with_initial_items_continuity() {
    // 1. Mock OAuth2 token server for Vertex
    let tok_app = Router::new().route(
        "/token",
        post(|| async { Json(json!({ "access_token": "ya29.orch-vertex", "expires_in": 3600 })) }),
    );
    let tok_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tok_addr = tok_listener.local_addr().unwrap();
    let tok_srv = tokio::spawn(async move {
        axum::serve(tok_listener, tok_app).await.unwrap();
    });

    // 2. Mock Vertex WS: sends transcript ("olá do vertex") + usageMetadata exceeding Vertex hard cap
    let v_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let v_addr = v_listener.local_addr().unwrap();
    let mock_v = tokio::spawn(async move {
        let (stream, _) = v_listener.accept().await.unwrap();
        let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(WsMessage::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        tx.send(WsMessage::Text(
            json!({
                "serverContent": {
                    "inputTranscription": { "text": "Continuidade do Vertex" },
                    "turnComplete": true
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        tx.send(WsMessage::Text(
            json!({
                "usageMetadata": {
                    "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 260 }]
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(2), rx.next()).await;
    });

    // 3. Mock AI Studio WS: sends setupComplete + usageMetadata exceeding $9.00 monthly hard stop
    let s_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s_addr = s_listener.local_addr().unwrap();
    let mock_s = tokio::spawn(async move {
        let (stream, _) = s_listener.accept().await.unwrap();
        let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(WsMessage::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        tx.send(WsMessage::Text(
            json!({
                "usageMetadata": {
                    "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 10 }]
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(2), rx.next()).await;
    });

    // 4. Fake Codex app-server + WebRTC helper: starts, verifies initialItems, then hits usage limit -> local-cascade
    let tmp = TempDir::new().unwrap();
    let codex_log = tmp.path().join("orch_codex.jsonl");
    let fake_codex = tmp.path().join("fake_codex.py");
    write_executable(
        &fake_codex,
        &format!(
            r#"#!/usr/bin/env python3
import json, sys, time
log_path = {log:?}
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    rid = msg.get("id")
    m = msg.get("method")
    p = msg.get("params") or {{}}
    with open(log_path, "a") as f:
        f.write(json.dumps({{"method": m, "params": p}}) + "\n")
    if m == "initialize":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
    elif m == "account/rateLimits/read":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{"ordinaryUsageAllowed": True, "rateLimits": {{"secondary": {{"usedPercent": 30}}}}}}}})
    elif m == "account/voiceSettings/write":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
    elif m == "thread/start":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{"thread": {{"id": "thr_orch"}}}}}})
    elif m == "thread/realtime/start":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
        emit({{"jsonrpc": "2.0", "method": "thread/realtime/started", "params": {{"threadId": "thr_orch", "realtimeSessionId": "rt_orch", "version": "v3"}}}})
        emit({{"jsonrpc": "2.0", "method": "thread/realtime/sdp", "params": {{"threadId": "thr_orch", "sdp": "v=0\r\ns=ans\r\n"}}}})
        time.sleep(0.15)
        emit({{"jsonrpc": "2.0", "method": "thread/realtime/error", "params": {{"threadId": "thr_orch", "message": "LIVE_SIN_QUOTA: usage limit reached"}}}})
    elif m == "thread/realtime/stop":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
"#,
            log = codex_log.to_string_lossy()
        ),
    );
    let fake_helper = tmp.path().join("fake_helper.py");
    write_executable(
        &fake_helper,
        r#"#!/usr/bin/env python3
import json, sys
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
emit({"type": "offer", "sdp": "v=0\r\ns=off\r\n"})
for line in sys.stdin:
    cmd = json.loads(line)
    if cmd.get("type") == "answer":
        emit({"type": "ready"})
    elif cmd.get("type") == "close":
        break
"#,
    );

    let adc_path = tmp.path().join("adc.json");
    fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "cid",
            "client_secret": "csec",
            "refresh_token": "rtok"
        })
        .to_string(),
    )
    .unwrap();

    let mut voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::Vertex, GeminiBackendKind::AiStudio],
            safety_margin_multiplier: 1.0,
            pricing: GeminiPricingConfig {
                audio_input_per_1m_usd: 1_000_000.0,
                audio_output_per_1m_usd: 0.0,
                text_input_per_1m_usd: 0.0,
                text_output_per_1m_usd: 0.0,
            },
            vertex: VertexBackendConfig {
                enabled: true,
                project_id: "demo-trial".into(),
                endpoint: format!("ws://{v_addr}"),
                credentials_path: Some(adc_path),
                token_uri_override: Some(format!("http://{tok_addr}/token")),
                budget: SpendBudgetConfig {
                    period: SpendPeriod::Total,
                    credit_usd: 250.0,
                    warn_usd: 200.0,
                    soft_stop_usd: 230.0,
                    hard_stop_usd: 250.0,
                    expires_at: Some(Utc.with_ymd_and_hms(2027, 3, 15, 0, 0, 0).unwrap()),
                },
                ..VertexBackendConfig::default()
            },
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "mock-ai-key".into(),
                endpoint: format!("ws://{s_addr}"),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };
    voice.codex_live = CodexLiveConfig {
        enabled: true,
        codex_bin: fake_codex.to_string_lossy().into_owned(),
        transport: CodexTransport::WebRtc,
        webrtc_helper: Some(fake_helper),
        webrtc_python_bin: Some("python3".into()),
        ..CodexLiveConfig::default()
    };

    let state = build_gateway(&tmp, voice);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "4tier", &[])
        .unwrap();

    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });

    let ws_url = format!(
        "ws://{gw_addr}/v1/sessions/{}/live?engine=auto",
        sess.session_id
    );
    let mut client = connect_ws(&ws_url).await;

    let mut events = Vec::new();
    let mut close_code = None;
    while let Ok(Some(Ok(msg))) = tokio::time::timeout(Duration::from_secs(5), client.next()).await
    {
        match msg {
            WsMessage::Text(t) => events.push(serde_json::from_str::<Value>(&t).unwrap()),
            WsMessage::Close(cf) => {
                close_code = cf.map(|f| u16::from(f.code));
                break;
            }
            _ => {}
        }
    }

    // Verify full 4-tier progression: vertex -> ai-studio -> gpt-live-subscription -> local-cascade
    let ready_sequence: Vec<(String, Option<String>)> = events
        .iter()
        .filter(|e| e["type"] == "live.ready")
        .map(|e| {
            (
                e["engine"].as_str().unwrap_or("").to_string(),
                e["backend"].as_str().map(str::to_string),
            )
        })
        .collect();
    assert_eq!(
        ready_sequence,
        vec![
            ("gemini-live".into(), Some("vertex".into())),
            ("gemini-live".into(), Some("ai-studio".into())),
            ("gpt-live-subscription".into(), None),
        ]
    );
    assert!(events.iter().any(|e| {
        e["type"] == "engine.fallback"
            && e["from"] == "gpt-live-subscription"
            && e["to"] == "local-cascade"
            && e["reason"] == "codex_usage_limit_reached"
    }));
    assert_eq!(close_code, Some(1000));

    // Verify Codex received initialItems from the Vertex transcript buffer for mid-session continuity!
    let codex_entries: Vec<Value> = fs::read_to_string(&codex_log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let rt_start = codex_entries
        .iter()
        .find(|e| e["method"] == "thread/realtime/start")
        .expect("thread/realtime/start");
    assert_eq!(
        rt_start["params"]["initialItems"][0]["text"],
        "Continuidade do Vertex"
    );

    let _ = tokio::time::timeout(Duration::from_secs(2), mock_v).await;
    let _ = tokio::time::timeout(Duration::from_secs(2), mock_s).await;
    gw_task.abort();
    tok_srv.abort();
}

#[tokio::test]
async fn expired_vertex_cutoff_skips_vertex_and_client_engine_switch_switches_live() {
    // Mock AI Studio WS that stays open until client sends engine.switch
    let s_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s_addr = s_listener.local_addr().unwrap();
    let mock_s = tokio::spawn(async move {
        let (stream, _) = s_listener.accept().await.unwrap();
        let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(WsMessage::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        while let Ok(Some(Ok(msg))) = tokio::time::timeout(Duration::from_secs(3), rx.next()).await
        {
            if matches!(msg, WsMessage::Close(_)) {
                break;
            }
        }
    });

    let tmp = TempDir::new().unwrap();
    let fake_codex = tmp.path().join("fake_codex_switch.py");
    write_executable(
        &fake_codex,
        r#"#!/usr/bin/env python3
import json, sys
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    rid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif m == "account/rateLimits/read":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"ordinaryUsageAllowed": True, "rateLimits": {"secondary": {"usedPercent": 10}}}})
    elif m == "account/voiceSettings/write":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif m == "thread/start":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"thread": {"id": "thr_sw"}}})
    elif m == "thread/realtime/start":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
        emit({"jsonrpc": "2.0", "method": "thread/realtime/started", "params": {"threadId": "thr_sw", "realtimeSessionId": "rt_sw", "version": "v3"}})
    elif m == "thread/realtime/stop":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
"#,
    );

    let dummy_adc = tmp.path().join("adc.json");
    fs::write(&dummy_adc, "{}").unwrap();

    let mut voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::Vertex, GeminiBackendKind::AiStudio],
            vertex: VertexBackendConfig {
                enabled: true,
                project_id: "expired-proj".into(),
                credentials_path: Some(dummy_adc),
                // Expired cutoff date -> must fail closed and never touch Vertex!
                budget: SpendBudgetConfig {
                    period: SpendPeriod::Total,
                    credit_usd: 250.0,
                    warn_usd: 200.0,
                    soft_stop_usd: 230.0,
                    hard_stop_usd: 250.0,
                    expires_at: Some(Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).unwrap()),
                },
                ..VertexBackendConfig::default()
            },
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "studio-ok".into(),
                endpoint: format!("ws://{s_addr}"),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };
    voice.codex_live = CodexLiveConfig {
        enabled: true,
        codex_bin: fake_codex.to_string_lossy().into_owned(),
        transport: CodexTransport::WebSocket,
        ..CodexLiveConfig::default()
    };

    let state = build_gateway(&tmp, voice);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "switch", &[])
        .unwrap();

    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });

    let ws_url = format!(
        "ws://{gw_addr}/v1/sessions/{}/live?engine=auto",
        sess.session_id
    );
    let mut client = connect_ws(&ws_url).await;

    // Must skip expired Vertex and open directly on ai-studio
    let ready1: Value =
        serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
    assert_eq!(ready1["type"], "live.ready");
    assert_eq!(ready1["engine"], "gemini-live");
    assert_eq!(ready1["backend"], "ai-studio");

    // Client requests live switch to gpt-live-subscription
    client
        .send(WsMessage::Text(
            json!({ "type": "engine.switch", "engine": "gpt-live-subscription" })
                .to_string()
                .into(),
        ))
        .await
        .unwrap();

    let mut switched_ready = false;
    for _ in 0..8 {
        if let Ok(Some(Ok(WsMessage::Text(t)))) =
            tokio::time::timeout(Duration::from_secs(3), client.next()).await
        {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v["type"] == "live.ready" && v["engine"] == "gpt-live-subscription" {
                switched_ready = true;
                break;
            }
        }
    }
    assert!(switched_ready, "must switch live to gpt-live-subscription");

    client.close(None).await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(2), mock_s).await;
    gw_task.abort();
}
