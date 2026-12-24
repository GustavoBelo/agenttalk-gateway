//! Integration tests for Codex GPT-Live broker (`codex_live.rs`):
//! - isolated CODEX_HOME and stripped OPENAI_API_KEY / CODEX_API_KEY
//! - defensive unknown-field stripping (`_RT_DROPPABLE`) and SKIP anti-phantom instructions
//! - WebRTC helper bridge (SDP offer/answer, oai-events delegation, junk filter, barge-in interrupt)
//! - initialItems continuity injection on fallback
//! - quota guards (weekly >= 85% via account/rateLimits/read, local rolling 5h >= 12m, usage limit error)

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;
use tempfile::TempDir;
use tokio::sync::mpsc;

use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, CodexLiveConfig, CodexTransport,
    GatewayConfig, HermesTransport, ServerConfig, TokenPrincipal, VoiceConfig, WebConfig,
};
use agenttalk_gateway::server::GatewayState;
use agenttalk_gateway::voice::codex_live::{
    CodexLiveParams, CodexQuotaDecision, evaluate_codex_quota, parse_rejected_field_name,
    run_codex_live_session,
};
use agenttalk_gateway::voice::delegation::TranscriptRingBuffer;
use agenttalk_gateway::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent};

fn write_executable(path: &PathBuf, content: &str) {
    fs::write(path, content).unwrap();
    let mut perms = fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).unwrap();
}

fn build_gateway_for_codex(
    tmp: &TempDir,
    codex_cfg: CodexLiveConfig,
) -> (Arc<GatewayState>, TokenPrincipal) {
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
                codex_voice: Some("cove".into()),
                ..AgentVoiceConfig::default()
            },
        },
    );

    let owner = TokenPrincipal {
        client_id: "voice-owner".into(),
        subject: "owner".into(),
        display_name: None,
        token: "tok-owner".into(),
        channel: "voice-desktop".into(),
        agent: "assistant".into(),
        scopes: ["session:chat", "personal:read"]
            .into_iter()
            .map(String::from)
            .collect::<BTreeSet<_>>(),
        allowed_context_sources: vec![],
        allowed_notify_subjects: vec![],
    };

    let voice = VoiceConfig {
        codex_live: codex_cfg,
        ..VoiceConfig::default()
    };

    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("codex.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice,
        web: WebConfig::default(),
        agents,
        tokens: vec![owner.clone()],
        web_users: vec![],
    };
    (GatewayState::new(cfg).unwrap(), owner)
}

#[test]
fn rejected_field_parser_handles_serde_formats() {
    assert_eq!(
        parse_rejected_field_name("unknown field `delegationAckFiller`, expected one of ..."),
        Some("delegationAckFiller".into())
    );
    assert_eq!(
        parse_rejected_field_name("unknown field: \"includeStartupContext\""),
        Some("includeStartupContext".into())
    );
}

#[tokio::test]
async fn codex_live_webrtc_broker_handles_env_isolation_droppable_fields_delegation_and_barge_in() {
    let tmp = TempDir::new().unwrap();
    let codex_log = tmp.path().join("codex_log.jsonl");
    let helper_log = tmp.path().join("helper_log.jsonl");
    let isolated_home = tmp.path().join("isolated-codex-home");

    // Fake `codex` app-server executable
    let fake_codex = tmp.path().join("fake_codex.py");
    write_executable(
        &fake_codex,
        &format!(
            r#"#!/usr/bin/env python3
import json, os, sys

log_path = {log:?}
def log(obj):
    with open(log_path, "a") as f:
        f.write(json.dumps(obj) + "\n")

log({{
    "env_codex_home": os.environ.get("CODEX_HOME"),
    "has_openai_key": "OPENAI_API_KEY" in os.environ,
    "has_codex_key": "CODEX_API_KEY" in os.environ,
}})

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

rejected_once = False
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    rid = msg.get("id")
    m = msg.get("method")
    p = msg.get("params") or {{}}
    log({{"method": m, "params": p}})
    if m == "initialize":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{"codexHome": os.environ.get("CODEX_HOME")}}}})
    elif m == "account/rateLimits/read":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{
            "ordinaryUsageAllowed": True,
            "rateLimits": {{
                "planType": "plus",
                "primary": {{"usedPercent": 15, "windowDurationMins": 300, "resetsAt": 1800000000}},
                "secondary": {{"usedPercent": 42, "windowDurationMins": 10080, "resetsAt": 1800500000}}
            }}
        }}}})
    elif m == "account/voiceSettings/write":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
    elif m == "thread/start":
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{"thread": {{"id": "thr_mock_1"}}}}}})
    elif m == "thread/realtime/start":
        # Reject delegationAckFiller once to verify defensive _RT_DROPPABLE stripping
        if not rejected_once and "delegationAckFiller" in p:
            rejected_once = True
            emit({{"jsonrpc": "2.0", "id": rid, "error": {{"code": -32602, "message": "unknown field `delegationAckFiller`, expected one of ..."}}}})
        else:
            emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
            emit({{"jsonrpc": "2.0", "method": "thread/realtime/started", "params": {{"threadId": "thr_mock_1", "realtimeSessionId": "rt_1", "version": "v3"}}}})
            emit({{"jsonrpc": "2.0", "method": "thread/realtime/sdp", "params": {{"threadId": "thr_mock_1", "sdp": "v=0\r\ns=mock-answer\r\n"}}}})
    elif m in ("turn/interrupt", "thread/realtime/stop"):
        emit({{"jsonrpc": "2.0", "id": rid, "result": {{}}}})
"#,
            log = codex_log.to_string_lossy()
        ),
    );

    // Fake WebRTC bridge helper executable
    let fake_helper = tmp.path().join("fake_webrtc_helper.py");
    write_executable(
        &fake_helper,
        &format!(
            r#"#!/usr/bin/env python3
import base64, json, sys

log_path = {log:?}
def log(obj):
    with open(log_path, "a") as f:
        f.write(json.dumps(obj) + "\n")

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({{"type": "offer", "sdp": "v=0\r\ns=mock-offer\r\n"}})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    cmd = json.loads(line)
    log(cmd)
    t = cmd.get("type")
    if t == "answer":
        emit({{"type": "ready"}})
        # Emit bot turn.created, audio_out, usage, junk delegation, and real delegation
        emit({{"type": "oai_event", "event": {{"type": "turn.created", "turn": {{"id": "turn_bot_99", "role": "assistant"}}}}}})
        emit({{"type": "audio_out", "data": base64.b64encode(b"\x00\x10\x00\x20\x00\x30").decode("ascii")}})
        emit({{"type": "oai_event", "event": {{"type": "session.usage.updated", "usage": {{"audio_duration_ms": 15000}}}}}})
        emit({{"type": "oai_event", "event": {{
            "type": "delegation.created",
            "item": {{"id": "item_junk", "type": "delegation", "content": [{{"type": "input_text", "text": "Beleza, valeu!"}}]}}
        }}}})
        emit({{"type": "oai_event", "event": {{
            "type": "delegation.created",
            "item": {{"id": "item_real", "type": "delegation", "content": [{{"type": "input_text", "text": "Check my schedule for tomorrow"}}]}}
        }}}})
    elif t == "close":
        break
"#,
            log = helper_log.to_string_lossy()
        ),
    );

    let codex_cfg = CodexLiveConfig {
        enabled: true,
        codex_bin: fake_codex.to_string_lossy().into_owned(),
        codex_home: Some(isolated_home.clone()),
        transport: CodexTransport::WebRtc,
        webrtc_helper: Some(fake_helper),
        webrtc_python_bin: Some("python3".into()),
        max_weekly_quota_pct: 85,
        max_5h_voice_minutes: 12.0,
        ..CodexLiveConfig::default()
    };

    let (state, principal) = build_gateway_for_codex(&tmp, codex_cfg);
    let sess = state
        .store
        .create_session(
            &principal.subject,
            &principal.channel,
            "assistant",
            "codex",
            &[],
        )
        .unwrap();

    // Seed transcript continuity buffer as if failing over from Gemini
    let transcript_buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(6)));
    transcript_buf
        .lock()
        .unwrap()
        .push("user", "Estávamos vendo a agenda");

    let (client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(32);
    let (server_tx, mut server_rx) = mpsc::channel::<LiveServerEvent>(32);

    let params = CodexLiveParams {
        session_id: sess.session_id.clone(),
        language: "pt-BR".into(),
        output_sample_rate: 24_000,
        voice_name: "cove".into(),
        display_name: "Assistant".into(),
        speaker_name: None,
        persona: None,
    };

    let state_run = Arc::clone(&state);
    let runner = tokio::spawn(async move {
        run_codex_live_session(
            state_run,
            principal,
            params,
            &mut client_rx,
            &server_tx,
            transcript_buf,
        )
        .await
    });

    // Receive live.ready + audio_out, then send audio + barge_in + close
    let mut got_ready = false;
    let mut got_audio = 0usize;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline && (!got_ready || got_audio == 0) {
        if let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(2), server_rx.recv()).await {
            match ev {
                LiveServerEvent::Ready { engine, .. } => {
                    assert_eq!(engine.as_str(), "gpt-live-subscription");
                    got_ready = true;
                }
                LiveServerEvent::AudioChunk(bytes) => {
                    got_audio += bytes.len();
                }
                _ => {}
            }
        }
    }
    assert!(got_ready);
    assert_eq!(got_audio, 6);

    client_tx
        .send(LiveClientEvent::AudioChunk(vec![0u8; 320]))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    client_tx.send(LiveClientEvent::BargeIn).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    client_tx.send(LiveClientEvent::Close).await.unwrap();

    let exit = tokio::time::timeout(Duration::from_secs(5), runner)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(exit, EngineExitReason::ClientClosed));

    // Verify codex app-server log: isolated CODEX_HOME, stripped keys, SKIP instructions, initialItems, droppable retry, turn/interrupt
    let codex_entries: Vec<Value> = fs::read_to_string(&codex_log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        codex_entries[0]["env_codex_home"].as_str(),
        Some(isolated_home.to_string_lossy().as_ref())
    );
    assert_eq!(codex_entries[0]["has_openai_key"], false);
    assert_eq!(codex_entries[0]["has_codex_key"], false);

    let rt_starts: Vec<&Value> = codex_entries
        .iter()
        .filter(|e| e["method"] == "thread/realtime/start")
        .collect();
    assert_eq!(
        rt_starts.len(),
        2,
        "expected initial attempt + droppable retry"
    );
    assert_eq!(rt_starts[1]["params"]["clientManagedHandoffs"], true);
    assert_eq!(rt_starts[1]["params"]["includeStartupContext"], false);
    assert!(rt_starts[1]["params"].get("delegationAckFiller").is_none());
    assert!(
        rt_starts[1]["params"]["realtimeStartInstructions"]
            .as_str()
            .unwrap()
            .contains("skip")
    );
    // The known-details note opens the conversation, before what was already said in the call.
    let items = &rt_starts[1]["params"]["initialItems"];
    assert_eq!(items[0]["role"], "developer");
    assert!(
        items[0]["text"]
            .as_str()
            .unwrap()
            .contains("nunca pergunte")
    );
    assert_eq!(items[1]["text"], "Estávamos vendo a agenda");
    assert!(
        codex_entries
            .iter()
            .any(|e| e["method"] == "turn/interrupt" && e["params"]["turnId"] == "turn_bot_99"),
        "barge-in must send turn/interrupt"
    );

    // Verify helper log received delegation.context.append for both junk (handled locally) and real task
    let helper_entries: Vec<Value> = fs::read_to_string(&helper_log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(helper_entries.iter().any(|e| {
        e["type"] == "oai_send"
            && e["event"]["type"] == "delegation.context.append"
            && e["event"]["delegation_item_id"] == "item_junk"
    }));
    assert!(helper_entries.iter().any(|e| {
        e["type"] == "oai_send"
            && e["event"]["type"] == "delegation.context.append"
            && e["event"]["delegation_item_id"] == "item_real"
    }));

    // Real delegation recorded 1 turn (junk did NOT invoke adapter!), and voice usage was persisted
    let sess_after = state.store.get_session(&sess.session_id).unwrap().unwrap();
    assert_eq!(sess_after.turn_count, 1);

    let usage = state.voice_meter.codex_voice_usage().unwrap();
    assert!(
        usage.rolling_5h_minutes >= 0.24,
        "15s audio_duration_ms should be recorded"
    );
}

#[tokio::test]
async fn codex_live_blocks_when_weekly_quota_above_85_or_5h_voice_above_12_min() {
    let tmp = TempDir::new().unwrap();
    let fake_codex = tmp.path().join("fake_codex_high_quota.py");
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
        emit({"jsonrpc": "2.0", "id": rid, "result": {
            "ordinaryUsageAllowed": True,
            "rateLimits": {
                "planType": "plus",
                "secondary": {"usedPercent": 88, "windowDurationMins": 10080}
            }
        }})
"#,
    );

    let codex_cfg = CodexLiveConfig {
        enabled: true,
        codex_bin: fake_codex.to_string_lossy().into_owned(),
        max_weekly_quota_pct: 85,
        max_5h_voice_minutes: 12.0,
        ..CodexLiveConfig::default()
    };

    let (state, principal) = build_gateway_for_codex(&tmp, codex_cfg.clone());
    let sess = state
        .store
        .create_session(
            &principal.subject,
            &principal.channel,
            "assistant",
            "quota",
            &[],
        )
        .unwrap();

    let (_client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(8);
    let (server_tx, _server_rx) = mpsc::channel::<LiveServerEvent>(8);
    let transcript_buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(6)));

    let exit = run_codex_live_session(
        Arc::clone(&state),
        principal,
        CodexLiveParams {
            session_id: sess.session_id,
            language: "pt-BR".into(),
            output_sample_rate: 24_000,
            voice_name: "cove".into(),
            display_name: "Assistant".into(),
            speaker_name: None,
            persona: None,
        },
        &mut client_rx,
        &server_tx,
        transcript_buf,
    )
    .await;

    match exit {
        EngineExitReason::Fallback { reason, .. } => {
            assert_eq!(reason, "codex_weekly_quota_guard");
        }
        other => panic!("expected Fallback(codex_weekly_quota_guard), got {other:?}"),
    }

    // Also test local 5h voice cap (>= 12.0 min) blocks pre-flight without even spawning codex
    state
        .voice_meter
        .record_codex_voice_usage("sess_prev", 730_000, 730_000)
        .unwrap();
    let decision = evaluate_codex_quota(&codex_cfg, &state.voice_meter, 0.0);
    assert!(matches!(
        decision,
        CodexQuotaDecision::Blocked { reason, .. } if reason == "codex_5h_voice_limit_reached"
    ));
}

#[tokio::test]
async fn codex_live_usage_limit_error_triggers_fallback() {
    let tmp = TempDir::new().unwrap();
    let fake_codex = tmp.path().join("fake_codex_limit.py");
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
        emit({"jsonrpc": "2.0", "id": rid, "result": {"ordinaryUsageAllowed": True, "rateLimits": {"secondary": {"usedPercent": 20}}}})
    elif m == "account/voiceSettings/write":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif m == "thread/start":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"thread": {"id": "thr_lim"}}})
    elif m == "thread/realtime/start":
        emit({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "You have hit your usage limit for live voice"}})
"#,
    );

    let codex_cfg = CodexLiveConfig {
        enabled: true,
        codex_bin: fake_codex.to_string_lossy().into_owned(),
        transport: CodexTransport::WebSocket,
        ..CodexLiveConfig::default()
    };
    let (state, principal) = build_gateway_for_codex(&tmp, codex_cfg);
    let sess = state
        .store
        .create_session(
            &principal.subject,
            &principal.channel,
            "assistant",
            "limit",
            &[],
        )
        .unwrap();

    let (_client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(8);
    let (server_tx, _server_rx) = mpsc::channel::<LiveServerEvent>(8);
    let transcript_buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(6)));

    let exit = run_codex_live_session(
        Arc::clone(&state),
        principal,
        CodexLiveParams {
            session_id: sess.session_id,
            language: "pt-BR".into(),
            output_sample_rate: 24_000,
            voice_name: "cove".into(),
            display_name: "Assistant".into(),
            speaker_name: None,
            persona: None,
        },
        &mut client_rx,
        &server_tx,
        transcript_buf,
    )
    .await;

    match exit {
        EngineExitReason::Fallback { reason, .. } => {
            assert_eq!(reason, "codex_usage_limit_reached");
        }
        other => panic!("expected Fallback(codex_usage_limit_reached), got {other:?}"),
    }
}
