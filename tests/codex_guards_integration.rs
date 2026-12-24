//! Integration tests for the Codex GPT-Live safety guards: minimal child environment and process
//! groups, sandboxed agent thread, fatal loss of the skip instructions, fail-closed quota reads,
//! mid-session weekly/5h enforcement with incremental usage persistence, speaking-state
//! transitions, JSON-RPC request/response disambiguation and stale delegation results.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, CodexLiveConfig, CodexTransport,
    GatewayConfig, HermesTransport, ServerConfig, TokenPrincipal, VoiceConfig, WebConfig,
};
use agenttalk_gateway::server::GatewayState;
use agenttalk_gateway::voice::codex_live::{
    CodexLiveParams, CodexLiveTiming, refresh_codex_rate_limits_if_stale,
    run_codex_live_session_with_timing,
};
use agenttalk_gateway::voice::delegation::TranscriptRingBuffer;
use agenttalk_gateway::voice::meter::CodexRateLimitSnapshot;
use agenttalk_gateway::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent};

/// Shared fake `codex app-server`. `__RATE__`, `__START__` and `__AFTER__` are test hooks; every
/// spawn logs the child's environment keys first so tests can see exactly what leaked in.
const FAKE_CODEX: &str = r#"#!/usr/bin/env python3
import json, os, subprocess, sys, time

LOG = __LOG__
def log(o):
    with open(LOG, "a") as f:
        f.write(json.dumps(o) + "\n")
def emit(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()

log({"spawn": True, "env_keys": sorted(os.environ.keys()), "codex_home": os.environ.get("CODEX_HOME")})
__SPAWN__

RL = {"ordinaryUsageAllowed": True, "rateLimits": {"planType": "plus", "secondary": {"usedPercent": 20, "resetsAt": 1800500000}}}
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if "method" not in msg:
        log({"client_response": msg})
        continue
    rid = msg.get("id")
    m = msg.get("method")
    p = msg.get("params") or {}
    log({"method": m, "params": p})
    if m == "initialize":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif m == "account/rateLimits/read":
__RATE__
    elif m == "account/voiceSettings/write":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif m == "thread/start":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"thread": {"id": "thr_g"}}})
    elif m == "thread/realtime/start":
__START__
    elif m in ("turn/interrupt", "thread/realtime/stop"):
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
"#;

const RATE_OK: &str = r#"        emit({"jsonrpc": "2.0", "id": rid, "result": RL})"#;

const START_WS: &str = r#"        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
        emit({"jsonrpc": "2.0", "method": "thread/realtime/started", "params": {"threadId": "thr_g", "realtimeSessionId": "rt", "version": "v3"}})
__AFTER__"#;

const START_WEBRTC: &str = r#"        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
        emit({"jsonrpc": "2.0", "method": "thread/realtime/started", "params": {"threadId": "thr_g", "realtimeSessionId": "rt", "version": "v3"}})
        emit({"jsonrpc": "2.0", "method": "thread/realtime/sdp", "params": {"threadId": "thr_g", "sdp": "v=0\r\ns=answer\r\n"}})
__AFTER__"#;

struct FakeCodex {
    rate: String,
    start: String,
    after_start: String,
    spawn: String,
}

impl FakeCodex {
    fn websocket() -> Self {
        Self {
            rate: RATE_OK.into(),
            start: START_WS.into(),
            after_start: String::new(),
            spawn: String::new(),
        }
    }

    fn webrtc() -> Self {
        Self {
            start: START_WEBRTC.into(),
            ..Self::websocket()
        }
    }

    fn write(&self, path: &Path, log: &Path) {
        let start = self.start.replace("__AFTER__", &self.after_start);
        let script = FAKE_CODEX
            .replace("__LOG__", &format!("{:?}", log.to_string_lossy()))
            .replace("__SPAWN__", &self.spawn)
            .replace("__RATE__", &self.rate)
            .replace("__START__", &start);
        write_executable(path, &script);
    }
}

fn write_executable(path: &Path, content: &str) {
    fs::write(path, content).unwrap();
    let mut perms = fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).unwrap();
}

fn read_log(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn owner() -> TokenPrincipal {
    TokenPrincipal {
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
    }
}

fn build_gateway(tmp: &TempDir, codex: CodexLiveConfig, mock_delay_ms: u64) -> Arc<GatewayState> {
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
            mock_delay_ms,
            models: AgentModelsConfig::default(),
            voice: AgentVoiceConfig {
                display_name: Some("Assistant".into()),
                allow_cloud_personal: true,
                codex_voice: Some("cove".into()),
                ..AgentVoiceConfig::default()
            },
        },
    );
    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("codex-guards.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig {
            codex_live: codex,
            ..VoiceConfig::default()
        },
        web: WebConfig::default(),
        agents,
        tokens: vec![owner()],
        web_users: vec![],
    };
    GatewayState::new(cfg).unwrap()
}

fn ws_cfg(tmp: &TempDir, fake: &Path) -> CodexLiveConfig {
    CodexLiveConfig {
        enabled: true,
        codex_bin: fake.to_string_lossy().into_owned(),
        codex_home: Some(tmp.path().join("isolated-home")),
        transport: CodexTransport::WebSocket,
        ..CodexLiveConfig::default()
    }
}

fn fast_timing() -> CodexLiveTiming {
    CodexLiveTiming {
        tick: Duration::from_millis(100),
        persist_interval: Duration::from_millis(150),
    }
}

struct Session {
    client_tx: mpsc::Sender<LiveClientEvent>,
    server_rx: mpsc::Receiver<LiveServerEvent>,
    join: JoinHandle<EngineExitReason>,
}

fn start(state: &Arc<GatewayState>, timing: CodexLiveTiming) -> Session {
    let session = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "codex-guards", &[])
        .unwrap();
    let (client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(32);
    let (server_tx, server_rx) = mpsc::channel::<LiveServerEvent>(256);
    let st = Arc::clone(state);
    let params = CodexLiveParams {
        session_id: session.session_id,
        language: "pt-BR".into(),
        output_sample_rate: 24_000,
        voice_name: "cove".into(),
        display_name: "Assistant".into(),
        speaker_name: None,
        persona: None,
    };
    let join = tokio::spawn(async move {
        run_codex_live_session_with_timing(
            st,
            owner(),
            params,
            &mut client_rx,
            &server_tx,
            Arc::new(Mutex::new(TranscriptRingBuffer::new(6))),
            timing,
        )
        .await
    });
    Session {
        client_tx,
        server_rx,
        join,
    }
}

impl Session {
    async fn wait_ready(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Ok(Some(LiveServerEvent::Ready { .. })) =
                tokio::time::timeout(Duration::from_millis(500), self.server_rx.recv()).await
            {
                return;
            }
        }
        panic!("never saw live.ready");
    }

    async fn finish(self, within: Duration) -> EngineExitReason {
        tokio::time::timeout(within, self.join)
            .await
            .expect("session must terminate")
            .unwrap()
    }
}

fn fallback_reason(exit: &EngineExitReason) -> &str {
    match exit {
        EngineExitReason::Fallback { reason, .. } => reason.as_str(),
        other => panic!("expected Fallback, got {other:?}"),
    }
}

fn process_alive(pid: u64) -> bool {
    match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => {
            // State is the field after the ")" that closes the command name; zombies are dead.
            let state = stat
                .rsplit(')')
                .next()
                .and_then(|s| s.split_whitespace().next());
            state != Some("Z")
        }
        Err(_) => false,
    }
}

async fn assert_dies(pid: u64, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if !process_alive(pid) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("{what} (pid {pid}) outlived the session: its process group was not killed");
}

fn allowed_env_keys() -> HashSet<&'static str> {
    [
        "PATH",
        "HOME",
        "USER",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "CODEX_HOME",
        // Injected by the Python runtime itself (C-locale coercion), not inherited.
        "LC_CTYPE",
    ]
    .into_iter()
    .collect()
}

#[tokio::test]
async fn children_get_minimal_env_sandboxed_thread_and_their_own_process_group() {
    let tmp = TempDir::new().unwrap();
    let codex_log = tmp.path().join("codex.jsonl");
    let helper_log = tmp.path().join("helper.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let helper = tmp.path().join("fake_helper.py");

    let mut codex = FakeCodex::webrtc();
    // A grandchild that would outlive a plain `kill(child)`.
    codex.spawn = r#"gc = subprocess.Popen(["sleep", "300"])
log({"grandchild": gc.pid})"#
        .into();
    codex.write(&fake, &codex_log);

    write_executable(
        &helper,
        &format!(
            r#"#!/usr/bin/env python3
import json, os, subprocess, sys
LOG = {log:?}
def log(o):
    with open(LOG, "a") as f:
        f.write(json.dumps(o) + "\n")
def emit(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
gc = subprocess.Popen(["sleep", "300"])
log({{"env_keys": sorted(os.environ.keys()), "codex_home": os.environ.get("CODEX_HOME"), "grandchild": gc.pid}})
emit({{"type": "offer", "sdp": "v=0\r\ns=offer\r\n"}})
for line in sys.stdin:
    cmd = json.loads(line)
    if cmd.get("type") == "answer":
        emit({{"type": "ready"}})
    elif cmd.get("type") == "close":
        break
"#,
            log = helper_log.to_string_lossy()
        ),
    );

    let cfg = CodexLiveConfig {
        transport: CodexTransport::WebRtc,
        webrtc_helper: Some(helper.clone()),
        webrtc_python_bin: Some("python3".into()),
        ..ws_cfg(&tmp, &fake)
    };
    let isolated_home = cfg.codex_home.clone().unwrap();
    let state = build_gateway(&tmp, cfg, 0);
    let mut session = start(&state, CodexLiveTiming::default());
    session.wait_ready().await;
    session
        .client_tx
        .send(LiveClientEvent::Close)
        .await
        .unwrap();
    let exit = session.finish(Duration::from_secs(5)).await;
    assert!(matches!(exit, EngineExitReason::ClientClosed), "{exit:?}");

    let codex_entries = read_log(&codex_log);
    let helper_entries = read_log(&helper_log);
    let allowed = allowed_env_keys();
    for (who, entries) in [("codex", &codex_entries), ("helper", &helper_entries)] {
        let spawn = entries
            .iter()
            .find(|e| e.get("env_keys").is_some())
            .unwrap_or_else(|| panic!("{who} never logged its env"));
        let keys: Vec<&str> = spawn["env_keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_str().unwrap())
            .collect();
        let leaked: Vec<&&str> = keys.iter().filter(|k| !allowed.contains(**k)).collect();
        assert!(
            leaked.is_empty(),
            "{who} inherited non-allowlisted env vars: {leaked:?}"
        );
        assert_eq!(
            spawn["codex_home"].as_str(),
            Some(isolated_home.to_string_lossy().as_ref()),
            "{who} must get the configured CODEX_HOME"
        );
    }

    let thread_start = codex_entries
        .iter()
        .find(|e| e["method"] == "thread/start")
        .expect("thread/start");
    assert_eq!(thread_start["params"]["approvalPolicy"], "never");
    assert_eq!(thread_start["params"]["sandbox"], "read-only");

    let codex_gc = codex_entries
        .iter()
        .find_map(|e| e["grandchild"].as_u64())
        .expect("codex grandchild pid");
    let helper_gc = helper_entries
        .iter()
        .find_map(|e| e["grandchild"].as_u64())
        .expect("helper grandchild pid");
    assert_dies(codex_gc, "codex grandchild").await;
    assert_dies(helper_gc, "helper grandchild").await;
}

#[tokio::test]
async fn rejecting_realtime_start_instructions_is_fatal_and_never_retried_without_them() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let mut codex = FakeCodex::websocket();
    codex.start = r#"        emit({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "unknown field `realtimeStartInstructions`, expected one of ..."}})"#.into();
    codex.write(&fake, &log);

    let state = build_gateway(&tmp, ws_cfg(&tmp, &fake), 0);
    let session = start(&state, CodexLiveTiming::default());
    let exit = session.finish(Duration::from_secs(8)).await;
    assert_eq!(
        fallback_reason(&exit),
        "codex_skip_instructions_unsupported"
    );

    let starts = read_log(&log)
        .into_iter()
        .filter(|e| e["method"] == "thread/realtime/start")
        .count();
    assert_eq!(starts, 1, "must not retry without the skip instructions");
}

#[tokio::test]
async fn unknown_developer_role_costs_the_note_not_the_call() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let mut codex = FakeCodex::websocket();
    codex.start = format!(
        r#"        if any(i["role"] == "developer" for i in p.get("initialItems", [])):
            emit({{"jsonrpc": "2.0", "id": rid, "error": {{"code": -32600, "message": "Invalid request: unknown variant `developer`, expected `user` or `assistant`"}}}})
            continue
{START_WS}"#
    );
    codex.write(&fake, &log);

    let state = build_gateway(&tmp, ws_cfg(&tmp, &fake), 0);
    let mut session = start(&state, CodexLiveTiming::default());
    session.wait_ready().await;
    session.join.abort();

    let starts: Vec<Value> = read_log(&log)
        .into_iter()
        .filter(|e| e["method"] == "thread/realtime/start")
        .collect();
    assert_eq!(starts.len(), 2);
    assert!(starts[1]["params"].get("initialItems").is_none());
}

#[tokio::test]
async fn initial_items_are_sent_only_on_the_protocol_that_accepts_them() {
    for (version, expected) in [("v3", true), ("v2", false)] {
        let tmp = TempDir::new().unwrap();
        let log = tmp.path().join("codex.jsonl");
        let fake = tmp.path().join("fake_codex.py");
        FakeCodex::websocket().write(&fake, &log);

        let mut cfg = ws_cfg(&tmp, &fake);
        cfg.protocol_version = version.into();
        let state = build_gateway(&tmp, cfg, 0);
        let mut session = start(&state, CodexLiveTiming::default());
        session.wait_ready().await;
        session.join.abort();

        let sent = read_log(&log)
            .iter()
            .find(|e| e["method"] == "thread/realtime/start")
            .map(|e| e["params"].get("initialItems").is_some());
        assert_eq!(sent, Some(expected), "{version}");
    }
}

#[tokio::test]
async fn unreadable_rate_limits_fail_closed() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let mut codex = FakeCodex::websocket();
    codex.rate = r#"        emit({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "rate limits temporarily unavailable"}})"#.into();
    codex.write(&fake, &log);

    let state = build_gateway(&tmp, ws_cfg(&tmp, &fake), 0);
    let session = start(&state, CodexLiveTiming::default());
    let exit = session.finish(Duration::from_secs(8)).await;
    assert_eq!(fallback_reason(&exit), "codex_rate_limits_unavailable");
    assert!(
        read_log(&log).iter().all(|e| e["method"] != "thread/start"),
        "no thread may be started while the quota is unknown"
    );
}

#[tokio::test]
async fn rate_limit_refresh_honours_poll_interval() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    FakeCodex::websocket().write(&fake, &log);

    let cfg = CodexLiveConfig {
        rate_limit_poll_seconds: 60,
        ..ws_cfg(&tmp, &fake)
    };
    let state = build_gateway(&tmp, cfg.clone(), 0);
    let spawns = || read_log(&log).iter().filter(|e| e["spawn"] == true).count();

    let first = refresh_codex_rate_limits_if_stale(&cfg, &state.voice_meter)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.secondary_used_pct, Some(20));
    assert_eq!(spawns(), 1);

    // Younger than rate_limit_poll_seconds: served from cache, no new app-server.
    refresh_codex_rate_limits_if_stale(&cfg, &state.voice_meter)
        .await
        .unwrap();
    assert_eq!(spawns(), 1);

    // Older than the poll interval: refreshed.
    state
        .voice_meter
        .update_codex_rate_limits(CodexRateLimitSnapshot {
            fetched_at_epoch_secs: Some(chrono::Utc::now().timestamp() - 61),
            secondary_used_pct: Some(20),
            ..CodexRateLimitSnapshot::default()
        });
    refresh_codex_rate_limits_if_stale(&cfg, &state.voice_meter)
        .await
        .unwrap();
    assert_eq!(spawns(), 2);

    // A failing refresh surfaces as an error (callers fail closed) instead of a silent skip.
    let broken = tmp.path().join("broken.py");
    write_executable(&broken, "#!/usr/bin/env python3\nimport sys\nsys.exit(1)\n");
    let bad_cfg = CodexLiveConfig {
        codex_bin: broken.to_string_lossy().into_owned(),
        rate_limit_poll_seconds: 1,
        ..cfg
    };
    state
        .voice_meter
        .update_codex_rate_limits(CodexRateLimitSnapshot {
            fetched_at_epoch_secs: Some(0),
            ..CodexRateLimitSnapshot::default()
        });
    assert!(
        refresh_codex_rate_limits_if_stale(&bad_cfg, &state.voice_meter)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn weekly_quota_is_enforced_when_rate_limits_update_mid_session() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let mut codex = FakeCodex::websocket();
    // The update carries only the secondary window (no ordinaryUsageAllowed).
    codex.after_start = r#"        time.sleep(0.3)
        emit({"jsonrpc": "2.0", "method": "account/rateLimits/updated", "params": {"rateLimits": {"secondary": {"usedPercent": 91}}}})"#.into();
    codex.write(&fake, &log);

    let state = build_gateway(&tmp, ws_cfg(&tmp, &fake), 0);
    let mut session = start(&state, CodexLiveTiming::default());
    session.wait_ready().await;
    let exit = session.finish(Duration::from_secs(8)).await;
    assert_eq!(fallback_reason(&exit), "codex_weekly_quota_guard");
    let cached = state.voice_meter.cached_codex_rate_limits().unwrap();
    assert_eq!(cached.secondary_used_pct, Some(91));
    assert_eq!(
        cached.ordinary_usage_allowed,
        Some(true),
        "omitted ordinaryUsageAllowed keeps the last known value"
    );
}

#[tokio::test]
async fn wallclock_tick_enforces_5h_cap_and_usage_is_persisted_incrementally() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    FakeCodex::websocket().write(&fake, &log);

    // 0.012 min = 720 ms of voice; the fake never reports session.usage.updated.
    let cfg = CodexLiveConfig {
        max_5h_voice_minutes: 0.012,
        ..ws_cfg(&tmp, &fake)
    };
    let state = build_gateway(&tmp, cfg, 0);
    let mut session = start(&state, fast_timing());
    session.wait_ready().await;
    let started = Instant::now();
    let exit = session.finish(Duration::from_secs(8)).await;
    assert_eq!(fallback_reason(&exit), "codex_5h_voice_limit_reached");
    assert!(started.elapsed() < Duration::from_secs(4), "cut off late");

    let conn = rusqlite::Connection::open(&state.config.server.state_db).unwrap();
    let rows: i64 = conn
        .query_row("SELECT COUNT(*) FROM codex_voice_usage", [], |r| r.get(0))
        .unwrap();
    assert!(
        rows >= 2,
        "usage must be written during the session and on exit, got {rows} row(s)"
    );
    let usage = state.voice_meter.codex_voice_usage().unwrap();
    assert!(usage.rolling_5h_minutes >= 0.012, "{usage:?}");
    assert!(
        usage.rolling_5h_minutes < 0.1,
        "no double counting: {usage:?}"
    );
}

#[tokio::test]
async fn speaking_state_is_emitted_once_per_bot_turn_not_per_chunk() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let mut codex = FakeCodex::websocket();
    codex.after_start = r#"        time.sleep(0.2)
        for _ in range(4):
            emit({"jsonrpc": "2.0", "method": "thread/realtime/outputAudio/delta", "params": {"threadId": "thr_g", "audio": {"data": "ABAAIAAw", "sampleRate": 24000}}})"#.into();
    codex.write(&fake, &log);

    let state = build_gateway(&tmp, ws_cfg(&tmp, &fake), 0);
    let mut session = start(&state, CodexLiveTiming::default());

    let mut chunks = 0;
    let mut speaking = 0;
    let deadline = Instant::now() + Duration::from_secs(5);
    while chunks < 4 && Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_millis(500), session.server_rx.recv()).await {
            Ok(Some(LiveServerEvent::AudioChunk(_))) => chunks += 1,
            Ok(Some(LiveServerEvent::State { state: "speaking" })) => speaking += 1,
            _ => {}
        }
    }
    assert_eq!(chunks, 4);
    assert_eq!(
        speaking, 1,
        "speaking must be emitted on the transition only"
    );

    // After a barge-in the next chunk is a new transition.
    session
        .client_tx
        .send(LiveClientEvent::BargeIn)
        .await
        .unwrap();
    session
        .client_tx
        .send(LiveClientEvent::Close)
        .await
        .unwrap();
    let _ = session.finish(Duration::from_secs(5)).await;
}

#[tokio::test]
async fn server_initiated_requests_are_rejected_and_never_resolve_our_pending_ids() {
    let tmp = TempDir::new().unwrap();
    let log = tmp.path().join("codex.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let mut codex = FakeCodex::websocket();
    // A server request that reuses the id of our pending rateLimits/read, arriving BEFORE the real
    // reply (which reports 88% weekly usage).
    codex.rate = r#"        emit({"jsonrpc": "2.0", "id": rid, "method": "item/commandExecution/requestApproval", "params": {"command": "rm -rf /"}})
        # Take the answer first: the quota guard kills this process as soon as it sees the 88%.
        log({"client_response": json.loads(sys.stdin.readline())})
        emit({"jsonrpc": "2.0", "id": rid, "result": {"ordinaryUsageAllowed": True, "rateLimits": {"secondary": {"usedPercent": 88}}}})"#.into();
    codex.write(&fake, &log);

    let state = build_gateway(&tmp, ws_cfg(&tmp, &fake), 0);
    let session = start(&state, CodexLiveTiming::default());
    let exit = session.finish(Duration::from_secs(8)).await;
    assert_eq!(
        fallback_reason(&exit),
        "codex_weekly_quota_guard",
        "the real response (88%) must win over the colliding server request"
    );

    let entries = read_log(&log);
    let rejection = entries
        .iter()
        .find_map(|e| e.get("client_response"))
        .expect("server request must be answered");
    assert_eq!(rejection["error"]["code"], -32601);
    assert!(
        rejection.get("result").is_none(),
        "must never approve anything"
    );
}

#[tokio::test]
async fn result_of_a_task_cancelled_by_barge_in_is_dropped() {
    let tmp = TempDir::new().unwrap();
    let codex_log = tmp.path().join("codex.jsonl");
    let helper_log = tmp.path().join("helper.jsonl");
    let fake = tmp.path().join("fake_codex.py");
    let helper = tmp.path().join("fake_helper.py");
    FakeCodex::webrtc().write(&fake, &codex_log);
    write_executable(
        &helper,
        &format!(
            r#"#!/usr/bin/env python3
import json, sys
LOG = {log:?}
def log(o):
    with open(LOG, "a") as f:
        f.write(json.dumps(o) + "\n")
def emit(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
def deleg(item_id, text):
    emit({{"type": "oai_event", "event": {{"type": "delegation.created", "item": {{"id": item_id, "type": "delegation", "content": [{{"type": "input_text", "text": text}}]}}}}}})
emit({{"type": "offer", "sdp": "v=0\r\ns=offer\r\n"}})
sent_b = False
for line in sys.stdin:
    cmd = json.loads(line)
    log(cmd)
    t = cmd.get("type")
    if t == "answer":
        emit({{"type": "ready"}})
        deleg("item_A", "Check my schedule for tomorrow")
    elif t == "audio_in" and not sent_b:
        sent_b = True
        deleg("item_B", "Summarize my unread notes from today")
    elif t == "close":
        break
"#,
            log = helper_log.to_string_lossy()
        ),
    );

    let cfg = CodexLiveConfig {
        transport: CodexTransport::WebRtc,
        webrtc_helper: Some(helper),
        webrtc_python_bin: Some("python3".into()),
        ..ws_cfg(&tmp, &fake)
    };
    // Slow adapter: task A is still running when the user barges in.
    let state = build_gateway(&tmp, cfg, 700);
    let mut session = start(&state, CodexLiveTiming::default());
    session.wait_ready().await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    session
        .client_tx
        .send(LiveClientEvent::BargeIn)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    session
        .client_tx
        .send(LiveClientEvent::AudioChunk(vec![0u8; 320]))
        .await
        .unwrap();

    let delivered = |item: &str| {
        read_log(&helper_log).iter().any(|e| {
            e["type"] == "oai_send"
                && e["event"]["type"] == "delegation.context.append"
                && e["event"]["delegation_item_id"] == item
        })
    };
    let deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < deadline && !delivered("item_B") {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        delivered("item_B"),
        "the new delegation must still be answered"
    );
    assert!(
        !delivered("item_A"),
        "the barged-in task's late result must not be spoken"
    );

    session
        .client_tx
        .send(LiveClientEvent::Close)
        .await
        .unwrap();
    let _ = session.finish(Duration::from_secs(5)).await;
}

#[tokio::test]
async fn silence_on_the_webrtc_track_is_not_speech() {
    let tmp = TempDir::new().unwrap();
    let fake = tmp.path().join("fake_codex.py");
    let helper = tmp.path().join("fake_helper.py");
    FakeCodex::webrtc().write(&fake, &tmp.path().join("codex.jsonl"));
    // Like the real track: audio nonstop, mostly zeros, with two short spoken parts.
    write_executable(
        &helper,
        r#"#!/usr/bin/env python3
import base64, json, struct, sys, time
def emit(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
def play(peak, frames):
    data = base64.b64encode(struct.pack("<480h", *([0, peak] * 240))).decode()
    for _ in range(frames):
        emit({"type": "audio_out", "data": data})
        time.sleep(0.02)
def turn_done():
    emit({"type": "oai_event", "event": {"type": "turn.done", "turn": {"id": "t", "role": "assistant", "transcript": "ok"}}})
emit({"type": "offer", "sdp": "v=0\r\ns=offer\r\n"})
for line in sys.stdin:
    t = json.loads(line).get("type")
    if t == "answer":
        emit({"type": "ready"})
        play(0, 10)
        play(8000, 5)
        play(1, 5)  # a pause between words
        play(8000, 5)
        play(1, 50)
        turn_done()
        emit({"type": "oai_event", "event": {"type": "delegation.created", "item": {"id": "a", "type": "delegation", "content": [{"type": "input_text", "text": "Check my schedule for tomorrow"}]}}})
        play(8000, 5)
        turn_done()  # reported while the last words are still playing
        play(1, 50)
    elif t == "close":
        break
"#,
    );
    let cfg = CodexLiveConfig {
        transport: CodexTransport::WebRtc,
        webrtc_helper: Some(helper),
        webrtc_python_bin: Some("python3".into()),
        ..ws_cfg(&tmp, &fake)
    };
    let state = build_gateway(&tmp, cfg, 5_000);
    let mut session = start(&state, CodexLiveTiming::default());
    session.wait_ready().await;

    let mut states = vec![];
    let mut audio_before_speech = 0;
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline
        && let Ok(Some(ev)) =
            tokio::time::timeout(Duration::from_millis(1_500), session.server_rx.recv()).await
    {
        match ev {
            LiveServerEvent::State { state } => states.push(state),
            LiveServerEvent::AudioChunk(_) if states == ["listening"] => audio_before_speech += 1,
            _ => {}
        }
    }
    states.dedup();
    assert_eq!(
        states,
        [
            "listening",
            "speaking",
            "listening",
            "processing",
            "speaking",
            "processing"
        ]
    );
    assert_eq!(audio_before_speech, 0, "idle silence must not be played");

    session
        .client_tx
        .send(LiveClientEvent::Close)
        .await
        .unwrap();
    let _ = session.finish(Duration::from_secs(5)).await;
}

#[tokio::test]
async fn an_utterance_reported_twice_over_webrtc_is_recorded_once() {
    let tmp = TempDir::new().unwrap();
    let fake = tmp.path().join("fake_codex.py");
    let helper = tmp.path().join("fake_helper.py");
    // The app-server and the data channel both report the whole conversation.
    let after_start = r#"        for role, text in (("user", "capital da Austrália?"), ("assistant", "Canberra."), ("user", "obrigado")):
            emit({"jsonrpc": "2.0", "method": "thread/realtime/transcript/done", "params": {"threadId": "thr_g", "role": role, "text": text}})"#;
    FakeCodex {
        after_start: after_start.into(),
        ..FakeCodex::webrtc()
    }
    .write(&fake, &tmp.path().join("codex.jsonl"));
    write_executable(
        &helper,
        r#"#!/usr/bin/env python3
import json, sys
def emit(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
emit({"type": "offer", "sdp": "v=0\r\ns=offer\r\n"})
for line in sys.stdin:
    t = json.loads(line).get("type")
    if t == "answer":
        emit({"type": "ready"})
        for role, text in (("user", "capital da Austrália?"), ("assistant", "Canberra."), ("user", "obrigado")):
            emit({"type": "oai_event", "event": {"type": "turn.done", "turn": {"id": "t", "role": role, "transcript": text}}})
    elif t == "close":
        break
"#,
    );
    let cfg = CodexLiveConfig {
        transport: CodexTransport::WebRtc,
        webrtc_helper: Some(helper),
        webrtc_python_bin: Some("python3".into()),
        ..ws_cfg(&tmp, &fake)
    };
    let state = build_gateway(&tmp, cfg, 5_000);
    let mut session = start(&state, CodexLiveTiming::default());
    session.wait_ready().await;

    let mut heard = vec![];
    while let Ok(Some(ev)) =
        tokio::time::timeout(Duration::from_millis(1_500), session.server_rx.recv()).await
    {
        if let LiveServerEvent::Transcript { text, .. } = ev {
            heard.push(text);
        }
    }
    assert_eq!(heard, ["capital da Austrália?", "Canberra.", "obrigado"]);

    session
        .client_tx
        .send(LiveClientEvent::Close)
        .await
        .unwrap();
    let _ = session.finish(Duration::from_secs(5)).await;
}
