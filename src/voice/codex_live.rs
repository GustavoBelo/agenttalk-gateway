//! Codex GPT-Live (`gpt-live-1-codex`) broker over `codex app-server` stdio JSON-RPC.
//!
//! Uses a dedicated `CODEX_HOME` (never colliding with Hermes's auth) and strips API keys from
//! the child process environment so the user's ChatGPT/Codex subscription is used.
//!
//! Phase 0 empirical validation against `codex-cli 0.177.4` confirmed that `transport: "websocket"`
//! requires API key auth, while `transport: "webrtc"` works with ChatGPT subscription auth.
//! Both transports are supported; `webrtc` (default) terminates media via an isolated helper
//! process while keeping pure PCM16LE over WebSocket to `agenttalk-voice`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use chrono::Utc;
use regex::Regex;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::config::{CodexLiveConfig, CodexTransport, TokenPrincipal, VoiceEngineId};
use crate::server::GatewayState;
use crate::voice::delegation::{
    TranscriptRingBuffer, build_voice_system_prompt, execute_delegation, is_junk_delegation,
    is_portuguese,
};
use crate::voice::meter::{CodexRateLimitSnapshot, VoiceMeter};
use crate::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent, resample_pcm16_24k_to_16k};

/// Neutralizes phantom Codex thread tool work (verified: 0 tool calls on user's weekly quota).
const AGENT_INSTR_SKIP_PT: &str = "\
Você está conectado a uma sessão de voz ao vivo, mas é o CLIENTE (o gateway) quem executa as \
solicitações dessa sessão. Se receber uma mensagem <realtime_delegation>, NÃO execute nada, NÃO \
use ferramentas e NÃO leia arquivos: responda apenas com a palavra: skip";

const AGENT_INSTR_SKIP_EN: &str = "\
You are connected to a live voice session, but the CLIENT (the gateway) executes requests from \
that session. If you receive a <realtime_delegation> message, do NOT execute anything, do NOT \
use tools, and do NOT read files: reply with only the word: skip";

const QUEUED_DELEGATION_TTL: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
pub struct CodexLiveParams {
    pub session_id: String,
    pub language: String,
    pub output_sample_rate: u32,
    pub voice_name: String,
    pub display_name: String,
    pub persona: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexQuotaDecision {
    Allowed,
    Blocked { reason: String, cooldown_secs: u64 },
}

/// Evaluates both the local 5-hour rolling voice cap and the cached ChatGPT weekly quota guard.
pub fn evaluate_codex_quota(
    cfg: &CodexLiveConfig,
    meter: &VoiceMeter,
    extra_minutes: f64,
) -> CodexQuotaDecision {
    if !cfg.enabled {
        return CodexQuotaDecision::Blocked {
            reason: "codex_live_disabled".into(),
            cooldown_secs: 600,
        };
    }

    if let Ok(usage) = meter.codex_voice_usage()
        && usage.rolling_5h_minutes + extra_minutes >= cfg.max_5h_voice_minutes
    {
        return CodexQuotaDecision::Blocked {
            reason: "codex_5h_voice_limit_reached".into(),
            cooldown_secs: 600,
        };
    }

    if let Some(rl) = meter.cached_codex_rate_limits() {
        if rl.ordinary_usage_allowed == Some(false) {
            return CodexQuotaDecision::Blocked {
                reason: "codex_usage_disallowed".into(),
                cooldown_secs: 600,
            };
        }
        if let Some(weekly_pct) = rl.secondary_used_pct
            && weekly_pct >= cfg.max_weekly_quota_pct
        {
            return CodexQuotaDecision::Blocked {
                reason: "codex_weekly_quota_guard".into(),
                cooldown_secs: 600,
            };
        }
    }

    CodexQuotaDecision::Allowed
}

/// Extracts the unknown field name from serde-style JSON-RPC errors (e.g. ``unknown field `foo` ``).
pub fn parse_rejected_field_name(message: &str) -> Option<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r#"(?i)unknown\s+field\s*[:=]?\s*[`'"]?([A-Za-z_][A-Za-z0-9_.\-]*)"#)
            .expect("valid regex")
    });
    re.captures(message)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}

/// Optional `thread/realtime/start` fields that may be safely dropped if an older/newer
/// `codex app-server` rejects them as unknown. `clientManagedHandoffs` is intentionally NOT here.
fn droppable_fields_for(normalized_field: &str) -> Option<&'static [&'static str]> {
    match normalized_field {
        "delegationackfiller" => Some(&["delegationAckFiller"]),
        "includestartupcontext" => Some(&["includeStartupContext"]),
        "initialitems" => Some(&["initialItems"]),
        "voice" => Some(&["voice"]),
        "realtimestartinstructions" | "prompt" => Some(&["realtimeStartInstructions", "prompt"]),
        _ => None,
    }
}

pub fn parse_rate_limits_response(val: &Value) -> CodexRateLimitSnapshot {
    let rl = val.get("rateLimits").unwrap_or(&Value::Null);
    let primary = rl.get("primary");
    let secondary = rl.get("secondary");

    CodexRateLimitSnapshot {
        plan_type: rl
            .get("planType")
            .and_then(Value::as_str)
            .map(str::to_string),
        ordinary_usage_allowed: val.get("ordinaryUsageAllowed").and_then(Value::as_bool),
        primary_used_pct: primary
            .and_then(|p| p.get("usedPercent"))
            .and_then(Value::as_u64)
            .map(|v| v as u32),
        primary_resets_at: primary
            .and_then(|p| p.get("resetsAt"))
            .and_then(Value::as_i64),
        secondary_used_pct: secondary
            .and_then(|s| s.get("usedPercent"))
            .and_then(Value::as_u64)
            .map(|v| v as u32),
        secondary_resets_at: secondary
            .and_then(|s| s.get("resetsAt"))
            .and_then(Value::as_i64),
        fetched_at_epoch_secs: Some(Utc::now().timestamp()),
    }
}

type PendingRpcMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

struct CodexAppServer {
    child: Child,
    stdin: Arc<AsyncMutex<ChildStdin>>,
    pending: PendingRpcMap,
    seq: AtomicU64,
    notifs_rx: mpsc::Receiver<Value>,
}

impl CodexAppServer {
    async fn spawn(cfg: &CodexLiveConfig) -> Result<Self, String> {
        let mut cmd = Command::new(&cfg.codex_bin);
        cmd.args([
            "app-server",
            "--listen",
            "stdio://",
            "-c",
            "model_provider=openai",
            "-c",
            "suppress_unstable_features_warning=true",
        ]);
        // Strip API keys so codex app-server strictly uses the ChatGPT subscription auth.
        cmd.env_remove("OPENAI_API_KEY");
        cmd.env_remove("CODEX_API_KEY");
        if let Some(ref home) = cfg.codex_home {
            cmd.env("CODEX_HOME", home);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn codex app-server '{}': {e}", cfg.codex_bin))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "codex app-server stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "codex app-server stdout unavailable".to_string())?;

        let pending: PendingRpcMap = Arc::new(Mutex::new(HashMap::new()));
        let pending_reader = Arc::clone(&pending);
        let (notifs_tx, notifs_rx) = mpsc::channel::<Value>(256);

        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if let Some(id) = val.get("id").and_then(Value::as_u64) {
                    let tx = pending_reader.lock().expect("pending lock").remove(&id);
                    if let Some(tx) = tx {
                        if let Some(err) = val.get("error") {
                            let msg = err
                                .get("message")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(|| err.to_string());
                            let _ = tx.send(Err(msg));
                        } else {
                            let _ = tx.send(Ok(val.get("result").cloned().unwrap_or(Value::Null)));
                        }
                    }
                } else if val.get("method").is_some() && notifs_tx.send(val).await.is_err() {
                    break;
                }
            }
        });

        let server = Self {
            child,
            stdin: Arc::new(AsyncMutex::new(stdin)),
            pending,
            seq: AtomicU64::new(0),
            notifs_rx,
        };

        server
            .request(
                "initialize",
                json!({
                    "clientInfo": { "name": "agenttalk-gateway", "version": crate::VERSION },
                    "capabilities": { "experimentalApi": true }
                }),
                Duration::from_secs(20),
            )
            .await?;

        Ok(server)
    }

    async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let id = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let (tx, rx) = oneshot::channel();
        self.pending.lock().expect("pending lock").insert(id, tx);

        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
        line.push('\n');

        {
            let mut stdin = self.stdin.lock().await;
            stdin
                .write_all(line.as_bytes())
                .await
                .map_err(|e| format!("codex stdin write failed: {e}"))?;
            stdin
                .flush()
                .await
                .map_err(|e| format!("codex stdin flush failed: {e}"))?;
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(format!(
                "codex app-server closed before replying to {method}"
            )),
            Err(_) => {
                self.pending.lock().expect("pending lock").remove(&id);
                Err(format!("codex app-server timed out on {method}"))
            }
        }
    }

    async fn refresh_rate_limits(
        &self,
        meter: &VoiceMeter,
    ) -> Result<CodexRateLimitSnapshot, String> {
        let res = self
            .request(
                "account/rateLimits/read",
                json!({}),
                Duration::from_secs(10),
            )
            .await?;
        let snap = parse_rate_limits_response(&res);
        meter.update_codex_rate_limits(snap.clone());
        Ok(snap)
    }

    async fn start_thread(&self, cfg: &CodexLiveConfig) -> Result<String, String> {
        let mut body = json!({
            "cwd": "/tmp",
            "modelProvider": "openai"
        });
        if let Some(ref model) = cfg.agent_model
            && !model.is_empty()
        {
            body["model"] = json!(model);
        }
        let res = self
            .request("thread/start", body, Duration::from_secs(20))
            .await?;
        res.get("thread")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "codex thread/start returned no thread.id".to_string())
    }

    async fn start_realtime_defensive(
        &self,
        cfg: &CodexLiveConfig,
        mut params: Value,
    ) -> Result<String, (String, u64)> {
        let mut retried_thread = false;
        let mut retried_already = false;

        loop {
            match self
                .request(
                    "thread/realtime/start",
                    params.clone(),
                    Duration::from_secs(25),
                )
                .await
            {
                Ok(_) => {
                    return Ok(params["threadId"].as_str().unwrap_or("").to_string());
                }
                Err(err) => {
                    let low = err.to_ascii_lowercase();
                    if low.contains("unknown field") {
                        let rejected = parse_rejected_field_name(&err).unwrap_or_default();
                        let norm: String = rejected
                            .chars()
                            .filter(|c| *c != '_')
                            .flat_map(|c| c.to_lowercase())
                            .collect();
                        if norm == "clientmanagedhandoffs" {
                            return Err(("codex_handoff_unsupported".into(), 900));
                        }
                        if let Some(group) = droppable_fields_for(&norm) {
                            let mut removed = false;
                            if let Some(obj) = params.as_object_mut() {
                                for key in group {
                                    if obj.remove(*key).is_some() {
                                        removed = true;
                                    }
                                }
                            }
                            if removed {
                                continue;
                            }
                        }
                        return Err((format!("codex_schema_rejected_{rejected}"), 600));
                    }

                    if low.contains("usage limit") || low.contains("hit your usage") {
                        return Err(("codex_usage_limit_reached".into(), 900));
                    }
                    if low.contains("requires api key") {
                        return Err(("codex_transport_requires_api_key".into(), 600));
                    }
                    if !retried_thread
                        && low.contains("thread")
                        && (low.contains("not found")
                            || low.contains("no such")
                            || low.contains("not loaded"))
                    {
                        retried_thread = true;
                        let new_tid = self
                            .start_thread(cfg)
                            .await
                            .map_err(|_| ("codex_thread_recreate_failed".into(), 120))?;
                        params["threadId"] = json!(new_tid);
                        continue;
                    }
                    if !retried_already && low.contains("already") {
                        retried_already = true;
                        let tid = params["threadId"].as_str().unwrap_or("").to_string();
                        let _ = self
                            .request(
                                "thread/realtime/stop",
                                json!({ "threadId": tid }),
                                Duration::from_secs(5),
                            )
                            .await;
                        continue;
                    }
                    return Err(("codex_realtime_start_failed".into(), 120));
                }
            }
        }
    }

    async fn shutdown(&mut self, thread_id: Option<&str>) {
        if let Some(tid) = thread_id.filter(|s| !s.is_empty()) {
            let _ = self
                .request(
                    "thread/realtime/stop",
                    json!({ "threadId": tid }),
                    Duration::from_secs(5),
                )
                .await;
        }
        let _ = self.child.kill().await;
    }
}

/// Probes `account/rateLimits/read` if the cached snapshot is missing or older than `rate_limit_poll_seconds`.
pub async fn refresh_codex_rate_limits_if_stale(
    cfg: &CodexLiveConfig,
    meter: &VoiceMeter,
) -> Result<Option<CodexRateLimitSnapshot>, String> {
    if !cfg.enabled {
        return Ok(None);
    }
    let now_secs = Utc::now().timestamp();
    if let Some(cached) = meter.cached_codex_rate_limits()
        && let Some(fetched) = cached.fetched_at_epoch_secs
        && now_secs - fetched < cfg.rate_limit_poll_seconds as i64
    {
        return Ok(Some(cached));
    }
    let mut server = CodexAppServer::spawn(cfg).await?;
    let res = server.refresh_rate_limits(meter).await;
    server.shutdown(None).await;
    res.map(Some)
}

struct WebRtcHelperProcess {
    child: Child,
    stdin: ChildStdin,
    events_rx: mpsc::Receiver<Value>,
}

impl WebRtcHelperProcess {
    async fn spawn(cfg: &CodexLiveConfig) -> Result<(Self, String), String> {
        let helper_path = cfg
            .webrtc_helper
            .clone()
            .unwrap_or_else(|| PathBuf::from("scripts/codex-webrtc-bridge.py"));

        let mut cmd = if let Some(ref py) = cfg.webrtc_python_bin {
            let mut c = Command::new(py);
            if py.ends_with("uv") {
                c.arg("run");
            }
            c.arg(&helper_path);
            c
        } else if helper_path.extension().and_then(|e| e.to_str()) == Some("py") {
            let mut c = Command::new("python3");
            c.arg(&helper_path);
            c
        } else {
            Command::new(&helper_path)
        };

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "failed to spawn webrtc helper '{}': {e}",
                helper_path.display()
            )
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "webrtc helper stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "webrtc helper stdout unavailable".to_string())?;

        let (events_tx, mut events_rx) = mpsc::channel::<Value>(256);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(trimmed)
                    && events_tx.send(val).await.is_err()
                {
                    break;
                }
            }
        });

        // Wait for initial SDP offer from helper
        let offer_sdp = tokio::time::timeout(Duration::from_secs(15), async {
            while let Some(ev) = events_rx.recv().await {
                match ev.get("type").and_then(Value::as_str).unwrap_or("") {
                    "offer" => {
                        if let Some(sdp) = ev.get("sdp").and_then(Value::as_str)
                            && !sdp.is_empty()
                        {
                            return Ok(sdp.to_string());
                        }
                    }
                    "error" => {
                        let msg = ev
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("webrtc helper error");
                        return Err(msg.to_string());
                    }
                    _ => {}
                }
            }
            Err("webrtc helper closed before emitting SDP offer".to_string())
        })
        .await
        .map_err(|_| "timed out waiting for webrtc helper SDP offer".to_string())??;

        Ok((
            Self {
                child,
                stdin,
                events_rx,
            },
            offer_sdp,
        ))
    }

    async fn send_json(&mut self, val: Value) -> Result<(), String> {
        let mut line = serde_json::to_string(&val).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("webrtc helper write failed: {e}"))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| format!("webrtc helper flush failed: {e}"))
    }

    async fn close(&mut self) {
        let _ = self.send_json(json!({ "type": "close" })).await;
        let _ = self.child.kill().await;
    }
}

struct DelegationDone {
    item_id: String,
    response_text: String,
    via_oai_dc: bool,
}

struct QueuedDelegation {
    item_id: String,
    request_text: String,
    via_oai_dc: bool,
    queued_at: Instant,
}

/// Runs a `gpt-live-subscription` session via `codex app-server` (WebRTC bridge default or WebSocket).
/// Persists audio/wall duration into `codex_voice_usage` on exit.
pub async fn run_codex_live_session(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    params: CodexLiveParams,
    client_rx: &mut mpsc::Receiver<LiveClientEvent>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    transcript_buf: Arc<Mutex<TranscriptRingBuffer>>,
) -> EngineExitReason {
    let codex_cfg = state.config.voice.codex_live.clone();
    if let CodexQuotaDecision::Blocked {
        reason,
        cooldown_secs,
    } = evaluate_codex_quota(&codex_cfg, &state.voice_meter, 0.0)
    {
        return EngineExitReason::Fallback {
            reason,
            cooldown_secs,
        };
    }

    let mut server = match CodexAppServer::spawn(&codex_cfg).await {
        Ok(s) => s,
        Err(_) => {
            return EngineExitReason::Fallback {
                reason: "codex_spawn_failed".into(),
                cooldown_secs: 120,
            };
        }
    };

    // Refresh rate limits before opening a voice session so shared weekly quota is protected.
    if server.refresh_rate_limits(&state.voice_meter).await.is_ok()
        && let CodexQuotaDecision::Blocked {
            reason,
            cooldown_secs,
        } = evaluate_codex_quota(&codex_cfg, &state.voice_meter, 0.0)
    {
        server.shutdown(None).await;
        return EngineExitReason::Fallback {
            reason,
            cooldown_secs,
        };
    }

    // Best-effort voice selection (codex-cli >= 0.177 uses account/voiceSettings/write).
    if !params.voice_name.is_empty() {
        let _ = server
            .request(
                "account/voiceSettings/write",
                json!({ "voice": params.voice_name }),
                Duration::from_secs(5),
            )
            .await;
    }

    let thread_id = match server.start_thread(&codex_cfg).await {
        Ok(tid) => tid,
        Err(_) => {
            server.shutdown(None).await;
            return EngineExitReason::Fallback {
                reason: "codex_thread_start_failed".into(),
                cooldown_secs: 120,
            };
        }
    };

    let mut webrtc_helper = if codex_cfg.transport == CodexTransport::WebRtc {
        match WebRtcHelperProcess::spawn(&codex_cfg).await {
            Ok((h, sdp)) => Some((h, sdp)),
            Err(_) => {
                server.shutdown(None).await;
                return EngineExitReason::Fallback {
                    reason: "codex_webrtc_helper_failed".into(),
                    cooldown_secs: 120,
                };
            }
        }
    } else {
        None
    };

    let transport_json = match &webrtc_helper {
        Some((_, offer_sdp)) => json!({ "type": "webrtc", "sdp": offer_sdp }),
        None => json!({ "type": "websocket" }),
    };

    let system_prompt = build_voice_system_prompt(
        &params.display_name,
        &params.language,
        params.persona.as_deref(),
    );
    let skip_instr = if is_portuguese(&params.language) {
        AGENT_INSTR_SKIP_PT
    } else {
        AGENT_INSTR_SKIP_EN
    };

    let mut start_params = json!({
        "threadId": thread_id,
        "transport": transport_json,
        "outputModality": "audio",
        "version": codex_cfg.protocol_version,
        "prompt": system_prompt,
        "realtimeStartInstructions": skip_instr,
        "clientManagedHandoffs": true,
        "delegationAckFiller": codex_cfg.delegation_ack_filler,
        "includeStartupContext": false,
    });

    let initial_items = transcript_buf
        .lock()
        .expect("transcript buf")
        .to_codex_initial_items();
    if !initial_items.is_empty() {
        start_params["initialItems"] = json!(initial_items);
    }

    let active_thread_id = match server
        .start_realtime_defensive(&codex_cfg, start_params)
        .await
    {
        Ok(tid) => tid,
        Err((reason, cooldown_secs)) => {
            if let Some((ref mut h, _)) = webrtc_helper {
                h.close().await;
            }
            server.shutdown(Some(&thread_id)).await;
            return EngineExitReason::Fallback {
                reason,
                cooldown_secs,
            };
        }
    };

    let mut helper_opt = webrtc_helper.map(|(h, _)| h);

    // Wait for SDP answer (WebRTC) or thread/realtime/started (WebSocket).
    let startup_result = tokio::time::timeout(Duration::from_secs(25), async {
        let mut got_started = false;
        let mut got_sdp = helper_opt.is_none();
        while let Some(notif) = server.notifs_rx.recv().await {
            let method = notif.get("method").and_then(Value::as_str).unwrap_or("");
            let p = notif.get("params").unwrap_or(&Value::Null);
            match method {
                "thread/realtime/started" => {
                    got_started = true;
                }
                "thread/realtime/sdp" => {
                    if let Some(sdp) = p.get("sdp").and_then(Value::as_str)
                        && let Some(ref mut h) = helper_opt
                    {
                        h.send_json(json!({ "type": "answer", "sdp": sdp }))
                            .await
                            .map_err(|e| (e, 120u64))?;
                        got_sdp = true;
                    }
                }
                "thread/realtime/error" => {
                    let msg = p
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("codex realtime error");
                    return Err(classify_codex_error(msg));
                }
                _ => {}
            }
            if got_started && got_sdp {
                return Ok(());
            }
        }
        Err(("codex_app_server_closed".into(), 120))
    })
    .await;

    match startup_result {
        Ok(Ok(())) => {}
        Ok(Err((reason, cooldown_secs))) => {
            if let Some(ref mut h) = helper_opt {
                h.close().await;
            }
            server.shutdown(Some(&active_thread_id)).await;
            return EngineExitReason::Fallback {
                reason,
                cooldown_secs,
            };
        }
        Err(_) => {
            if let Some(ref mut h) = helper_opt {
                h.close().await;
            }
            server.shutdown(Some(&active_thread_id)).await;
            return EngineExitReason::Fallback {
                reason: "codex_startup_timeout".into(),
                cooldown_secs: 120,
            };
        }
    }

    let _ = server_tx
        .send(LiveServerEvent::Ready {
            engine: VoiceEngineId::GptLiveSubscription,
            backend: None,
            output_sample_rate: params.output_sample_rate,
            gemini_credit_remaining_usd: None,
            gemini_credit_cap_usd: None,
            gemini_credit_status: None,
        })
        .await;
    let _ = server_tx
        .send(LiveServerEvent::State { state: "listening" })
        .await;

    let session_started = Instant::now();
    let mut audio_duration_ms: u64 = 0;
    let mut current_bot_turn_id = String::new();
    let mut active_deleg_cancel: Option<CancellationToken> = None;
    let mut queued_deleg: Option<QueuedDelegation> = None;
    let (deleg_tx, mut deleg_rx) = mpsc::channel::<DelegationDone>(8);

    let exit_reason = loop {
        tokio::select! {
            maybe_client = client_rx.recv() => {
                match maybe_client {
                    None | Some(LiveClientEvent::Close) => {
                        break EngineExitReason::ClientClosed;
                    }
                    Some(LiveClientEvent::Ping) => {
                        let _ = server_tx.send(LiveServerEvent::Pong).await;
                    }
                    Some(LiveClientEvent::SwitchEngine { engine }) => {
                        break EngineExitReason::SwitchRequested { target: engine };
                    }
                    Some(LiveClientEvent::BargeIn) => {
                        if let Some(tok) = active_deleg_cancel.take() {
                            tok.cancel();
                        }
                        let _ = server_tx.send(LiveServerEvent::PlaybackFlush).await;
                        let _ = server_tx.send(LiveServerEvent::State { state: "listening" }).await;
                        if !current_bot_turn_id.is_empty() {
                            let tid_turn = std::mem::take(&mut current_bot_turn_id);
                            let _ = server.request(
                                "turn/interrupt",
                                json!({ "threadId": active_thread_id, "turnId": tid_turn }),
                                Duration::from_secs(5),
                            ).await;
                        }
                    }
                    Some(LiveClientEvent::AudioChunk(pcm16)) => {
                        if pcm16.is_empty() {
                            continue;
                        }
                        let b64 = BASE64_STD.encode(&pcm16);
                        if let Some(ref mut helper) = helper_opt {
                            if helper.send_json(json!({ "type": "audio_in", "data": b64 })).await.is_err() {
                                break EngineExitReason::Fallback {
                                    reason: "codex_webrtc_helper_disconnected".into(),
                                    cooldown_secs: 60,
                                };
                            }
                        } else {
                            let samples = (pcm16.len() / 2) as u32;
                            if server.request(
                                "thread/realtime/appendAudio",
                                json!({
                                    "threadId": active_thread_id,
                                    "audio": {
                                        "data": b64,
                                        "sampleRate": 16000,
                                        "numChannels": 1,
                                        "samplesPerChannel": samples,
                                    }
                                }),
                                Duration::from_secs(5),
                            ).await.is_err() {
                                break EngineExitReason::Fallback {
                                    reason: "codex_append_audio_failed".into(),
                                    cooldown_secs: 60,
                                };
                            }
                        }
                    }
                }
            }

            maybe_done = deleg_rx.recv() => {
                if let Some(done) = maybe_done {
                    active_deleg_cancel = None;
                    let prefix = if is_portuguese(&params.language) {
                        "Resultado da tarefa (responda ao usuário de forma breve e natural): "
                    } else {
                        "Task result (answer the user briefly and naturally): "
                    };
                    let msg_text = format!("{prefix}{}", done.response_text);
                    let _ = send_delegation_response(
                        &server,
                        &mut helper_opt,
                        &active_thread_id,
                        &done.item_id,
                        &msg_text,
                        done.via_oai_dc,
                    ).await;

                    // Drain single-slot queue if within 60s TTL
                    if let Some(q) = queued_deleg.take() {
                        if q.queued_at.elapsed() <= QUEUED_DELEGATION_TTL {
                            let cancel = spawn_delegation_task(
                                Arc::clone(&state),
                                principal.clone(),
                                &params,
                                &transcript_buf,
                                q.item_id,
                                q.request_text,
                                q.via_oai_dc,
                                deleg_tx.clone(),
                            );
                            active_deleg_cancel = Some(cancel);
                            let _ = server_tx.send(LiveServerEvent::State { state: "processing" }).await;
                        } else {
                            let stale_msg = if is_portuguese(&params.language) {
                                "O pedido em fila expirou. Peça ao usuário para repetir se ainda quiser."
                            } else {
                                "The queued request expired. Ask the user to repeat it if still needed."
                            };
                            let _ = send_delegation_response(
                                &server,
                                &mut helper_opt,
                                &active_thread_id,
                                &q.item_id,
                                stale_msg,
                                q.via_oai_dc,
                            ).await;
                        }
                    }
                }
            }

            maybe_helper = recv_helper(&mut helper_opt) => {
                let Some(ev) = maybe_helper else {
                    break EngineExitReason::Fallback {
                        reason: "codex_webrtc_helper_exited".into(),
                        cooldown_secs: 60,
                    };
                };
                match ev.get("type").and_then(Value::as_str).unwrap_or("") {
                    "audio_out" => {
                        if let Some(b64) = ev.get("data").and_then(Value::as_str)
                            && let Ok(pcm24) = BASE64_STD.decode(b64.as_bytes())
                        {
                            let _ = server_tx.send(LiveServerEvent::State { state: "speaking" }).await;
                            let out = if params.output_sample_rate == 16_000 {
                                resample_pcm16_24k_to_16k(&pcm24)
                            } else {
                                pcm24
                            };
                            let _ = server_tx.send(LiveServerEvent::AudioChunk(out)).await;
                        }
                    }
                    "oai_event" => {
                        if let Some(oai) = ev.get("event")
                            && let Some(exit) = handle_oai_event(
                                oai,
                                &state,
                                &principal,
                                &codex_cfg,
                                &params,
                                &server,
                                &mut helper_opt,
                                &active_thread_id,
                                &transcript_buf,
                                server_tx,
                                &mut audio_duration_ms,
                                &mut current_bot_turn_id,
                                &mut active_deleg_cancel,
                                &mut queued_deleg,
                                &deleg_tx,
                            ).await
                        {
                            break exit;
                        }
                    }
                    "error" | "closed" => {
                        let msg = ev.get("message")
                            .or_else(|| ev.get("reason"))
                            .and_then(Value::as_str)
                            .unwrap_or("codex_webrtc_closed");
                        let (reason, cooldown) = classify_codex_error(msg);
                        break EngineExitReason::Fallback { reason, cooldown_secs: cooldown };
                    }
                    _ => {}
                }
            }

            maybe_notif = server.notifs_rx.recv() => {
                let Some(notif) = maybe_notif else {
                    break EngineExitReason::Fallback {
                        reason: "codex_app_server_disconnected".into(),
                        cooldown_secs: 60,
                    };
                };
                let method = notif.get("method").and_then(Value::as_str).unwrap_or("");
                let p = notif.get("params").unwrap_or(&Value::Null);
                match method {
                    "thread/realtime/outputAudio/delta" => {
                        if let Some(b64) = p.get("audio").and_then(|a| a.get("data")).and_then(Value::as_str)
                            && let Ok(pcm24) = BASE64_STD.decode(b64.as_bytes())
                        {
                            let _ = server_tx.send(LiveServerEvent::State { state: "speaking" }).await;
                            let out = if params.output_sample_rate == 16_000 {
                                resample_pcm16_24k_to_16k(&pcm24)
                            } else {
                                pcm24
                            };
                            let _ = server_tx.send(LiveServerEvent::AudioChunk(out)).await;
                        }
                    }
                    "thread/realtime/transcript/done" => {
                        let role = p.get("role").and_then(Value::as_str).unwrap_or("assistant");
                        let text = p.get("text").and_then(Value::as_str).unwrap_or("").trim();
                        if !text.is_empty() {
                            transcript_buf.lock().expect("transcript buf").push(role, text);
                            let _ = server_tx.send(LiveServerEvent::Transcript {
                                role: role.to_string(),
                                text: text.to_string(),
                                is_final: true,
                            }).await;
                        }
                    }
                    "thread/realtime/itemAdded" => {
                        if let Some(item) = p.get("item")
                            && item.get("type").and_then(Value::as_str) == Some("delegation")
                        {
                            handle_delegation_item(
                                item,
                                false,
                                &state,
                                &principal,
                                &params,
                                &server,
                                &mut helper_opt,
                                &active_thread_id,
                                &transcript_buf,
                                server_tx,
                                &mut active_deleg_cancel,
                                &mut queued_deleg,
                                &deleg_tx,
                            ).await;
                        }
                    }
                    "thread/realtime/error" => {
                        let msg = p.get("message").and_then(Value::as_str).unwrap_or("codex error");
                        let (reason, cooldown) = classify_codex_error(msg);
                        break EngineExitReason::Fallback { reason, cooldown_secs: cooldown };
                    }
                    "thread/realtime/closed" => {
                        break EngineExitReason::Fallback {
                            reason: "codex_realtime_closed".into(),
                            cooldown_secs: 60,
                        };
                    }
                    "account/rateLimits/updated" => {
                        let snap = parse_rate_limits_response(p);
                        state.voice_meter.update_codex_rate_limits(snap);
                    }
                    _ => {}
                }
            }
        }
    };

    if let Some(tok) = active_deleg_cancel.take() {
        tok.cancel();
    }
    if let Some(ref mut helper) = helper_opt {
        helper.close().await;
    }
    server.shutdown(Some(&active_thread_id)).await;

    let wall_ms = session_started.elapsed().as_millis() as u64;
    if audio_duration_ms > 0 || wall_ms > 0 {
        let _ = state.voice_meter.record_codex_voice_usage(
            &params.session_id,
            audio_duration_ms,
            wall_ms,
        );
    }

    exit_reason
}

async fn recv_helper(helper: &mut Option<WebRtcHelperProcess>) -> Option<Value> {
    match helper {
        Some(h) => h.events_rx.recv().await,
        None => std::future::pending().await,
    }
}

fn classify_codex_error(msg: &str) -> (String, u64) {
    let low = msg.to_ascii_lowercase();
    if low.contains("usage limit")
        || low.contains("hit your usage")
        || low.contains("live_sin_quota")
        || low.contains("quota")
        || low.contains("rate_limit")
    {
        ("codex_usage_limit_reached".into(), 900)
    } else if low.contains("api key") || low.contains("unauthorized") || low.contains("auth") {
        ("codex_auth_error".into(), 600)
    } else {
        ("codex_realtime_error".into(), 120)
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_oai_event(
    oai: &Value,
    state: &Arc<GatewayState>,
    principal: &TokenPrincipal,
    codex_cfg: &CodexLiveConfig,
    params: &CodexLiveParams,
    server: &CodexAppServer,
    helper_opt: &mut Option<WebRtcHelperProcess>,
    thread_id: &str,
    transcript_buf: &Arc<Mutex<TranscriptRingBuffer>>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    audio_duration_ms: &mut u64,
    current_bot_turn_id: &mut String,
    active_deleg_cancel: &mut Option<CancellationToken>,
    queued_deleg: &mut Option<QueuedDelegation>,
    deleg_tx: &mpsc::Sender<DelegationDone>,
) -> Option<EngineExitReason> {
    let ev_type = oai.get("type").and_then(Value::as_str).unwrap_or("");
    match ev_type {
        "turn.created" => {
            if let Some(turn) = oai.get("turn")
                && turn.get("role").and_then(Value::as_str) == Some("assistant")
                && let Some(id) = turn.get("id").and_then(Value::as_str)
            {
                *current_bot_turn_id = id.to_string();
            }
        }
        "turn.done" => {
            if let Some(turn) = oai.get("turn") {
                let role = turn.get("role").and_then(Value::as_str).unwrap_or("");
                let text = turn
                    .get("transcript")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if !text.is_empty() && (role == "user" || role == "assistant") {
                    transcript_buf
                        .lock()
                        .expect("transcript buf")
                        .push(role, text);
                    let _ = server_tx
                        .send(LiveServerEvent::Transcript {
                            role: role.to_string(),
                            text: text.to_string(),
                            is_final: true,
                        })
                        .await;
                }
                if role == "assistant" {
                    let _ = server_tx
                        .send(LiveServerEvent::State { state: "listening" })
                        .await;
                }
            }
        }
        "session.usage.updated" => {
            if let Some(ms) = oai
                .get("usage")
                .and_then(|u| u.get("audio_duration_ms"))
                .and_then(Value::as_u64)
            {
                *audio_duration_ms = (*audio_duration_ms).max(ms);
                let extra_mins = *audio_duration_ms as f64 / 60_000.0;
                if let CodexQuotaDecision::Blocked {
                    reason,
                    cooldown_secs,
                } = evaluate_codex_quota(codex_cfg, &state.voice_meter, extra_mins)
                {
                    return Some(EngineExitReason::Fallback {
                        reason,
                        cooldown_secs,
                    });
                }
            }
        }
        "delegation.created" => {
            if let Some(item) = oai.get("item") {
                handle_delegation_item(
                    item,
                    true,
                    state,
                    principal,
                    params,
                    server,
                    helper_opt,
                    thread_id,
                    transcript_buf,
                    server_tx,
                    active_deleg_cancel,
                    queued_deleg,
                    deleg_tx,
                )
                .await;
            }
        }
        "error" => {
            let msg = oai
                .get("error")
                .and_then(|e| e.get("message").or_else(|| e.get("code")))
                .and_then(Value::as_str)
                .unwrap_or("oai_event_error");
            let (reason, cooldown) = classify_codex_error(msg);
            if reason == "codex_usage_limit_reached" {
                return Some(EngineExitReason::Fallback {
                    reason,
                    cooldown_secs: cooldown,
                });
            }
        }
        _ => {}
    }
    None
}

#[allow(clippy::too_many_arguments)]
async fn handle_delegation_item(
    item: &Value,
    via_oai_dc: bool,
    state: &Arc<GatewayState>,
    principal: &TokenPrincipal,
    params: &CodexLiveParams,
    server: &CodexAppServer,
    helper_opt: &mut Option<WebRtcHelperProcess>,
    thread_id: &str,
    transcript_buf: &Arc<Mutex<TranscriptRingBuffer>>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    active_deleg_cancel: &mut Option<CancellationToken>,
    queued_deleg: &mut Option<QueuedDelegation>,
    deleg_tx: &mpsc::Sender<DelegationDone>,
) {
    let item_id = item
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let mut req_text = String::new();
    if let Some(content) = item.get("content").and_then(Value::as_array) {
        for c in content {
            if let Some(t) = c.get("text").and_then(Value::as_str) {
                req_text.push_str(t);
            }
        }
    }
    let req_text = req_text.trim().to_string();
    let req_text = if req_text.is_empty() {
        transcript_buf
            .lock()
            .expect("transcript buf")
            .last_user_text()
            .unwrap_or_default()
    } else {
        req_text
    };

    if is_junk_delegation(&req_text) {
        let reply = if is_portuguese(&params.language) {
            "O usuário estava apenas conversando, não pedindo uma tarefa. Responda de forma breve e natural; não há nada a executar."
        } else {
            "The user was just chatting, not asking for work. Reply briefly and naturally; nothing to run."
        };
        let _ =
            send_delegation_response(server, helper_opt, thread_id, &item_id, reply, via_oai_dc)
                .await;
        return;
    }

    if active_deleg_cancel.is_some() {
        *queued_deleg = Some(QueuedDelegation {
            item_id: item_id.clone(),
            request_text: req_text,
            via_oai_dc,
            queued_at: Instant::now(),
        });
        let busy_msg = if is_portuguese(&params.language) {
            "Já existe uma tarefa em andamento. Avise o usuário que você continua trabalhando nisso."
        } else {
            "A task is already in progress. Tell the user you are still working on it."
        };
        let _ = send_delegation_response(
            server, helper_opt, thread_id, &item_id, busy_msg, via_oai_dc,
        )
        .await;
        return;
    }

    let _ = server_tx
        .send(LiveServerEvent::State {
            state: "processing",
        })
        .await;

    let cancel = spawn_delegation_task(
        Arc::clone(state),
        principal.clone(),
        params,
        transcript_buf,
        item_id,
        req_text,
        via_oai_dc,
        deleg_tx.clone(),
    );
    *active_deleg_cancel = Some(cancel);
}

#[allow(clippy::too_many_arguments)]
fn spawn_delegation_task(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    params: &CodexLiveParams,
    transcript_buf: &Arc<Mutex<TranscriptRingBuffer>>,
    item_id: String,
    request_text: String,
    via_oai_dc: bool,
    deleg_tx: mpsc::Sender<DelegationDone>,
) -> CancellationToken {
    let cancel = CancellationToken::new();
    let cancel_task = cancel.clone();
    let sid = params.session_id.clone();
    let lang = params.language.clone();
    let recent_ctx = transcript_buf
        .lock()
        .expect("transcript buf")
        .recent_context_block(3, &lang);

    tokio::spawn(async move {
        let outcome = execute_delegation(
            state,
            &principal,
            &sid,
            &request_text,
            "auto",
            recent_ctx.as_deref(),
            &lang,
            cancel_task,
            None,
        )
        .await;
        let response_text = outcome.to_voice_response_text(&lang);
        let _ = deleg_tx
            .send(DelegationDone {
                item_id,
                response_text,
                via_oai_dc,
            })
            .await;
    });
    cancel
}

async fn send_delegation_response(
    server: &CodexAppServer,
    helper_opt: &mut Option<WebRtcHelperProcess>,
    thread_id: &str,
    item_id: &str,
    text: &str,
    via_oai_dc: bool,
) -> Result<(), String> {
    let clipped: String = text.chars().take(3500).collect();
    if via_oai_dc && let Some(helper) = helper_opt.as_mut() {
        helper
            .send_json(json!({
                "type": "oai_send",
                "event": {
                    "type": "delegation.context.append",
                    "delegation_item_id": item_id,
                    "content": [{ "type": "input_text", "text": clipped }]
                }
            }))
            .await
    } else {
        server
            .request(
                "thread/realtime/appendText",
                json!({
                    "threadId": thread_id,
                    "role": "developer",
                    "text": clipped,
                }),
                Duration::from_secs(10),
            )
            .await
            .map(|_| ())
    }
}
