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
use std::ffi::OsString;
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
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::config::{
    CodexLiveConfig, CodexTransport, DelegationDepth, TokenPrincipal, VoiceEngineId,
};
use crate::confirm::SpeechConfirmCheck;
use crate::server::GatewayState;
use crate::voice::coding_dispatch;
use crate::voice::delegation::{
    DelegationOutcome, TranscriptRingBuffer, build_voice_system_prompt, codex_known_details_item,
    execute_delegation, is_junk_delegation, is_portuguese,
};
use crate::voice::meter::{CodexRateLimitSnapshot, VoiceMeter};
use crate::voice::show_link;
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
    pub speaker_name: Option<String>,
    pub persona: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexQuotaDecision {
    Allowed,
    Blocked { reason: String, cooldown_secs: u64 },
}

/// Local guard only: engine enabled and the rolling 5-hour voice cap (an unreadable ledger blocks).
fn evaluate_local_voice_cap(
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
    match meter.codex_voice_usage() {
        Ok(usage) if usage.rolling_5h_minutes + extra_minutes >= cfg.max_5h_voice_minutes => {
            CodexQuotaDecision::Blocked {
                reason: "codex_5h_voice_limit_reached".into(),
                cooldown_secs: 600,
            }
        }
        Ok(_) => CodexQuotaDecision::Allowed,
        Err(_) => CodexQuotaDecision::Blocked {
            reason: "codex_meter_error".into(),
            cooldown_secs: 600,
        },
    }
}

/// Evaluates both the local 5-hour rolling voice cap and the ChatGPT weekly quota guard.
///
/// Fails closed: with no rate-limit snapshot, or one older than twice `rate_limit_poll_seconds`,
/// the quota is unknown and the engine is blocked rather than assumed to have headroom.
pub fn evaluate_codex_quota(
    cfg: &CodexLiveConfig,
    meter: &VoiceMeter,
    extra_minutes: f64,
) -> CodexQuotaDecision {
    evaluate_codex_quota_at(cfg, meter, extra_minutes, Utc::now().timestamp())
}

pub fn evaluate_codex_quota_at(
    cfg: &CodexLiveConfig,
    meter: &VoiceMeter,
    extra_minutes: f64,
    now_secs: i64,
) -> CodexQuotaDecision {
    if let blocked @ CodexQuotaDecision::Blocked { .. } =
        evaluate_local_voice_cap(cfg, meter, extra_minutes)
    {
        return blocked;
    }

    let max_age_secs = cfg.rate_limit_poll_seconds.saturating_mul(2).max(30) as i64;
    let Some(rl) = meter.cached_codex_rate_limits().filter(|rl| {
        rl.fetched_at_epoch_secs
            .is_some_and(|fetched| now_secs - fetched <= max_age_secs)
    }) else {
        return CodexQuotaDecision::Blocked {
            reason: "codex_rate_limits_unavailable".into(),
            cooldown_secs: 300,
        };
    };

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
/// `codex app-server` rejects them as unknown. `clientManagedHandoffs` and
/// `realtimeStartInstructions` are intentionally NOT here: the latter carries the "answer only
/// `skip`" instruction that stops phantom tool calls from draining the shared weekly quota.
fn droppable_fields_for(normalized_field: &str) -> Option<&'static [&'static str]> {
    match normalized_field {
        "delegationackfiller" => Some(&["delegationAckFiller"]),
        "includestartupcontext" => Some(&["includeStartupContext"]),
        "initialitems" => Some(&["initialItems"]),
        "voice" => Some(&["voice"]),
        "prompt" => Some(&["prompt"]),
        _ => None,
    }
}

/// Removes the developer entries from `initialItems`, keeping what was said in the call. Returns
/// whether anything was removed, so a caller retries at most once.
fn drop_developer_items(params: &mut Value) -> bool {
    let Some(items) = params.get_mut("initialItems").and_then(Value::as_array_mut) else {
        return false;
    };
    let before = items.len();
    items.retain(|item| item["role"] != "developer");
    let (removed, empty) = (items.len() < before, items.is_empty());
    if empty && let Some(obj) = params.as_object_mut() {
        obj.remove("initialItems");
    }
    removed
}

pub fn parse_rate_limits_response(val: &Value) -> CodexRateLimitSnapshot {
    parse_rate_limits_response_with_prev(val, None)
}

/// Parses `account/rateLimits/read` and `account/rateLimits/updated` payloads. The `updated`
/// notification may omit fields (notably `ordinaryUsageAllowed`); an omitted field keeps the last
/// known value so a partial update can never silently lift an earlier block.
pub fn parse_rate_limits_response_with_prev(
    val: &Value,
    prev: Option<&CodexRateLimitSnapshot>,
) -> CodexRateLimitSnapshot {
    let rl = val.get("rateLimits").unwrap_or(&Value::Null);
    let primary = rl.get("primary");
    let secondary = rl.get("secondary");

    let plan_type = rl
        .get("planType")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| prev.and_then(|p| p.plan_type.clone()));
    let ordinary_usage_allowed = val
        .get("ordinaryUsageAllowed")
        .and_then(Value::as_bool)
        .or_else(|| prev.and_then(|p| p.ordinary_usage_allowed));
    let primary_used_pct = primary
        .and_then(|p| p.get("usedPercent"))
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .or_else(|| prev.and_then(|p| p.primary_used_pct));
    let primary_resets_at = primary
        .and_then(|p| p.get("resetsAt"))
        .and_then(Value::as_i64)
        .or_else(|| prev.and_then(|p| p.primary_resets_at));
    let secondary_used_pct = secondary
        .and_then(|s| s.get("usedPercent"))
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .or_else(|| prev.and_then(|p| p.secondary_used_pct));
    let secondary_resets_at = secondary
        .and_then(|s| s.get("resetsAt"))
        .and_then(Value::as_i64)
        .or_else(|| prev.and_then(|p| p.secondary_resets_at));

    CodexRateLimitSnapshot {
        plan_type,
        ordinary_usage_allowed,
        primary_used_pct,
        primary_resets_at,
        secondary_used_pct,
        secondary_resets_at,
        fetched_at_epoch_secs: Some(Utc::now().timestamp()),
    }
}

/// Environment variables a spawned child may inherit. Everything else (Gemini/Google/gateway
/// secrets, OpenAI/Codex API keys, ...) is dropped so a compromised or chatty child can never read
/// them. `CODEX_HOME` is added separately from config.
const CHILD_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
];

fn sanitized_child_env<I>(cfg: &CodexLiveConfig, parent: I) -> Vec<(OsString, OsString)>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut out: Vec<(OsString, OsString)> = parent
        .into_iter()
        .filter(|(k, _)| k.to_str().is_some_and(|k| CHILD_ENV_ALLOWLIST.contains(&k)))
        .collect();
    if let Some(home) = &cfg.codex_home {
        out.push((OsString::from("CODEX_HOME"), home.clone().into_os_string()));
    }
    out
}

/// Clears the inherited environment (allowlist only) and moves the child into its own process
/// group so the whole tree can be killed together.
fn harden_child_command(cmd: &mut Command, cfg: &CodexLiveConfig) {
    cmd.env_clear();
    cmd.envs(sanitized_child_env(cfg, std::env::vars_os()));
    #[cfg(unix)]
    cmd.process_group(0);
}

/// Kills the child's whole process group when dropped, so helpers it spawned (browsers, python
/// workers, ...) never outlive the session. The child is its own group leader (`process_group(0)`).
struct ProcessGroupGuard {
    pgid: Option<i32>,
}

impl ProcessGroupGuard {
    fn for_child(child: &Child) -> Self {
        Self {
            pgid: child.id().and_then(|pid| i32::try_from(pid).ok()),
        }
    }

    fn kill(&mut self) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            // SAFETY: plain syscall on a pid we created and own; a stale pgid only yields ESRCH.
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill();
    }
}

type PendingRpcMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

struct CodexAppServer {
    child: Child,
    process_group: ProcessGroupGuard,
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
        // Allowlist-only environment: this also strips OPENAI_API_KEY/CODEX_API_KEY so
        // codex app-server strictly uses the ChatGPT subscription auth, and keeps every
        // Gemini/Google/gateway secret out of the child.
        harden_child_command(&mut cmd, cfg);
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
        let process_group = ProcessGroupGuard::for_child(&child);
        let stdin = Arc::new(AsyncMutex::new(stdin));
        let stdin_reader = Arc::clone(&stdin);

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
                let has_method = val.get("method").is_some();
                // Server-initiated requests carry BOTH `id` and `method`; they must never be
                // mistaken for the response to one of our own (colliding) request ids.
                if has_method && let Some(req_id) = val.get("id").cloned() {
                    // Nothing here may approve or run anything on the server's behalf: deny.
                    let reject = json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32601, "message": "unsupported server request" }
                    });
                    if let Ok(mut line) = serde_json::to_string(&reject) {
                        line.push('\n');
                        let mut stdin = stdin_reader.lock().await;
                        let _ = stdin.write_all(line.as_bytes()).await;
                        let _ = stdin.flush().await;
                    }
                } else if !has_method && let Some(id) = val.get("id").and_then(Value::as_u64) {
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
                } else if has_method && notifs_tx.send(val).await.is_err() {
                    break;
                }
            }
            // App-server gone: fail every in-flight request now instead of after its timeout.
            pending_reader.lock().expect("pending lock").clear();
        });

        let server = Self {
            child,
            process_group,
            stdin,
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
        let snap =
            parse_rate_limits_response_with_prev(&res, meter.cached_codex_rate_limits().as_ref());
        meter.update_codex_rate_limits(snap.clone());
        Ok(snap)
    }

    /// Reuses the cached snapshot while it is younger than `rate_limit_poll_seconds`, otherwise
    /// asks the running app-server. Errors are returned so callers can fail closed.
    async fn refresh_rate_limits_if_stale(
        &self,
        cfg: &CodexLiveConfig,
        meter: &VoiceMeter,
    ) -> Result<CodexRateLimitSnapshot, String> {
        if let Some(cached) = fresh_rate_limits(cfg, meter) {
            return Ok(cached);
        }
        self.refresh_rate_limits(meter).await
    }

    async fn start_thread(&self, cfg: &CodexLiveConfig) -> Result<String, String> {
        // The agent thread exists only to host the realtime session; it must never be able to run
        // tools or touch the filesystem, even if a phantom tool call slips past the skip prompt.
        let mut body = json!({
            "cwd": "/tmp",
            "modelProvider": "openai",
            "approvalPolicy": "never",
            "sandbox": "read-only"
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
                        // Without the skip instruction (with client-managed handoffs) the model may
                        // run phantom tool calls against the weekly quota: refuse to start.
                        if norm == "realtimestartinstructions" {
                            return Err(("codex_skip_instructions_unsupported".into(), 900));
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

                    // An app-server without the developer role loses the note, not the call.
                    if low.contains("unknown variant")
                        && low.contains("developer")
                        && drop_developer_items(&mut params)
                    {
                        continue;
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
        self.process_group.kill();
        let _ = self.child.kill().await;
    }
}

/// Cached snapshot younger than `rate_limit_poll_seconds`, if any.
fn fresh_rate_limits(cfg: &CodexLiveConfig, meter: &VoiceMeter) -> Option<CodexRateLimitSnapshot> {
    let now_secs = Utc::now().timestamp();
    meter.cached_codex_rate_limits().filter(|cached| {
        cached
            .fetched_at_epoch_secs
            .is_some_and(|fetched| now_secs - fetched < cfg.rate_limit_poll_seconds as i64)
    })
}

/// Probes `account/rateLimits/read` if the cached snapshot is missing or older than `rate_limit_poll_seconds`.
pub async fn refresh_codex_rate_limits_if_stale(
    cfg: &CodexLiveConfig,
    meter: &VoiceMeter,
) -> Result<Option<CodexRateLimitSnapshot>, String> {
    if !cfg.enabled {
        return Ok(None);
    }
    if let Some(cached) = fresh_rate_limits(cfg, meter) {
        return Ok(Some(cached));
    }
    let mut server = CodexAppServer::spawn(cfg).await?;
    let res = server.refresh_rate_limits(meter).await;
    server.shutdown(None).await;
    res.map(Some)
}

struct WebRtcHelperProcess {
    child: Child,
    process_group: ProcessGroupGuard,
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

        // The helper terminates third-party WebRTC media: it gets the same minimal environment
        // (no Gemini/Google/gateway secrets) and its own process group as the app-server.
        harden_child_command(&mut cmd, cfg);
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
        let process_group = ProcessGroupGuard::for_child(&child);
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
                process_group,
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
        self.process_group.kill();
        let _ = self.child.kill().await;
    }
}

struct DelegationDone {
    item_id: String,
    response_text: String,
    needs_confirmation: bool,
    via_oai_dc: bool,
    /// Token of the task that produced this result; cancelled means a barge-in discarded it.
    cancel: CancellationToken,
}

/// A result from a task that was cancelled (barge-in) must neither be spoken nor be allowed to
/// clear the bookkeeping of a newer delegation that started after the barge-in.
fn delegation_done_is_stale(done: &DelegationDone) -> bool {
    done.cancel.is_cancelled()
}

/// Per-session voice usage that feeds the rolling 5-hour cap. Rows are persisted incrementally, so
/// only the part not yet written ("unpersisted") must be added on top of the stored rolling total.
struct SessionUsage {
    started: Instant,
    audio_ms: u64,
    persisted_audio_ms: u64,
    persisted_wall_ms: u64,
}

impl SessionUsage {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            audio_ms: 0,
            persisted_audio_ms: 0,
            persisted_wall_ms: 0,
        }
    }

    fn wall_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    /// Same `MAX(audio, wall)` rule the meter applies per stored row.
    fn unpersisted_ms(&self) -> u64 {
        let audio = self.audio_ms.saturating_sub(self.persisted_audio_ms);
        let wall = self.wall_ms().saturating_sub(self.persisted_wall_ms);
        audio.max(wall)
    }

    fn unpersisted_minutes(&self) -> f64 {
        self.unpersisted_ms() as f64 / 60_000.0
    }

    /// Writes the not-yet-persisted delta as one row; no-op when nothing accrued.
    fn persist(&mut self, meter: &VoiceMeter, session_id: &str) -> rusqlite::Result<()> {
        let wall_total = self.wall_ms();
        let audio_delta = self.audio_ms.saturating_sub(self.persisted_audio_ms);
        let wall_delta = wall_total.saturating_sub(self.persisted_wall_ms);
        if audio_delta == 0 && wall_delta == 0 {
            return Ok(());
        }
        meter.record_codex_voice_usage(session_id, audio_delta, wall_delta)?;
        self.persisted_audio_ms = self.audio_ms;
        self.persisted_wall_ms = wall_total;
        Ok(())
    }
}

/// Timing knobs for the in-session quota guards. Production uses [`Default`]; tests shorten them.
#[derive(Debug, Clone, Copy)]
pub struct CodexLiveTiming {
    /// How often the 5-hour voice cap and the rate-limit freshness are enforced.
    pub tick: Duration,
    /// How often accrued voice usage is written to SQLite (it is also written on exit).
    pub persist_interval: Duration,
}

impl Default for CodexLiveTiming {
    fn default() -> Self {
        Self {
            tick: Duration::from_secs(10),
            persist_interval: Duration::from_secs(30),
        }
    }
}

struct QueuedDelegation {
    item_id: String,
    request_text: String,
    via_oai_dc: bool,
    queued_at: Instant,
}

/// Runs a `gpt-live-subscription` session via `codex app-server` (WebRTC bridge default or WebSocket).
/// Persists audio/wall duration into `codex_voice_usage` periodically and on exit.
/// Best-effort bounded probe of Codex subscription rate limits (`account/rateLimits/read`)
/// used by `/v1/voice/status` when no live Codex session has populated the cache yet.
pub async fn probe_codex_rate_limits(cfg: &CodexLiveConfig) -> Option<CodexRateLimitSnapshot> {
    if !cfg.enabled || cfg.codex_bin.is_empty() {
        return None;
    }
    let fut = async {
        let mut server = CodexAppServer::spawn(cfg).await.ok()?;
        let res = server
            .request("account/rateLimits/read", json!({}), Duration::from_secs(3))
            .await
            .ok();
        server.shutdown(None).await;
        res.map(|val| parse_rate_limits_response(&val))
    };
    tokio::time::timeout(Duration::from_secs(4), fut)
        .await
        .ok()
        .flatten()
}

pub async fn run_codex_live_session(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    params: CodexLiveParams,
    client_rx: &mut mpsc::Receiver<LiveClientEvent>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    transcript_buf: Arc<Mutex<TranscriptRingBuffer>>,
) -> EngineExitReason {
    run_codex_live_session_with_timing(
        state,
        principal,
        params,
        client_rx,
        server_tx,
        transcript_buf,
        CodexLiveTiming::default(),
    )
    .await
}

/// Same as [`run_codex_live_session`] with explicit guard timings (used by tests).
pub async fn run_codex_live_session_with_timing(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    params: CodexLiveParams,
    client_rx: &mut mpsc::Receiver<LiveClientEvent>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    transcript_buf: Arc<Mutex<TranscriptRingBuffer>>,
    timing: CodexLiveTiming,
) -> EngineExitReason {
    let codex_cfg = state.config.voice.codex_live.clone();
    // Cheap local pre-check before spawning anything. The weekly-quota snapshot is (re)fetched
    // from the app-server just below and then evaluated, failing closed.
    if let CodexQuotaDecision::Blocked {
        reason,
        cooldown_secs,
    } = evaluate_local_voice_cap(&codex_cfg, &state.voice_meter, 0.0)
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
    // If the quota cannot be read the engine fails closed instead of assuming headroom.
    if server
        .refresh_rate_limits_if_stale(&codex_cfg, &state.voice_meter)
        .await
        .is_err()
    {
        server.shutdown(None).await;
        return EngineExitReason::Fallback {
            reason: "codex_rate_limits_unavailable".into(),
            cooldown_secs: 300,
        };
    }
    if let CodexQuotaDecision::Blocked {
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

    let speaker = params
        .speaker_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| principal.speaker_label());
    let mut system_prompt = build_voice_system_prompt(
        &params.display_name,
        &params.language,
        params.persona.as_deref(),
        Some(speaker),
    );
    // Realtime has no custom function tools: planning rides on a marked handoff instead.
    if coding_dispatch::CodingDispatchRegistry::is_web_session(&principal) {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&show_link::prompt_addendum(&params.language, true));
    }
    if let Some(dispatch) = state.coding_dispatch.get(&params.session_id) {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&coding_dispatch::prompt_addendum(
            &params.language,
            dispatch.allowed_projects(),
            true,
        ));
    }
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
    if !params.voice_name.is_empty() {
        start_params["voice"] = json!(params.voice_name);
    }

    // Codex refuses the whole call if another protocol version carries initial items.
    if codex_cfg.protocol_version.eq_ignore_ascii_case("v3") {
        let mut initial_items = vec![codex_known_details_item(
            params.persona.as_deref(),
            &params.language,
        )];
        initial_items.extend(
            transcript_buf
                .lock()
                .expect("transcript buf")
                .to_codex_initial_items(),
        );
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

    let mut usage = SessionUsage::new();
    let mut bot_speech = BotSpeech::default();
    let mut utterances = Utterances::default();
    let mut current_bot_turn_id = String::new();
    let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + timing.tick, timing.tick);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut last_persist = Instant::now();
    let mut active_deleg_cancel: Option<CancellationToken> = None;
    let mut queued_deleg: Option<QueuedDelegation> = None;
    let (deleg_tx, mut deleg_rx) = mpsc::channel::<DelegationDone>(8);
    let (coding_notice_tx, mut coding_notice_rx) = mpsc::channel::<String>(8);

    let exit_reason = loop {
        tokio::select! {
            Some(notice) = coding_notice_rx.recv() => {
                if let Some(helper) = helper_opt.as_mut() {
                    let _ = helper
                        .send_json(json!({
                            "type": "oai_send",
                            "event": {
                                "type": "conversation.item.create",
                                "item": {
                                    "type": "message",
                                    "role": "user",
                                    "content": [{ "type": "input_text", "text": notice }]
                                }
                            }
                        }))
                        .await;
                    let _ = helper
                        .send_json(json!({
                            "type": "oai_send",
                            "event": { "type": "response.create" }
                        }))
                        .await;
                } else {
                    let _ = server
                        .request(
                            "thread/realtime/appendText",
                            json!({
                                "threadId": active_thread_id,
                                "role": "developer",
                                "text": notice,
                            }),
                            Duration::from_secs(10),
                        )
                        .await;
                }
            }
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
                        if !state.confirmations.has_active(&params.session_id)
                            && let Some(tok) = active_deleg_cancel.take()
                        {
                            tok.cancel();
                        }
                        bot_speech = BotSpeech::default();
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
                    // A cancelled (barge-in) task's late result is dropped and must not clear the
                    // bookkeeping of a newer delegation started after the barge-in.
                    if !delegation_done_is_stale(&done) {
                        active_deleg_cancel = None;
                        let msg_text = if done.needs_confirmation {
                            done.response_text
                        } else {
                            let prefix = if is_portuguese(&params.language) {
                                "Resultado da tarefa (responda ao usuário de forma breve e natural): "
                            } else {
                                "Task result (answer the user briefly and naturally): "
                            };
                            format!("{prefix}{}", done.response_text)
                        };
                        let _ = send_delegation_response(
                            &server,
                            &mut helper_opt,
                            &active_thread_id,
                            &done.item_id,
                            &msg_text,
                            done.via_oai_dc,
                        ).await;
                        if done.needs_confirmation {
                            state.confirmations.on_question_sent(&params.session_id);
                        }
                    }

                    // Drain single-slot queue if idle and within 60s TTL
                    if active_deleg_cancel.is_none()
                        && let Some(q) = queued_deleg.take()
                    {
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
                                server_tx.clone(),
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

            // In-session quota guard: enforces the rolling 5h voice cap against wall-clock time
            // even if the server never reports `session.usage.updated`, keeps the weekly-quota
            // snapshot fresh, and persists accrued usage so a crash cannot lose it.
            _ = tick.tick() => {
                if let Some(dispatch) = state.coding_dispatch.get(&params.session_id) {
                    coding_dispatch::check_expired(&dispatch, server_tx).await;
                }
                if server
                    .refresh_rate_limits_if_stale(&codex_cfg, &state.voice_meter)
                    .await
                    .is_err()
                {
                    break EngineExitReason::Fallback {
                        reason: "codex_rate_limits_unavailable".into(),
                        cooldown_secs: 300,
                    };
                }
                if let CodexQuotaDecision::Blocked { reason, cooldown_secs } =
                    evaluate_codex_quota(&codex_cfg, &state.voice_meter, usage.unpersisted_minutes())
                {
                    break EngineExitReason::Fallback { reason, cooldown_secs };
                }
                if last_persist.elapsed() >= timing.persist_interval {
                    last_persist = Instant::now();
                    if let Err(err) = usage.persist(&state.voice_meter, &params.session_id) {
                        eprintln!("voice: codex usage persistence failed, failing closed: {err}");
                        break EngineExitReason::Fallback {
                            reason: "codex_meter_error".into(),
                            cooldown_secs: 600,
                        };
                    }
                }
            }

            _ = bot_speech.finished() => {
                bot_speech = BotSpeech::default();
                let state = quiet_state(&active_deleg_cancel);
                let _ = server_tx.send(LiveServerEvent::State { state }).await;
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
                            emit_bot_audio(server_tx, params.output_sample_rate, pcm24, &mut bot_speech).await;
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
                                &mut usage,
                                &mut bot_speech,
                                &mut utterances,
                                &mut current_bot_turn_id,
                                &mut active_deleg_cancel,
                                &mut queued_deleg,
                                &deleg_tx,
                                &coding_notice_tx,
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
                            emit_bot_audio(server_tx, params.output_sample_rate, pcm24, &mut bot_speech).await;
                        }
                    }
                    "thread/realtime/transcript/done" => {
                        let role = p.get("role").and_then(Value::as_str).unwrap_or("assistant");
                        let text = p.get("text").and_then(Value::as_str).unwrap_or("").trim();
                        if !text.is_empty() {
                            record_utterance(
                                &mut utterances,
                                UtteranceSource::AppServer,
                                role,
                                text,
                                &state,
                                &params,
                                &transcript_buf,
                                server_tx,
                                &coding_notice_tx,
                            ).await;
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
                        let prev = state.voice_meter.cached_codex_rate_limits();
                        let snap = parse_rate_limits_response_with_prev(p, prev.as_ref());
                        state.voice_meter.update_codex_rate_limits(snap);
                        // Enforce the weekly guard mid-session, not only at session start.
                        if let CodexQuotaDecision::Blocked { reason, cooldown_secs } =
                            evaluate_codex_quota(&codex_cfg, &state.voice_meter, usage.unpersisted_minutes())
                        {
                            break EngineExitReason::Fallback { reason, cooldown_secs };
                        }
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

    if let Err(err) = usage.persist(&state.voice_meter, &params.session_id) {
        eprintln!("voice: codex usage persistence on exit failed: {err}");
    }

    exit_reason
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UtteranceSource {
    AppServer,
    DataChannel,
}

/// The two reports of one utterance arrive about 0.1 s apart. Kept short because a report whose
/// pair never came would otherwise hide the same words said again.
const UTTERANCE_REPEAT_WINDOW: Duration = Duration::from_secs(1);

/// Over WebRTC every utterance is reported twice, by the app-server and on the data channel.
/// Recording both would leave room for only half the conversation in the buffer that a reconnect
/// and the delegations rely on. Reports are paired across the two sources, so a user who really
/// says the same thing twice is still heard twice, and either source alone is enough.
#[derive(Default)]
struct Utterances {
    unpaired: Vec<(UtteranceSource, String, String, tokio::time::Instant, bool)>,
}

impl Utterances {
    fn check_repeat(&mut self, source: UtteranceSource, role: &str, text: &str) -> (bool, bool) {
        let now = tokio::time::Instant::now();
        // The sources may punctuate differently.
        let words = match coding_dispatch::normalize_phrase(text) {
            words if words.is_empty() => text.to_string(),
            words => words,
        };
        self.unpaired
            .retain(|(.., at, _)| now.duration_since(*at) < UTTERANCE_REPEAT_WINDOW);
        let first = self
            .unpaired
            .iter()
            .position(|(s, r, w, _, _)| *s != source && r == role && *w == words);
        match first {
            Some(i) => {
                let (_, _, _, _, consumed_by_strong) = self.unpaired.remove(i);
                (true, consumed_by_strong)
            }
            None => {
                self.unpaired
                    .push((source, role.to_string(), words, now, false));
                (false, false)
            }
        }
    }

    fn mark_last_consumed_by_strong(&mut self) {
        if let Some(entry) = self.unpaired.last_mut() {
            entry.4 = true;
        }
    }

    #[cfg(test)]
    fn is_repeat(&mut self, source: UtteranceSource, role: &str, text: &str) -> bool {
        self.check_repeat(source, role, text).0
    }
}

/// Takes in one report of a finished utterance: a spoken approval runs the pending strong
/// confirmation or coding plan, anything else joins the conversation buffer.
#[allow(clippy::too_many_arguments)]
async fn record_utterance(
    utterances: &mut Utterances,
    source: UtteranceSource,
    role: &str,
    text: &str,
    state: &Arc<GatewayState>,
    params: &CodexLiveParams,
    transcript_buf: &Arc<Mutex<TranscriptRingBuffer>>,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    coding_notice_tx: &mpsc::Sender<String>,
) {
    let (repeat, repeat_consumed_by_strong) = utterances.check_repeat(source, role, text);
    if repeat && repeat_consumed_by_strong {
        // The first WebRTC report already spent this phrase on a strong confirmation; never let
        // its duplicate report also approve a pending coding plan.
        return;
    }

    let mut approved_secret = false;
    let mut strong_claimed = false;
    if role == "user" {
        if repeat {
            if state.confirmations.is_strong_waiting(&params.session_id) {
                strong_claimed = true;
            }
        } else {
            match state
                .confirmations
                .check_strong_phrase(&params.session_id, text)
            {
                SpeechConfirmCheck::StrongApproved => {
                    approved_secret = true;
                    strong_claimed = true;
                    utterances.mark_last_consumed_by_strong();
                }
                SpeechConfirmCheck::StrongPending => {
                    strong_claimed = true;
                }
                SpeechConfirmCheck::NotStrong => {}
            }
        }
    }
    // Repeats are still checked for coding dispatch unless a strong confirmation owns the turn.
    if role == "user"
        && !strong_claimed
        && let Some(dispatch) = state.coding_dispatch.get(&params.session_id)
    {
        dispatch.end_user_turn();
        approved_secret = coding_dispatch::dispatch_user_speech(
            &dispatch,
            text,
            &params.language,
            server_tx,
            Some(coding_notice_tx),
        );
        dispatch.end_user_turn();
    }
    if repeat {
        return;
    }
    if role == "assistant" {
        state
            .confirmations
            .on_assistant_transcript(&params.session_id);
    } else if role == "user"
        && !approved_secret
        && state.confirmations.on_user_final(&params.session_id, text)
            == SpeechConfirmCheck::StrongApproved
    {
        approved_secret = true;
    }
    if !approved_secret {
        transcript_buf
            .lock()
            .expect("transcript buf")
            .push(role, text);
    }
    let _ = server_tx
        .send(LiveServerEvent::Transcript {
            role: role.to_string(),
            text: text.to_string(),
            is_final: true,
        })
        .await;
}

/// Loudest 16-bit sample still counted as silence. Codex sends exact zeros between turns and
/// residue below 100 at the edges of speech, while speech peaks in the thousands.
const BOT_SILENCE_PEAK: u16 = 200;
/// Pauses between words must not end her turn on screen.
const BOT_SPEECH_HANGOVER: Duration = Duration::from_millis(700);

/// Whether the bot is audible right now. The WebRTC track never stops, it carries silence between
/// turns, so receiving audio says nothing about speech.
#[derive(Default)]
struct BotSpeech {
    /// When everything forwarded so far will have finished playing. The WebSocket transport
    /// delivers faster than real time, so chunks queue up in the client.
    played_at: Option<tokio::time::Instant>,
    /// When the last audible part will have finished playing, plus the hangover.
    over_at: Option<tokio::time::Instant>,
}

impl BotSpeech {
    /// Accounts for the next chunk and returns whether to forward it. Pauses inside her speech
    /// are; silence that would start after her turn is over is not.
    fn queue(&mut self, duration: Duration, audible: bool) -> bool {
        let now = tokio::time::Instant::now();
        let starts_at = self.played_at.map_or(now, |t| t.max(now));
        if !audible && self.over_at.is_none_or(|t| starts_at >= t) {
            return false;
        }
        let ends_at = starts_at + duration;
        self.played_at = Some(ends_at);
        if audible {
            self.over_at = Some(ends_at + BOT_SPEECH_HANGOVER);
        }
        true
    }

    async fn finished(&self) {
        match self.over_at {
            Some(t) => tokio::time::sleep_until(t).await,
            None => std::future::pending().await,
        }
    }
}

fn is_audible(pcm16: &[u8]) -> bool {
    let (samples, _) = pcm16.as_chunks::<2>();
    samples
        .iter()
        .any(|b| i16::from_le_bytes(*b).unsigned_abs() > BOT_SILENCE_PEAK)
}

/// What to show while the bot is quiet: her "let me check" ends before the delegation does.
fn quiet_state(active_deleg: &Option<CancellationToken>) -> &'static str {
    if active_deleg.is_some() {
        "processing"
    } else {
        "listening"
    }
}

/// Forwards one chunk of bot audio. `State{speaking}` is emitted only when she becomes audible,
/// never per audio chunk. Silence between turns is dropped: played back, it would keep the
/// client's echo gate closed and mute a soft-spoken user.
async fn emit_bot_audio(
    server_tx: &mpsc::Sender<LiveServerEvent>,
    output_sample_rate: u32,
    pcm24: Vec<u8>,
    bot_speech: &mut BotSpeech,
) {
    let was_speaking = bot_speech.over_at.is_some();
    let duration = Duration::from_secs_f64(pcm24.len() as f64 / 48_000.0);
    if !bot_speech.queue(duration, is_audible(&pcm24)) {
        return;
    }
    if !was_speaking {
        let _ = server_tx
            .send(LiveServerEvent::State { state: "speaking" })
            .await;
    }
    let out = if output_sample_rate == 16_000 {
        resample_pcm16_24k_to_16k(&pcm24)
    } else {
        pcm24
    };
    let _ = server_tx.send(LiveServerEvent::AudioChunk(out)).await;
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
    usage: &mut SessionUsage,
    bot_speech: &mut BotSpeech,
    utterances: &mut Utterances,
    current_bot_turn_id: &mut String,
    active_deleg_cancel: &mut Option<CancellationToken>,
    queued_deleg: &mut Option<QueuedDelegation>,
    deleg_tx: &mpsc::Sender<DelegationDone>,
    coding_notice_tx: &mpsc::Sender<String>,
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
                    record_utterance(
                        utterances,
                        UtteranceSource::DataChannel,
                        role,
                        text,
                        state,
                        params,
                        transcript_buf,
                        server_tx,
                        coding_notice_tx,
                    )
                    .await;
                }
                if role == "assistant" {
                    // While she is still audible, the end of her speech reports the state instead.
                    if bot_speech.over_at.is_none() {
                        let state = quiet_state(active_deleg_cancel);
                        let _ = server_tx.send(LiveServerEvent::State { state }).await;
                    }
                }
            }
        }
        "session.usage.updated" => {
            if let Some(ms) = oai
                .get("usage")
                .and_then(|u| u.get("audio_duration_ms"))
                .and_then(Value::as_u64)
            {
                usage.audio_ms = usage.audio_ms.max(ms);
                if let CodexQuotaDecision::Blocked {
                    reason,
                    cooldown_secs,
                } =
                    evaluate_codex_quota(codex_cfg, &state.voice_meter, usage.unpersisted_minutes())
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

    // Read-only status check (the realtime model has no custom tools, so it asks by marker).
    // Instant, so answered ahead of the busy check rather than queued behind a backend turn.
    if req_text.trim() == coding_dispatch::CODING_STATUS_MARKER {
        let reply = match state.coding_dispatch.get(&params.session_id) {
            Some(dispatch) => dispatch.status_text(&params.language),
            None if is_portuguese(&params.language) => {
                "O disparo de código não está ativo nesta sessão.".to_string()
            }
            None => "Coding dispatch is not enabled for this session.".to_string(),
        };
        let _ =
            send_delegation_response(server, helper_opt, thread_id, &item_id, &reply, via_oai_dc)
                .await;
        return;
    }

    // Answered inline, ahead of the busy check: a card must not wait behind a backend turn.
    if show_link::is_marker(&req_text) {
        let reply = match show_link::parse_marker(&req_text) {
            Some(args) => {
                show_link::run_show_link(state, principal, &params.language, &args, server_tx).await
            }
            None if is_portuguese(&params.language) => {
                "Erro: formato do cartão inválido.".to_string()
            }
            None => "Error: malformed link card request.".to_string(),
        };
        let _ =
            send_delegation_response(server, helper_opt, thread_id, &item_id, &reply, via_oai_dc)
                .await;
        return;
    }

    if !state.confirmations.has_active(&params.session_id) && is_junk_delegation(&req_text) {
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
        server_tx.clone(),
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
    server_tx: mpsc::Sender<LiveServerEvent>,
) -> CancellationToken {
    let cancel = CancellationToken::new();
    let cancel_task = cancel.clone();
    let cancel_done = cancel.clone();
    let sid = params.session_id.clone();
    let lang = params.language.clone();
    let recent_ctx = transcript_buf
        .lock()
        .expect("transcript buf")
        .recent_context_block(3, &lang);

    tokio::spawn(async move {
        // A marked handoff prepares a coding task. It never reaches the backend agent and can
        // only plan: approval is verified by the gateway from the user's own speech.
        if request_text.trim_start().starts_with("CODING_PLAN") {
            let response_text = match (
                coding_dispatch::parse_plan_marker(&request_text),
                state.coding_dispatch.get(&sid),
            ) {
                (Some((project, title, prompt)), Some(dispatch)) => {
                    coding_dispatch::run_plan(
                        &dispatch, &lang, &project, &title, &prompt, &server_tx,
                    )
                    .await
                }
                _ => "Coding dispatch is not available or the request was malformed.".to_string(),
            };
            let _ = deleg_tx
                .send(DelegationDone {
                    item_id,
                    response_text,
                    needs_confirmation: false,
                    via_oai_dc,
                    cancel: cancel_done,
                })
                .await;
            return;
        }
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
            // Codex realtime handoffs carry free text, so there is no explicit request flag:
            // pending documents simply ride along with the next delegated turn, and no depth
            // hint: every handoff runs on the agent's default model.
            false,
            DelegationDepth::Quick,
        )
        .await;
        let needs_confirmation = matches!(outcome, DelegationOutcome::NeedsConfirmation { .. });
        let response_text = outcome.to_voice_response_text_for(&lang, true);
        let _ = deleg_tx
            .send(DelegationDone {
                item_id,
                response_text,
                needs_confirmation,
                via_oai_dc,
                cancel: cancel_done,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_the_developer_note_keeps_the_conversation() {
        let mut params = json!({ "initialItems": [
            { "role": "developer", "text": "note" },
            { "role": "user", "text": "Oi" },
        ]});
        assert!(drop_developer_items(&mut params));
        assert_eq!(
            params["initialItems"],
            json!([{ "role": "user", "text": "Oi" }])
        );
        assert!(!drop_developer_items(&mut params));
    }

    #[test]
    fn an_utterance_reported_by_both_sources_counts_once() {
        use UtteranceSource::{AppServer, DataChannel};
        let mut heard = Utterances::default();
        assert!(!heard.is_repeat(DataChannel, "user", "sim"));
        assert!(heard.is_repeat(AppServer, "user", "sim"));
        // Said again: a new utterance, whichever source reports it first.
        assert!(!heard.is_repeat(AppServer, "user", "sim"));
        assert!(!heard.is_repeat(AppServer, "assistant", "sim"));
        assert!(heard.is_repeat(DataChannel, "user", "sim"));
        // One source alone never hides anything.
        assert!(!heard.is_repeat(DataChannel, "user", "sim"));
        assert!(!heard.is_repeat(DataChannel, "user", "sim"));
    }

    #[test]
    fn utterances_pair_by_words_and_only_while_fresh() {
        use UtteranceSource::{AppServer, DataChannel};
        let mut heard = Utterances::default();
        assert!(!heard.is_repeat(DataChannel, "user", "Sim, pode mandar."));
        assert!(heard.is_repeat(AppServer, "user", "sim pode mandar"));
        assert!(!heard.is_repeat(DataChannel, "user", "?"));
        assert!(!heard.is_repeat(AppServer, "user", "!"));

        // The other report never came, and the user says it again a little later.
        let mut heard = Utterances::default();
        assert!(!heard.is_repeat(DataChannel, "user", "sim"));
        heard.unpaired[0].3 -= UTTERANCE_REPEAT_WINDOW;
        assert!(!heard.is_repeat(AppServer, "user", "sim"));
    }

    #[test]
    fn pauses_in_a_burst_count_towards_the_end_of_speech() {
        let ms = Duration::from_millis;
        let mut speech = BotSpeech::default();
        assert!(!speech.queue(ms(100), false), "idle silence is dropped");
        assert!(speech.over_at.is_none());

        // Delivered at once: 0.5 s of speech, a 0.4 s pause, 0.5 s of speech, a long silence.
        let start = tokio::time::Instant::now();
        assert!(speech.queue(ms(500), true));
        for _ in 0..4 {
            assert!(speech.queue(ms(100), false));
        }
        assert!(speech.queue(ms(500), true));
        let tail = (0..50).filter(|_| speech.queue(ms(100), false)).count();

        let over = speech.over_at.unwrap() - start;
        assert!(over >= ms(1_400) + BOT_SPEECH_HANGOVER, "{over:?}");
        assert!(over < ms(1_600) + BOT_SPEECH_HANGOVER, "{over:?}");
        assert_eq!(tail, 7, "only the hangover is played after her last word");
    }

    fn os(pairs: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        pairs
            .iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v)))
            .collect()
    }

    fn snapshot(
        fetched: i64,
        weekly: Option<u32>,
        allowed: Option<bool>,
    ) -> CodexRateLimitSnapshot {
        CodexRateLimitSnapshot {
            plan_type: None,
            ordinary_usage_allowed: allowed,
            primary_used_pct: None,
            primary_resets_at: None,
            secondary_used_pct: weekly,
            secondary_resets_at: None,
            fetched_at_epoch_secs: Some(fetched),
        }
    }

    fn meter() -> (tempfile::TempDir, VoiceMeter) {
        let tmp = tempfile::TempDir::new().unwrap();
        let meter = VoiceMeter::open(&tmp.path().join("m.sqlite3")).unwrap();
        (tmp, meter)
    }

    #[test]
    fn child_env_keeps_only_the_allowlist_plus_configured_codex_home() {
        let cfg = CodexLiveConfig {
            enabled: true,
            codex_home: Some(PathBuf::from("/srv/isolated-home")),
            ..CodexLiveConfig::default()
        };
        let parent = os(&[
            ("PATH", "/usr/bin"),
            ("HOME", "/home/u"),
            ("USER", "u"),
            ("LANG", "C.UTF-8"),
            ("LC_ALL", "C.UTF-8"),
            ("TMPDIR", "/tmp"),
            ("SSL_CERT_FILE", "/etc/ssl/cert.pem"),
            ("SSL_CERT_DIR", "/etc/ssl/certs"),
            ("GEMINI_API_KEY", "secret-1"),
            ("AGENTTALK_GEMINI_API_KEY", "secret-2"),
            ("GOOGLE_APPLICATION_CREDENTIALS", "/x/sa.json"),
            ("OPENAI_API_KEY", "secret-3"),
            ("CODEX_API_KEY", "secret-4"),
            ("AGENTTALK_TOKEN_VOICE", "secret-5"),
            ("CODEX_HOME", "/home/u/.codex"),
        ]);
        let env: HashMap<String, String> = sanitized_child_env(&cfg, parent)
            .into_iter()
            .map(|(k, v)| (k.into_string().unwrap(), v.into_string().unwrap()))
            .collect();

        let mut keys: Vec<&str> = env.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                "CODEX_HOME",
                "HOME",
                "LANG",
                "LC_ALL",
                "PATH",
                "SSL_CERT_DIR",
                "SSL_CERT_FILE",
                "TMPDIR",
                "USER"
            ]
        );
        assert_eq!(
            env["CODEX_HOME"], "/srv/isolated-home",
            "config wins over the parent's value"
        );
    }

    #[test]
    fn child_env_has_no_codex_home_when_none_configured() {
        let cfg = CodexLiveConfig::default();
        let env = sanitized_child_env(
            &cfg,
            os(&[("CODEX_HOME", "/home/u/.codex"), ("PATH", "/bin")]),
        );
        assert_eq!(env, os(&[("PATH", "/bin")]));
    }

    #[test]
    fn realtime_start_instructions_are_not_droppable_but_prompt_is() {
        assert!(droppable_fields_for("realtimestartinstructions").is_none());
        assert!(droppable_fields_for("clientmanagedhandoffs").is_none());
        assert_eq!(droppable_fields_for("prompt"), Some(&["prompt"][..]));
        assert_eq!(
            droppable_fields_for("delegationackfiller"),
            Some(&["delegationAckFiller"][..])
        );
    }

    #[test]
    fn quota_guard_fails_closed_without_a_fresh_snapshot() {
        let (_tmp, meter) = meter();
        let cfg = CodexLiveConfig {
            enabled: true,
            rate_limit_poll_seconds: 60,
            ..CodexLiveConfig::default()
        };
        let now = 1_000_000;
        let reason = |d: CodexQuotaDecision| match d {
            CodexQuotaDecision::Blocked { reason, .. } => reason,
            CodexQuotaDecision::Allowed => "allowed".to_string(),
        };

        // Nothing cached.
        assert_eq!(
            reason(evaluate_codex_quota_at(&cfg, &meter, 0.0, now)),
            "codex_rate_limits_unavailable"
        );
        // Stale (older than 2x the poll interval).
        meter.update_codex_rate_limits(snapshot(now - 121, Some(10), Some(true)));
        assert_eq!(
            reason(evaluate_codex_quota_at(&cfg, &meter, 0.0, now)),
            "codex_rate_limits_unavailable"
        );
        // Fresh and under the limits.
        meter.update_codex_rate_limits(snapshot(now - 30, Some(10), Some(true)));
        assert_eq!(
            reason(evaluate_codex_quota_at(&cfg, &meter, 0.0, now)),
            "allowed"
        );
        // Fresh but weekly quota exhausted / usage disallowed.
        meter.update_codex_rate_limits(snapshot(now - 30, Some(90), Some(true)));
        assert_eq!(
            reason(evaluate_codex_quota_at(&cfg, &meter, 0.0, now)),
            "codex_weekly_quota_guard"
        );
        meter.update_codex_rate_limits(snapshot(now - 30, Some(10), Some(false)));
        assert_eq!(
            reason(evaluate_codex_quota_at(&cfg, &meter, 0.0, now)),
            "codex_usage_disallowed"
        );
    }

    #[test]
    fn partial_rate_limit_update_keeps_previous_block_and_percentages() {
        let prev = CodexRateLimitSnapshot {
            ordinary_usage_allowed: Some(false),
            secondary_used_pct: Some(91),
            secondary_resets_at: Some(1_800_500_000),
            plan_type: Some("plus".into()),
            ..CodexRateLimitSnapshot::default()
        };
        // `account/rateLimits/updated` that only carries the primary window.
        let update = json!({ "rateLimits": { "primary": { "usedPercent": 12, "resetsAt": 5 } } });
        let merged = parse_rate_limits_response_with_prev(&update, Some(&prev));
        assert_eq!(merged.ordinary_usage_allowed, Some(false));
        assert_eq!(merged.secondary_used_pct, Some(91));
        assert_eq!(merged.secondary_resets_at, Some(1_800_500_000));
        assert_eq!(merged.plan_type.as_deref(), Some("plus"));
        assert_eq!(merged.primary_used_pct, Some(12));

        // Explicit values always win, and without history nothing is invented.
        let explicit = json!({
            "ordinaryUsageAllowed": true,
            "rateLimits": { "secondary": { "usedPercent": 3 } }
        });
        let m2 = parse_rate_limits_response_with_prev(&explicit, Some(&prev));
        assert_eq!(m2.ordinary_usage_allowed, Some(true));
        assert_eq!(m2.secondary_used_pct, Some(3));
        let m3 = parse_rate_limits_response(&update);
        assert_eq!(m3.ordinary_usage_allowed, None);
        assert_eq!(m3.secondary_used_pct, None);
    }

    #[test]
    fn session_usage_counts_only_the_unpersisted_delta() {
        let (_tmp, meter) = meter();
        let mut usage = SessionUsage::new();
        usage.audio_ms = 90_000;
        // MAX(audio, wall): audio dominates here.
        assert!((usage.unpersisted_minutes() - 1.5).abs() < 0.05);

        usage.persist(&meter, "s1").unwrap();
        let stored = meter.codex_voice_usage().unwrap().rolling_5h_minutes;
        assert!((stored - 1.5).abs() < 0.05, "stored {stored}");
        assert!(
            usage.unpersisted_minutes() < 0.05,
            "persisted time must not be counted twice"
        );

        usage.audio_ms = 150_000;
        assert!((usage.unpersisted_minutes() - 1.0).abs() < 0.05);
    }

    #[tokio::test]
    async fn cancelled_delegation_results_are_stale() {
        let live = CancellationToken::new();
        let done = |cancel: CancellationToken| DelegationDone {
            item_id: "i".into(),
            response_text: String::new(),
            needs_confirmation: false,
            via_oai_dc: true,
            cancel,
        };
        assert!(!delegation_done_is_stale(&done(live.clone())));
        live.cancel();
        assert!(delegation_done_is_stale(&done(live)));
    }

    #[test]
    fn utterances_marks_paired_repeat_consumed_by_strong_confirmation() {
        let mut u = Utterances::default();
        assert_eq!(
            u.check_repeat(UtteranceSource::AppServer, "user", "zebra azul."),
            (false, false)
        );
        u.mark_last_consumed_by_strong();
        // Paired WebRTC duplicate arrives without punctuation and must report consumed_by_strong.
        assert_eq!(
            u.check_repeat(UtteranceSource::DataChannel, "user", "zebra azul"),
            (true, true)
        );
        // A later deliberate utterance of the same words is treated as fresh.
        assert_eq!(
            u.check_repeat(UtteranceSource::AppServer, "user", "zebra azul"),
            (false, false)
        );
    }
}
