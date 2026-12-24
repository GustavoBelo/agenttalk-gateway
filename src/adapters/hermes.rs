//! Hermes Agent adapter supporting CLI (`stream-json`, local or SSH) and HTTP API.

use std::env;
use std::future::Future;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::adapters::{
    AdapterError, AgentAdapter, ConfirmRequest, TurnEvent, TurnRequest, TurnResult,
};
use crate::config::{AgentConfig, HermesTransport};
use crate::policy::Sensitivity;

const REMOTE_PATH_PREFIX: &str =
    r#"export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; "#;
const APPROVAL_POST_TIMEOUT: Duration = Duration::from_secs(10);
const STRONG_APPROVAL_PREFIX: &str = "[strong] ";

pub struct HermesAdapter {
    config: AgentConfig,
    http: reqwest::Client,
}

impl HermesAdapter {
    pub fn new(config: AgentConfig) -> Self {
        Self {
            config,
            http: reqwest::Client::new(),
        }
    }

    fn select_toolsets(&self, sensitivity: Sensitivity) -> &[String] {
        match sensitivity {
            Sensitivity::Personal => &self.config.personal_read_toolsets,
            Sensitivity::General => &self.config.general_toolsets,
        }
    }

    /// Build the isolated Hermes CLI invocation (`program`, `args`) for one turn.
    pub fn build_cli_command(&self, request: &TurnRequest) -> (String, Vec<String>) {
        let mut args = vec![
            self.config.hermes_bin.clone(),
            "-p".into(),
            self.config.profile.clone(),
            "chat".into(),
            "--query-file".into(),
            "-".into(),
            "--oneshot".into(),
            "--format".into(),
            "stream-json".into(),
            "--source".into(),
            "cli".into(),
        ];

        if let Some(ref sid) = request.backend_session_id {
            args.push("--resume".into());
            args.push(sid.clone());
        } else {
            let label = format!(
                "{}-{}-{}",
                self.config.source_prefix, request.channel, request.session_id
            );
            args.push("--continue".into());
            args.push(label);
            args.push("--create-if-missing".into());
        }

        let toolsets = self.select_toolsets(request.sensitivity);
        if !toolsets.is_empty() {
            args.push("-t".into());
            args.push(toolsets.join(","));
        }
        // Model-by-need: a "deep" delegation gets the stronger model when one is configured.
        let reasoning = self.config.reasoning_for(request.depth);
        if !reasoning.is_empty() {
            args.push("--reasoning".into());
            args.push(reasoning.to_string());
        }
        let model = self.config.model_for(request.depth);
        if !model.is_empty() {
            args.push("-m".into());
            args.push(model.to_string());
        }

        if !self.config.ssh_host.is_empty() {
            let quoted = args
                .iter()
                .map(|a| shell_quote(a))
                .collect::<Vec<_>>()
                .join(" ");
            let remote_cmd = format!("{REMOTE_PATH_PREFIX}exec {quoted}");
            return (
                "ssh".into(),
                vec![
                    "-o".into(),
                    "BatchMode=yes".into(),
                    "-o".into(),
                    "ConnectTimeout=10".into(),
                    self.config.ssh_host.clone(),
                    remote_cmd,
                ],
            );
        }

        let program = args.remove(0);
        (program, args)
    }

    async fn run_cli_turn(
        &self,
        request: TurnRequest,
        cancel: CancellationToken,
        events_tx: Option<mpsc::Sender<TurnEvent>>,
    ) -> Result<TurnResult, AdapterError> {
        let (program, args) = self.build_cli_command(&request);
        let mut cmd = Command::new(&program);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| AdapterError(format!("Failed to launch Hermes CLI: {e}")))?;

        if let Some(mut stdin) = child.stdin.take() {
            let prompt_bytes = request.prompt.as_bytes().to_vec();
            tokio::spawn(async move {
                let _ = stdin.write_all(&prompt_bytes).await;
                let _ = stdin.shutdown().await;
            });
        }

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AdapterError("Missing Hermes stdout pipe".into()))?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or_else(|| AdapterError("Missing Hermes stderr pipe".into()))?;

        let stderr_task = tokio::spawn(async move {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf).await;
            buf
        });

        let mut lines = BufReader::new(stdout).lines();
        let mut backend_session_id = request.backend_session_id.clone();
        let mut streamed_chunks = Vec::new();
        let mut result_text: Option<String> = None;
        let mut result_error: Option<String> = None;
        let mut result_exit_code: Option<i64> = None;

        let timeout = Duration::from_secs_f64(request.timeout_seconds);
        let deadline = tokio::time::sleep(timeout);
        tokio::pin!(deadline);

        let mut timed_out = false;
        let mut interrupted = false;

        loop {
            tokio::select! {
                _ = cancel.cancelled() => {
                    interrupted = true;
                    let _ = child.kill().await;
                    break;
                }
                _ = &mut deadline => {
                    timed_out = true;
                    let _ = child.kill().await;
                    break;
                }
                line_res = lines.next_line() => {
                    match line_res {
                        Ok(Some(raw_line)) => {
                            let line = raw_line.trim();
                            if !line.starts_with('{') {
                                continue;
                            }
                            let Ok(event) = serde_json::from_str::<Value>(line) else {
                                continue;
                            };
                            let Some(etype) = event.get("type").and_then(Value::as_str) else {
                                continue;
                            };
                            match etype {
                                "system" if event.get("subtype").and_then(Value::as_str) == Some("init") => {
                                    if let Some(sid) = event.get("session_id").and_then(Value::as_str) {
                                        let trimmed = sid.trim();
                                        if !trimmed.is_empty() {
                                            backend_session_id = Some(trimmed.to_string());
                                        }
                                    }
                                }
                                "text" => {
                                    if let Some(chunk) = event.get("text").and_then(Value::as_str)
                                        && !chunk.is_empty()
                                    {
                                        streamed_chunks.push(chunk.to_string());
                                        if let Some(tx) = &events_tx {
                                            let _ = tx
                                                .send(TurnEvent {
                                                    event_type: "text.delta",
                                                    payload: json!({ "text": chunk }),
                                                })
                                                .await;
                                        }
                                    }
                                }
                                "tool_use" => {
                                    let tool_name = event
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("unknown");
                                    if let Some(tx) = &events_tx {
                                        // Redact raw tool arguments on the wire; expose only the tool name.
                                        let _ = tx
                                            .send(TurnEvent {
                                                event_type: "tool.started",
                                                payload: json!({ "tool": tool_name }),
                                            })
                                            .await;
                                    }
                                }
                                "result" => {
                                    if let Some(sid) = event.get("session_id").and_then(Value::as_str) {
                                        let trimmed = sid.trim();
                                        if !trimmed.is_empty() {
                                            backend_session_id = Some(trimmed.to_string());
                                        }
                                    }
                                    if let Some(text) = event.get("text").and_then(Value::as_str) {
                                        result_text = Some(text.to_string());
                                    }
                                    if let Some(code) = event.get("exit_code").and_then(Value::as_i64) {
                                        result_exit_code = Some(code);
                                    }
                                    if let Some(err) = event.get("error").and_then(Value::as_str)
                                        && !err.is_empty()
                                    {
                                        result_error = Some(err.to_string());
                                    }
                                }
                                _ => {}
                            }
                        }
                        Ok(None) => break,
                        Err(_) => break,
                    }
                }
            }
        }

        let status_code = child
            .wait()
            .await
            .ok()
            .and_then(|s| s.code())
            .map(i64::from)
            .unwrap_or(-1);
        let stderr_text = if interrupted || timed_out || cancel.is_cancelled() {
            stderr_task.abort();
            String::new()
        } else {
            stderr_task.await.unwrap_or_default()
        };
        if backend_session_id.is_none() {
            backend_session_id = extract_stderr_session_id(&stderr_text);
        }

        let partial = result_text.unwrap_or_else(|| streamed_chunks.join(""));
        if interrupted || cancel.is_cancelled() {
            return Ok(TurnResult {
                text: partial.trim().to_string(),
                backend_session_id,
                interrupted: true,
                status: "interrupted",
            });
        }
        if timed_out {
            return Err(AdapterError(format!(
                "Hermes turn timed out after {:.0}s.",
                request.timeout_seconds
            )));
        }

        let effective_exit = result_exit_code.unwrap_or(status_code);
        if effective_exit != 0 || result_error.is_some() {
            let detail = result_error
                .or_else(|| first_error_line(&stderr_text))
                .unwrap_or_else(|| format!("exit code {effective_exit}"));
            return Err(AdapterError(format!("Hermes CLI error: {detail}")));
        }

        Ok(TurnResult {
            text: partial.trim().to_string(),
            backend_session_id,
            interrupted: false,
            status: "completed",
        })
    }

    async fn run_http_turn(
        &self,
        request: TurnRequest,
        cancel: CancellationToken,
        events_tx: Option<mpsc::Sender<TurnEvent>>,
    ) -> Result<TurnResult, AdapterError> {
        if self.config.base_url.is_empty() {
            return Err(AdapterError(
                "Hermes HTTP transport requires base_url.".into(),
            ));
        }

        let prefix = if self.config.profile != "default" {
            format!("/p/{}", self.config.profile)
        } else {
            String::new()
        };
        let url = format!("{}{prefix}/v1/chat/completions", self.config.base_url);

        let mut req = self.http.post(&url);

        let api_key = if !self.config.api_key.is_empty() {
            self.config.api_key.clone()
        } else if !self.config.api_key_env.is_empty() {
            env::var(&self.config.api_key_env).unwrap_or_default()
        } else {
            String::new()
        };
        if !api_key.is_empty() {
            req = req.bearer_auth(&api_key);
        }
        if let Some(ref sid) = request.backend_session_id {
            req = req.header("X-Hermes-Session-Id", sid);
        }

        // Streaming on purpose: Hermes interrupts the agent when a streaming client disconnects,
        // but keeps a non-streaming run going to the end, and its session queues every later
        // request behind that run. Dropping the stream on cancel or timeout is what stops it.
        let mut body = json!({
            "messages": [{ "role": "user", "content": request.prompt }],
            "stream": true,
        });
        let model = self.config.model_for(request.depth);
        if !model.is_empty() {
            body["model"] = json!(model);
        }

        let mut remaining = Duration::from_secs_f64(request.timeout_seconds.max(0.0));
        let connect_started = Instant::now();
        let resp = tokio::select! {
            res = req.json(&body).send() => {
                res.map_err(|e| AdapterError(format!("Hermes HTTP connection failed: {e}")))?
            }
            _ = cancel.cancelled() => {
                return Ok(TurnResult {
                    text: String::new(),
                    backend_session_id: request.backend_session_id,
                    interrupted: true,
                    status: "interrupted",
                });
            }
            _ = tokio::time::sleep(remaining) => {
                return Err(AdapterError(format!(
                    "Hermes turn timed out after {:.0}s.",
                    request.timeout_seconds
                )));
            }
        };
        remaining = remaining.saturating_sub(connect_started.elapsed());

        let status = resp.status();
        // Filled as soon as the headers arrive, so a cancel still keeps a new session's id.
        let returned_sid = resp
            .headers()
            .get("X-Hermes-Session-Id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .or(request.backend_session_id);
        if !status.is_success() {
            return Err(AdapterError(format!("Hermes HTTP {status}")));
        }

        let approval_ctx = ApprovalPostContext {
            http: self.http.clone(),
            base_url: self.config.base_url.clone(),
            prefix,
            api_key,
        };
        let Some(text) = read_streamed_reply(
            resp,
            remaining,
            request.timeout_seconds,
            request.confirm,
            approval_ctx,
            &cancel,
        )
        .await?
        else {
            return Ok(TurnResult {
                text: String::new(),
                backend_session_id: returned_sid,
                interrupted: true,
                status: "interrupted",
            });
        };

        if let Some(tx) = &events_tx
            && !text.is_empty()
        {
            let _ = tx
                .send(TurnEvent {
                    event_type: "text.delta",
                    payload: json!({ "text": text }),
                })
                .await;
        }

        Ok(TurnResult {
            text,
            backend_session_id: returned_sid,
            interrupted: false,
            status: "completed",
        })
    }
}

#[derive(Clone)]
struct ApprovalMeta {
    run_id: String,
    request_id: String,
    execution_generation: Option<Value>,
}

#[derive(Clone)]
struct ApprovalPostContext {
    http: reqwest::Client,
    base_url: String,
    prefix: String,
    api_key: String,
}

/// Denies whatever is still unanswered when the turn is abandoned. Hermes keeps a run blocked on
/// its approval long after the stream is gone, which holds a run slot and its own restart.
struct UnansweredApprovals {
    ctx: ApprovalPostContext,
    open: Vec<ApprovalMeta>,
}

impl Drop for UnansweredApprovals {
    fn drop(&mut self) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        for meta in self.open.drain(..) {
            let ctx = self.ctx.clone();
            // Best effort: if this fails Hermes still denies on its own timeout.
            runtime.spawn(async move { post_approval(ctx, meta, false).await });
        }
    }
}

/// Posts the decision to Hermes with a bounded timeout so a hung backend cannot leak a task.
async fn post_approval(
    ctx: ApprovalPostContext,
    meta: ApprovalMeta,
    approved: bool,
) -> Result<(), AdapterError> {
    let url = format!(
        "{}{}/v1/runs/{}/approval",
        ctx.base_url, ctx.prefix, meta.run_id
    );
    let mut body = serde_json::Map::new();
    body.insert("request_id".into(), json!(&meta.request_id));
    if let Some(exec_gen) = meta.execution_generation {
        body.insert("execution_generation".into(), exec_gen);
    }
    body.insert(
        "choice".into(),
        json!(if approved { "once" } else { "deny" }),
    );

    let mut req = ctx.http.post(&url).timeout(APPROVAL_POST_TIMEOUT);
    if !ctx.api_key.is_empty() {
        req = req.bearer_auth(&ctx.api_key);
    }
    let resp = req
        .json(&Value::Object(body))
        .send()
        .await
        .map_err(|e| AdapterError(format!("Hermes approval POST failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(AdapterError(format!(
            "Hermes approval POST returned HTTP {}",
            resp.status()
        )));
    }
    Ok(())
}

fn parse_approval_request(data: &str) -> Result<(ApprovalMeta, String, bool), AdapterError> {
    let frame: Value = serde_json::from_str(data)
        .map_err(|e| AdapterError(format!("Malformed Hermes approval.request event: {e}")))?;
    let run_id = frame
        .get("run_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && !s.contains('/')
                && !s.contains('?')
                && !s.contains('#')
                && !s.contains("..")
        })
        .ok_or_else(|| AdapterError("Hermes approval.request missing valid run_id.".into()))?
        .to_string();
    let request_id = frame
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AdapterError("Hermes approval.request missing request_id.".into()))?
        .to_string();
    let execution_generation = frame
        .get("execution_generation")
        .filter(|v| !v.is_null())
        .cloned();
    let raw_desc = frame
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            frame
                .get("command")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("");
    let (strong, stripped) = match raw_desc.strip_prefix(STRONG_APPROVAL_PREFIX) {
        Some(rest) => (true, rest.trim()),
        None => (false, raw_desc),
    };
    let description: String = stripped.chars().take(200).collect();
    Ok((
        ApprovalMeta {
            run_id,
            request_id,
            execution_generation,
        },
        description,
        strong,
    ))
}

async fn sleep_until_opt(deadline: Option<Instant>) {
    match deadline {
        Some(d) => tokio::time::sleep_until(d).await,
        None => std::future::pending().await,
    }
}

/// Gathers streamed `chat.completion.chunk` deltas into the final reply while handling any
/// `approval.request` events inline. Returns `Ok(None)` when cancelled.
///
/// Time spent waiting for a human confirmation does not burn `remaining_budget`, so a user taking
/// a minute to confirm does not time out a turn with a shorter backend timeout.
async fn read_streamed_reply(
    mut resp: reqwest::Response,
    mut remaining_budget: Duration,
    timeout_seconds: f64,
    confirm_tx: Option<mpsc::Sender<ConfirmRequest>>,
    approval_ctx: ApprovalPostContext,
    cancel: &CancellationToken,
) -> Result<Option<String>, AdapterError> {
    type WaitingFut = Pin<Box<dyn Future<Output = (ApprovalMeta, bool)> + Send>>;
    type PostingHandle = tokio::task::JoinHandle<(bool, Result<(), AdapterError>)>;

    let mut waiting_replies: FuturesUnordered<WaitingFut> = FuturesUnordered::new();
    let mut posting_replies: FuturesUnordered<PostingHandle> = FuturesUnordered::new();
    let mut unanswered = UnansweredApprovals {
        ctx: approval_ctx.clone(),
        open: Vec::new(),
    };
    // Once a decision is made, detach the POST into its own task and remove it from `open` so a
    // stream cancel cannot drop the POST or race a contradictory deny from `Drop`.
    let spawn_post = |unanswered: &mut UnansweredApprovals,
                      posting_replies: &mut FuturesUnordered<PostingHandle>,
                      ctx: ApprovalPostContext,
                      meta: ApprovalMeta,
                      approved: bool| {
        unanswered.open.retain(|m| m.request_id != meta.request_id);
        posting_replies.push(tokio::spawn(async move {
            (approved, post_approval(ctx, meta, approved).await)
        }));
    };
    let mut timer_started: Option<Instant> = None;

    let mut pending: Vec<u8> = Vec::new();
    let mut text = String::new();
    let mut event: Option<String> = None;
    let mut finished = false;
    let mut eof = false;

    'read: loop {
        if !eof {
            if waiting_replies.is_empty() {
                if timer_started.is_none() {
                    timer_started = Some(Instant::now());
                }
            } else if let Some(started) = timer_started.take() {
                remaining_budget = remaining_budget.saturating_sub(started.elapsed());
            }
            let deadline = timer_started.map(|s| s + remaining_budget);

            tokio::select! {
                _ = cancel.cancelled() => return Ok(None),
                _ = sleep_until_opt(deadline), if deadline.is_some() => {
                    return Err(AdapterError(format!(
                        "Hermes turn timed out after {:.0}s.",
                        timeout_seconds
                    )));
                }
                Some((meta, approved)) = waiting_replies.next(), if !waiting_replies.is_empty() => {
                    spawn_post(&mut unanswered, &mut posting_replies, approval_ctx.clone(), meta, approved);
                    continue 'read;
                }
                Some(join_res) = posting_replies.next(), if !posting_replies.is_empty() => {
                    let (approved, post_res) = join_res
                        .map_err(|e| AdapterError(format!("Hermes approval POST task failed: {e}")))?;
                    if let Err(err) = post_res && approved {
                        return Err(err);
                    }
                    continue 'read;
                }
                chunk_res = resp.chunk() => {
                    match chunk_res
                        .map_err(|e| AdapterError(format!("Hermes HTTP stream failed: {e}")))?
                    {
                        Some(chunk) => pending.extend_from_slice(&chunk),
                        None => {
                            eof = true;
                            pending.push(b'\n');
                        }
                    }
                }
            }
        }
        while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = pending.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim();
            if line.is_empty() {
                event = None;
                continue;
            }
            if let Some(name) = line.strip_prefix("event:") {
                event = Some(name.trim().to_string());
                continue;
            }
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            // Text streamed before a tool call is the agent narrating its next step; the
            // non-streaming reply carried only the final message, so keep just that.
            if event.as_deref() == Some("hermes.tool.progress") {
                text.clear();
                continue;
            }
            if event.as_deref() == Some("approval.request") {
                text.clear();
                let (meta, description, strong) = parse_approval_request(data)?;
                if let Some(tx) = confirm_tx.clone() {
                    unanswered.open.push(meta.clone());
                    if let Some(started) = timer_started.take() {
                        remaining_budget = remaining_budget.saturating_sub(started.elapsed());
                    }
                    let id = meta.request_id.clone();
                    waiting_replies.push(Box::pin(async move {
                        let (reply_tx, reply_rx) = oneshot::channel();
                        let approved = match tx
                            .send(ConfirmRequest {
                                id,
                                description,
                                strong,
                                reply: reply_tx,
                            })
                            .await
                        {
                            Ok(()) => reply_rx.await.unwrap_or(false),
                            Err(_) => false,
                        };
                        (meta, approved)
                    }));
                } else {
                    spawn_post(
                        &mut unanswered,
                        &mut posting_replies,
                        approval_ctx.clone(),
                        meta,
                        false,
                    );
                }
                continue;
            }
            if event.is_some() {
                continue;
            }
            if data == "[DONE]" {
                finished = true;
                unanswered.open.clear();
                break 'read;
            }
            let Ok(frame) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(err) = frame.get("error").filter(|v| !v.is_null()) {
                let detail = err
                    .get("message")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| err.to_string());
                return Err(AdapterError(format!("Hermes HTTP error: {detail}")));
            }
            if let Some(delta) = frame
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
            {
                text.push_str(delta);
            }
            if frame
                .pointer("/choices/0/finish_reason")
                .is_some_and(|r| !r.is_null())
            {
                finished = true;
            }
        }
        if eof {
            break;
        }
    }

    if let Some(started) = timer_started.take() {
        remaining_budget = remaining_budget.saturating_sub(started.elapsed());
    }
    // Fail closed if an approval POST errored just as the stream closed.
    if !posting_replies.is_empty() {
        let drain_deadline = Instant::now() + remaining_budget;
        while !posting_replies.is_empty() {
            tokio::select! {
                _ = cancel.cancelled() => return Ok(None),
                _ = tokio::time::sleep_until(drain_deadline) => {
                    return Err(AdapterError(format!(
                        "Hermes turn timed out after {:.0}s.",
                        timeout_seconds
                    )));
                }
                res = posting_replies.next() => {
                    if let Some(join_res) = res {
                        let (approved, post_res) = join_res
                            .map_err(|e| AdapterError(format!("Hermes approval POST task failed: {e}")))?;
                        if let Err(err) = post_res && approved {
                            return Err(err);
                        }
                    }
                }
            }
        }
    }

    // A stream cut short would otherwise pass off a half answer, or nothing, as complete.
    if !finished {
        return Err(AdapterError(
            "Hermes stream ended before the reply was complete.".into(),
        ));
    }
    unanswered.open.clear();
    Ok(Some(text.trim().to_string()))
}

#[async_trait]
impl AgentAdapter for HermesAdapter {
    fn supports_interrupt(&self) -> bool {
        // Both transports stop the backend run: CLI kills the process, HTTP drops the stream.
        true
    }

    async fn run_turn(
        &self,
        request: TurnRequest,
        cancel: CancellationToken,
        events_tx: Option<mpsc::Sender<TurnEvent>>,
    ) -> Result<TurnResult, AdapterError> {
        match self.config.transport {
            HermesTransport::Cli => self.run_cli_turn(request, cancel, events_tx).await,
            HermesTransport::Http => self.run_http_turn(request, cancel, events_tx).await,
        }
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b':' | b',')
        })
    {
        return s.to_string();
    }
    format!("'{}'", s.replace('\'', r#"'\''"#))
}

fn extract_stderr_session_id(stderr_text: &str) -> Option<String> {
    for line in stderr_text.lines().rev() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("session_id:") {
            let sid = rest.trim();
            if !sid.is_empty() {
                return Some(sid.to_string());
            }
        }
    }
    None
}

fn first_error_line(stderr_text: &str) -> Option<String> {
    for line in stderr_text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with("session_id:") {
            return Some(trimmed.chars().take(240).collect());
        }
    }
    None
}
