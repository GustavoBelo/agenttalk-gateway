//! The Hermes HTTP transport must stop a backend run it gives up on: Hermes only interrupts a
//! streaming request when the client disconnects, so cancel and timeout must drop the stream.

use std::time::{Duration, Instant};

use agenttalk_gateway::adapters::hermes::HermesAdapter;
use agenttalk_gateway::adapters::{AgentAdapter, ConfirmRequest, TurnRequest};
use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, DelegationDepth, HermesTransport,
};
use agenttalk_gateway::policy::Sensitivity;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

fn http_agent(base_url: String) -> AgentConfig {
    AgentConfig {
        name: "assistant".into(),
        adapter: AdapterKind::Hermes,
        transport: HermesTransport::Http,
        profile: "default".into(),
        ssh_host: String::new(),
        hermes_bin: "hermes".into(),
        source_prefix: "agenttalk".into(),
        general_toolsets: vec![],
        personal_read_toolsets: vec![],
        read_only_guardrail: false,
        reasoning: String::new(),
        model: String::new(),
        base_url,
        api_key_env: String::new(),
        api_key: String::new(),
        supports_interrupt: true,
        mock_delay_ms: 0,
        models: AgentModelsConfig::default(),
        voice: AgentVoiceConfig::default(),
    }
}

fn turn(timeout_seconds: f64) -> TurnRequest {
    TurnRequest {
        turn_id: "turn_1".into(),
        session_id: "sess_1".into(),
        channel: "voice".into(),
        prompt: "previsão do tempo".into(),
        raw_user_text: "previsão do tempo".into(),
        sensitivity: Sensitivity::General,
        backend_session_id: Some("hs_old".into()),
        timeout_seconds,
        depth: DelegationDepth::Quick,
        confirm: None,
    }
}

/// Reads one HTTP request and returns its body.
async fn read_request(sock: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = sock.read(&mut tmp).await.expect("read request");
        assert!(n > 0, "client closed before sending the request");
        buf.extend_from_slice(&tmp[..n]);
        let text = String::from_utf8_lossy(&buf).to_string();
        if let Some(head_end) = text.find("\r\n\r\n") {
            let len = text[..head_end]
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            if buf.len() >= head_end + 4 + len {
                return text[head_end + 4..].to_string();
            }
        }
    }
}

const SSE_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
X-Hermes-Session-Id: hs_new\r\nConnection: close\r\n\r\n";

fn delta(text: &str) -> String {
    format!(
        "data: {}\n\n",
        serde_json::json!({"choices": [{"index": 0, "delta": {"content": text}}]})
    )
}

#[tokio::test]
async fn keeps_only_the_final_message_and_the_session_id() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (body_tx, body_rx) = oneshot::channel();
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let _ = body_tx.send(read_request(&mut sock).await);
        let tool = "event: hermes.tool.progress\ndata: {\"tool\": \"terminal\", \"status\": \"running\"}\n\n";
        let reply = format!(
            "{SSE_HEAD}{}{tool}{}{}data: [DONE]\n\n",
            delta("Vou consultar a previsão."),
            delta("Vai chover "),
            delta("na terça.")
        );
        sock.write_all(reply.as_bytes()).await.unwrap();
    });

    let adapter = HermesAdapter::new(http_agent(base));
    let res = adapter
        .run_turn(turn(10.0), CancellationToken::new(), None)
        .await
        .expect("turn");
    assert_eq!(res.text, "Vai chover na terça.");
    assert_eq!(res.backend_session_id.as_deref(), Some("hs_new"));
    assert!(!res.interrupted);
    let body: serde_json::Value = serde_json::from_str(&body_rx.await.unwrap()).unwrap();
    assert_eq!(body["stream"], serde_json::json!(true));
}

/// Serves headers and one delta, then holds the stream open and reports when the client hangs up.
async fn stalled_backend() -> (String, oneshot::Receiver<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (gone_tx, gone_rx) = oneshot::channel();
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        read_request(&mut sock).await;
        let start = format!("{SSE_HEAD}{}", delta("Procurando"));
        sock.write_all(start.as_bytes()).await.unwrap();
        let mut tmp = [0u8; 64];
        while matches!(sock.read(&mut tmp).await, Ok(n) if n > 0) {}
        let _ = gone_tx.send(());
    });
    (base, gone_rx)
}

#[tokio::test]
async fn cancel_drops_the_stream_so_hermes_stops_the_run() {
    let (base, gone_rx) = stalled_backend().await;
    let adapter = HermesAdapter::new(http_agent(base));
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        trigger.cancel();
    });

    let started = Instant::now();
    let res = adapter
        .run_turn(turn(30.0), cancel, None)
        .await
        .expect("turn");
    assert!(res.interrupted);
    assert_eq!(res.status, "interrupted");
    assert!(started.elapsed() < Duration::from_secs(3));
    tokio::time::timeout(Duration::from_secs(3), gone_rx)
        .await
        .expect("backend saw the disconnect")
        .unwrap();
}

#[tokio::test]
async fn timeout_drops_the_stream_and_reports_it() {
    let (base, gone_rx) = stalled_backend().await;
    let adapter = HermesAdapter::new(http_agent(base));

    let started = Instant::now();
    let err = adapter
        .run_turn(turn(0.5), CancellationToken::new(), None)
        .await
        .expect_err("timed out");
    assert!(err.0.contains("timed out"), "{}", err.0);
    assert!(started.elapsed() < Duration::from_secs(3));
    tokio::time::timeout(Duration::from_secs(3), gone_rx)
        .await
        .expect("backend saw the disconnect")
        .unwrap();
}

#[tokio::test]
async fn cancel_on_a_new_session_keeps_the_assigned_session_id() {
    let (base, _gone_rx) = stalled_backend().await;
    let adapter = HermesAdapter::new(http_agent(base));
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        trigger.cancel();
    });
    let mut req = turn(30.0);
    req.backend_session_id = None;
    let res = adapter.run_turn(req, cancel, None).await.expect("turn");
    assert!(res.interrupted);
    assert_eq!(res.backend_session_id.as_deref(), Some("hs_new"));
}

/// Serves `body` after the SSE headers, then closes the connection.
async fn backend_sending(body: String) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        read_request(&mut sock).await;
        sock.write_all(format!("{SSE_HEAD}{body}").as_bytes())
            .await
            .unwrap();
    });
    base
}

#[tokio::test]
async fn a_stream_cut_before_the_final_chunk_is_an_error() {
    let base = backend_sending(delta("Metade da resp")).await;
    let adapter = HermesAdapter::new(http_agent(base));
    let err = adapter
        .run_turn(turn(10.0), CancellationToken::new(), None)
        .await
        .expect_err("incomplete stream");
    assert!(err.0.contains("ended before"), "{}", err.0);
}

#[tokio::test]
async fn a_null_error_field_and_a_final_chunk_without_done_complete_the_turn() {
    let chunk = serde_json::json!({"choices": [{"index": 0, "delta": {"content": "Pronto."}}], "error": null});
    let finish =
        serde_json::json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]});
    let base = backend_sending(format!("data: {chunk}\n\ndata: {finish}")).await;
    let adapter = HermesAdapter::new(http_agent(base));
    let res = adapter
        .run_turn(turn(10.0), CancellationToken::new(), None)
        .await
        .expect("turn");
    assert_eq!(res.text, "Pronto.");
    assert_eq!(res.status, "completed");
}

struct RawHttpRequest {
    request_line: String,
    headers: String,
    body: String,
}

async fn read_full_request(sock: &mut TcpStream) -> RawHttpRequest {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = sock.read(&mut tmp).await.expect("read request");
        assert!(n > 0, "client closed before sending the request");
        buf.extend_from_slice(&tmp[..n]);
        let text = String::from_utf8_lossy(&buf).to_string();
        if let Some(head_end) = text.find("\r\n\r\n") {
            let head = &text[..head_end];
            let len = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            if buf.len() >= head_end + 4 + len {
                let mut lines = head.lines();
                let request_line = lines.next().unwrap_or("").to_string();
                let headers = lines.collect::<Vec<_>>().join("\n");
                return RawHttpRequest {
                    request_line,
                    headers,
                    body: text[head_end + 4..head_end + 4 + len].to_string(),
                };
            }
        }
    }
}

/// Fake Hermes HTTP server that streams an `approval.request`, accepts the approval POST on a
/// second connection, and then resumes the SSE stream with `final_reply`.
async fn spawn_approval_server(
    approval_event: serde_json::Value,
    approval_status: &'static str,
    final_reply: &'static str,
) -> (String, oneshot::Receiver<RawHttpRequest>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (post_tx, post_rx) = oneshot::channel();
    tokio::spawn(async move {
        let (mut stream_sock, _) = listener.accept().await.unwrap();
        let _ = read_full_request(&mut stream_sock).await;
        let head_and_event = format!(
            "{SSE_HEAD}{}event: approval.request\ndata: {approval_event}\n\n",
            delta("Vou executar o comando.")
        );
        stream_sock
            .write_all(head_and_event.as_bytes())
            .await
            .unwrap();

        let (mut post_sock, _) = listener.accept().await.unwrap();
        let post_req = read_full_request(&mut post_sock).await;
        let _ = post_tx.send(post_req);
        let post_resp = format!(
            "HTTP/1.1 {approval_status}\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{{\"ok\":true}}"
        );
        post_sock.write_all(post_resp.as_bytes()).await.unwrap();
        drop(post_sock);

        let tail = format!("{}data: [DONE]\n\n", delta(final_reply));
        let _ = stream_sock.write_all(tail.as_bytes()).await;
    });
    (base, post_rx)
}

#[tokio::test]
async fn approval_approve_posts_exact_three_keys_and_returns_final_text() {
    let long_cmd = "x".repeat(250);
    let event = serde_json::json!({
        "event": "approval.request",
        "run_id": "chatcmpl-123",
        "request_id": "deadbeef",
        "execution_generation": 3,
        "command": long_cmd,
        "description": "  ",
        "choices": ["once", "deny", "session", "always"]
    });
    let (base, post_rx) = spawn_approval_server(event, "200 OK", "Ação concluída.").await;
    let mut cfg = http_agent(base);
    cfg.profile = "home".into();
    cfg.api_key = "secret-tok".into();
    let adapter = HermesAdapter::new(cfg);

    let (confirm_tx, mut confirm_rx) = mpsc::channel::<ConfirmRequest>(4);
    let mut req = turn(10.0);
    req.confirm = Some(confirm_tx);

    let handle = tokio::spawn(async move {
        adapter
            .run_turn(req, CancellationToken::new(), None)
            .await
            .expect("turn")
    });

    let c = confirm_rx.recv().await.expect("confirm request");
    assert_eq!(c.id, "deadbeef");
    assert_eq!(c.description.chars().count(), 200);
    c.reply.send(true).unwrap();

    let res = handle.await.unwrap();
    assert_eq!(res.text, "Ação concluída.");
    assert_eq!(res.backend_session_id.as_deref(), Some("hs_new"));

    let post = post_rx.await.unwrap();
    assert_eq!(
        post.request_line,
        "POST /p/home/v1/runs/chatcmpl-123/approval HTTP/1.1"
    );
    assert!(
        post.headers
            .to_ascii_lowercase()
            .contains("authorization: bearer secret-tok"),
        "{}",
        post.headers
    );
    let body: serde_json::Value = serde_json::from_str(&post.body).unwrap();
    let obj = body.as_object().unwrap();
    assert_eq!(obj.len(), 3, "exact keys only: {obj:?}");
    assert_eq!(obj["request_id"], "deadbeef");
    assert_eq!(obj["execution_generation"], 3);
    assert_eq!(obj["choice"], "once");
}

#[tokio::test]
async fn approval_without_execution_generation_omits_that_key() {
    let event = serde_json::json!({
        "event": "approval.request",
        "run_id": "chatcmpl-456",
        "request_id": "abcd",
        "description": "Send message to Alice"
    });
    let (base, post_rx) = spawn_approval_server(event, "200 OK", "Sent.").await;
    let adapter = HermesAdapter::new(http_agent(base));
    let (confirm_tx, mut confirm_rx) = mpsc::channel::<ConfirmRequest>(4);
    let mut req = turn(10.0);
    req.confirm = Some(confirm_tx);

    let handle = tokio::spawn(async move {
        adapter
            .run_turn(req, CancellationToken::new(), None)
            .await
            .expect("turn")
    });

    let c = confirm_rx.recv().await.unwrap();
    assert_eq!(c.description, "Send message to Alice");
    c.reply.send(true).unwrap();
    let res = handle.await.unwrap();
    assert_eq!(res.text, "Sent.");

    let body: serde_json::Value = serde_json::from_str(&post_rx.await.unwrap().body).unwrap();
    let obj = body.as_object().unwrap();
    assert_eq!(obj.len(), 2, "must omit execution_generation: {obj:?}");
    assert_eq!(obj["request_id"], "abcd");
    assert_eq!(obj["choice"], "once");
}

#[tokio::test]
async fn approval_deny_and_missing_confirm_channel_post_deny() {
    for with_channel in [true, false] {
        let event = serde_json::json!({
            "event": "approval.request",
            "run_id": "chatcmpl-deny",
            "request_id": "req1",
            "execution_generation": 1,
            "description": "Delete record"
        });
        let (base, post_rx) = spawn_approval_server(event, "200 OK", "Cancelled.").await;
        let adapter = HermesAdapter::new(http_agent(base));
        let mut req = turn(10.0);
        let confirm_rx = if with_channel {
            let (tx, rx) = mpsc::channel::<ConfirmRequest>(4);
            req.confirm = Some(tx);
            Some(rx)
        } else {
            None
        };

        let handle = tokio::spawn(async move {
            adapter
                .run_turn(req, CancellationToken::new(), None)
                .await
                .expect("turn")
        });

        if let Some(mut rx) = confirm_rx {
            let c = rx.recv().await.unwrap();
            c.reply.send(false).unwrap();
        }

        let res = handle.await.unwrap();
        assert_eq!(res.text, "Cancelled.");
        let body: serde_json::Value = serde_json::from_str(&post_rx.await.unwrap().body).unwrap();
        assert_eq!(body["choice"], "deny");
    }
}

#[tokio::test]
async fn approval_wait_longer_than_timeout_seconds_still_succeeds() {
    let event = serde_json::json!({
        "event": "approval.request",
        "run_id": "chatcmpl-wait",
        "request_id": "req2",
        "execution_generation": 2,
        "description": "Restart service"
    });
    let (base, _post_rx) = spawn_approval_server(event, "200 OK", "Restarted.").await;
    let adapter = HermesAdapter::new(http_agent(base));
    let (confirm_tx, mut confirm_rx) = mpsc::channel::<ConfirmRequest>(4);
    let mut req = turn(0.35);
    req.confirm = Some(confirm_tx);

    let handle = tokio::spawn(async move {
        adapter
            .run_turn(req, CancellationToken::new(), None)
            .await
            .expect("must not time out while waiting for user")
    });

    let c = confirm_rx.recv().await.unwrap();
    tokio::time::sleep(Duration::from_millis(600)).await;
    c.reply.send(true).unwrap();

    let res = handle.await.unwrap();
    assert_eq!(res.text, "Restarted.");
}

#[tokio::test]
async fn approval_post_failure_fails_closed() {
    let event = serde_json::json!({
        "event": "approval.request",
        "run_id": "chatcmpl-err",
        "request_id": "req3",
        "execution_generation": 1,
        "description": "Action"
    });
    let (base, _post_rx) =
        spawn_approval_server(event, "500 Internal Server Error", "Should not succeed").await;
    let adapter = HermesAdapter::new(http_agent(base));
    let (confirm_tx, mut confirm_rx) = mpsc::channel::<ConfirmRequest>(4);
    let mut req = turn(10.0);
    req.confirm = Some(confirm_tx);

    let handle =
        tokio::spawn(async move { adapter.run_turn(req, CancellationToken::new(), None).await });

    let c = confirm_rx.recv().await.unwrap();
    c.reply.send(true).unwrap();

    let err = handle.await.unwrap().expect_err("must fail closed");
    assert!(err.0.contains("approval POST"), "{}", err.0);
}

#[tokio::test]
async fn cancel_while_waiting_for_approval_drops_stream_and_denies() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (gone_tx, gone_rx) = oneshot::channel();
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let _ = read_full_request(&mut sock).await;
        let ev = serde_json::json!({
            "event": "approval.request",
            "run_id": "chatcmpl-cancel",
            "request_id": "req4",
            "description": "Wait forever"
        });
        let start = format!("{SSE_HEAD}event: approval.request\ndata: {ev}\n\n");
        sock.write_all(start.as_bytes()).await.unwrap();
        let mut tmp = [0u8; 64];
        while matches!(sock.read(&mut tmp).await, Ok(n) if n > 0) {}
        let (mut post, _) = listener.accept().await.unwrap();
        let denial = read_full_request(&mut post).await;
        let _ = post
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
            .await;
        let _ = gone_tx.send(denial);
    });

    let adapter = HermesAdapter::new(http_agent(base));
    let (confirm_tx, mut confirm_rx) = mpsc::channel::<ConfirmRequest>(4);
    let mut req = turn(10.0);
    req.confirm = Some(confirm_tx);
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();

    let handle = tokio::spawn(async move { adapter.run_turn(req, cancel, None).await.unwrap() });
    let _c = confirm_rx.recv().await.unwrap();
    trigger.cancel();

    let res = handle.await.unwrap();
    assert!(res.interrupted);
    assert_eq!(res.status, "interrupted");
    let denial = tokio::time::timeout(Duration::from_secs(3), gone_rx)
        .await
        .expect("backend saw disconnect and denial")
        .unwrap();
    assert!(
        denial
            .request_line
            .contains("/v1/runs/chatcmpl-cancel/approval")
    );
    assert!(denial.body.contains(r#""request_id":"req4""#));
    assert!(denial.body.contains(r#""choice":"deny""#));
}

#[tokio::test]
async fn failed_once_post_fails_turn_without_duplicate_deny_post() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let posts: std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let posts_srv = std::sync::Arc::clone(&posts);

    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let posts_c = std::sync::Arc::clone(&posts_srv);
            tokio::spawn(async move {
                let req = read_full_request(&mut sock).await;
                if req.request_line.contains("/chat/completions") {
                    let ev = serde_json::json!({
                        "run_id": "r-fail",
                        "request_id": "req-fail",
                        "execution_generation": 1,
                        "description": "Delete"
                    });
                    let frame = format!("{SSE_HEAD}event: approval.request\ndata: {ev}\n\n");
                    let _ = sock.write_all(frame.as_bytes()).await;
                    let mut tmp = [0u8; 64];
                    let _ = sock.read(&mut tmp).await;
                } else if req.request_line.contains("/approval") {
                    let parsed: serde_json::Value =
                        serde_json::from_str(&req.body).unwrap_or(serde_json::Value::Null);
                    posts_c.lock().unwrap().push(parsed);
                    let _ = sock
                        .write_all(
                            b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 2\r\n\r\n{}",
                        )
                        .await;
                }
            });
        }
    });

    let adapter = HermesAdapter::new(http_agent(base));
    let (confirm_tx, mut confirm_rx) = mpsc::channel(4);
    let mut req = turn(5.0);
    req.confirm = Some(confirm_tx);

    let handle =
        tokio::spawn(async move { adapter.run_turn(req, CancellationToken::new(), None).await });
    let c = confirm_rx.recv().await.unwrap();
    c.reply.send(true).unwrap();

    let err = handle
        .await
        .unwrap()
        .expect_err("failed once must fail turn");
    assert!(err.0.contains("approval POST"), "{}", err.0);
    tokio::time::sleep(Duration::from_millis(120)).await;
    let seen = posts.lock().unwrap().clone();
    assert_eq!(
        seen.len(),
        1,
        "Drop must not double-POST after decided failure: {seen:?}"
    );
    assert_eq!(seen[0]["choice"], "once");
}

#[tokio::test]
async fn cancel_while_once_post_is_in_flight_does_not_race_deny() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let posts: std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let posts_srv = std::sync::Arc::clone(&posts);
    let (once_tx, once_rx) = oneshot::channel::<()>();
    let once_tx = std::sync::Arc::new(std::sync::Mutex::new(Some(once_tx)));

    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let posts_c = std::sync::Arc::clone(&posts_srv);
            let once_tx_c = std::sync::Arc::clone(&once_tx);
            tokio::spawn(async move {
                let req = read_full_request(&mut sock).await;
                if req.request_line.contains("/chat/completions") {
                    let ev = serde_json::json!({
                        "run_id": "r-race",
                        "request_id": "req-race",
                        "execution_generation": 1,
                        "description": "Delete"
                    });
                    let frame = format!("{SSE_HEAD}event: approval.request\ndata: {ev}\n\n");
                    let _ = sock.write_all(frame.as_bytes()).await;
                    let mut tmp = [0u8; 64];
                    let _ = sock.read(&mut tmp).await;
                } else if req.request_line.contains("/approval") {
                    let parsed: serde_json::Value =
                        serde_json::from_str(&req.body).unwrap_or(serde_json::Value::Null);
                    let is_once = parsed["choice"] == "once";
                    posts_c.lock().unwrap().push(parsed);
                    if is_once {
                        if let Some(tx) = once_tx_c.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        tokio::time::sleep(Duration::from_millis(120)).await;
                    }
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
                        .await;
                }
            });
        }
    });

    let adapter = HermesAdapter::new(http_agent(base));
    let (confirm_tx, mut confirm_rx) = mpsc::channel(4);
    let cancel = CancellationToken::new();
    let mut req = turn(5.0);
    req.confirm = Some(confirm_tx);

    let cancel_c = cancel.clone();
    let handle = tokio::spawn(async move { adapter.run_turn(req, cancel_c, None).await.unwrap() });
    let c = confirm_rx.recv().await.unwrap();
    c.reply.send(true).unwrap();
    once_rx.await.unwrap();
    cancel.cancel();

    let res = handle.await.unwrap();
    assert!(res.interrupted);
    tokio::time::sleep(Duration::from_millis(180)).await;
    let seen = posts.lock().unwrap().clone();
    assert_eq!(
        seen.len(),
        1,
        "Drop must not race deny against in-flight once: {seen:?}"
    );
    assert_eq!(seen[0]["choice"], "once");
}

#[tokio::test]
async fn clean_done_after_backend_resolved_approval_does_not_post_deny() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let posts: std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let posts_srv = std::sync::Arc::clone(&posts);

    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let posts_c = std::sync::Arc::clone(&posts_srv);
            tokio::spawn(async move {
                let req = read_full_request(&mut sock).await;
                if req.request_line.contains("/chat/completions") {
                    let ev = serde_json::json!({
                        "run_id": "r-done",
                        "request_id": "req-done",
                        "description": "Timed out on backend"
                    });
                    let body = format!(
                        "{SSE_HEAD}event: approval.request\ndata: {ev}\n\n\
                         data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"Expired.\"}}}}]}}\n\n\
                         data: [DONE]\n\n"
                    );
                    let _ = sock.write_all(body.as_bytes()).await;
                } else if req.request_line.contains("/approval") {
                    let parsed: serde_json::Value =
                        serde_json::from_str(&req.body).unwrap_or(serde_json::Value::Null);
                    posts_c.lock().unwrap().push(parsed);
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
                        .await;
                }
            });
        }
    });

    let adapter = HermesAdapter::new(http_agent(base));
    let (confirm_tx, _confirm_rx) = mpsc::channel(4);
    let mut req = turn(5.0);
    req.confirm = Some(confirm_tx);

    let res = adapter
        .run_turn(req, CancellationToken::new(), None)
        .await
        .unwrap();
    assert_eq!(res.text, "Expired.");
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        posts.lock().unwrap().is_empty(),
        "must not post deny after clean [DONE]"
    );
}

#[tokio::test]
async fn strong_prefix_is_stripped_only_at_position_zero() {
    for (raw, want_strong, want_desc) in [
        ("[strong] Destrancar porta", true, "Destrancar porta"),
        (
            "apagar arquivo [strong] nota.txt",
            false,
            "apagar arquivo [strong] nota.txt",
        ),
        ("apagar arquivo nota.txt", false, "apagar arquivo nota.txt"),
    ] {
        let event = serde_json::json!({
            "event": "approval.request",
            "run_id": "chatcmpl-strong",
            "request_id": "req-s",
            "execution_generation": 1,
            "description": raw
        });
        let (base, _post_rx) = spawn_approval_server(event, "200 OK", "Ok.").await;
        let adapter = HermesAdapter::new(http_agent(base));
        let (confirm_tx, mut confirm_rx) = mpsc::channel(4);
        let mut req = turn(10.0);
        req.confirm = Some(confirm_tx);

        let handle = tokio::spawn(async move {
            adapter
                .run_turn(req, CancellationToken::new(), None)
                .await
                .expect("turn")
        });

        let c = confirm_rx.recv().await.unwrap();
        assert_eq!(c.strong, want_strong, "{raw}");
        assert_eq!(c.description, want_desc, "{raw}");
        c.reply.send(true).unwrap();
        let _ = handle.await.unwrap();
    }
}
