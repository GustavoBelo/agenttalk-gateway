//! The Hermes HTTP transport must stop a backend run it gives up on: Hermes only interrupts a
//! streaming request when the client disconnects, so cancel and timeout must drop the stream.

use std::time::{Duration, Instant};

use agenttalk_gateway::adapters::hermes::HermesAdapter;
use agenttalk_gateway::adapters::{AgentAdapter, TurnRequest};
use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, DelegationDepth, HermesTransport,
};
use agenttalk_gateway::policy::Sensitivity;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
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
