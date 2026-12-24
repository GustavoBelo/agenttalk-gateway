//! End-to-end tests for human confirmation across voice delegations, text inbox,
//! `/v1/sessions/{id}/turns` (JSON and SSE), live events, and the tap endpoint.

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::StatusCode;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use agenttalk_gateway::config::{
    AdapterKind, CodingDispatchConfig, DelegationDepth, HermesTransport, SecretBytes,
    TokenPrincipal,
};
use agenttalk_gateway::confirm::{ConfirmTiming, SpeechConfirmCheck};
use agenttalk_gateway::voice::LiveServerEvent;
use agenttalk_gateway::voice::coding_dispatch::{CodingDispatchRegistry, phrase_sha256_hex};
use agenttalk_gateway::voice::delegation::{DelegationOutcome, execute_delegation};

use common::{Fixture, Options, cookie, notify_token, spawn_with};

const SSE_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
X-Hermes-Session-Id: hs_confirm\r\nConnection: close\r\n\r\n";

fn delta(text: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({"choices": [{"index": 0, "delta": {"content": text}}]})
    )
}

async fn read_http(sock: &mut TcpStream) -> (String, String) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = sock.read(&mut tmp).await.expect("read request");
        assert!(n > 0, "client closed before sending request");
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
                let first_line = head.lines().next().unwrap_or("").to_string();
                return (
                    first_line,
                    text[head_end + 4..head_end + 4 + len].to_string(),
                );
            }
        }
    }
}

#[derive(Clone)]
struct ScriptedApproval {
    request_id: String,
    description: String,
    execution_generation: Option<u64>,
}

#[derive(Clone)]
struct ScriptedTurn {
    approvals: Vec<ScriptedApproval>,
    reply_on_approve: String,
    reply_on_deny: String,
    /// Optional delay after receiving the approval POST before emitting the final reply.
    post_approval_delay: Duration,
}

struct FakeHermes {
    base_url: String,
    approvals_seen: Arc<Mutex<Vec<Value>>>,
    chat_prompts: Arc<Mutex<Vec<String>>>,
}

/// Multi-turn fake Hermes HTTP server that serves scripted `approval.request` SSE turns and
/// handles `/v1/runs/{run_id}/approval` POSTs concurrently on separate connections.
async fn spawn_fake_hermes(turns: Vec<ScriptedTurn>) -> FakeHermes {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let approvals_seen = Arc::new(Mutex::new(Vec::new()));
    let chat_prompts = Arc::new(Mutex::new(Vec::new()));
    let pending_waiters: Arc<Mutex<std::collections::HashMap<String, oneshot::Sender<String>>>> =
        Arc::new(Mutex::new(std::collections::HashMap::new()));
    let script = Arc::new(Mutex::new(std::collections::VecDeque::from(turns)));

    let seen_clone = Arc::clone(&approvals_seen);
    let prompts_clone = Arc::clone(&chat_prompts);
    let waiters_clone = Arc::clone(&pending_waiters);

    tokio::spawn(async move {
        let mut run_seq = 0usize;
        while let Ok((mut sock, _)) = listener.accept().await {
            let seen = Arc::clone(&seen_clone);
            let prompts = Arc::clone(&prompts_clone);
            let waiters = Arc::clone(&waiters_clone);
            let script = Arc::clone(&script);
            tokio::spawn(async move {
                let (line, body) = read_http(&mut sock).await;
                if line.contains("/approval ") {
                    let parsed: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                    seen.lock().unwrap().push(parsed.clone());
                    let req_id = parsed["request_id"].as_str().unwrap_or("").to_string();
                    let choice = parsed["choice"].as_str().unwrap_or("deny").to_string();
                    if let Some(tx) = waiters.lock().unwrap().remove(&req_id) {
                        let _ = tx.send(choice);
                    }
                    let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                        Content-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
                    let _ = sock.write_all(resp.as_bytes()).await;
                    return;
                }

                let parsed: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                let prompt = parsed["messages"][0]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                prompts.lock().unwrap().push(prompt);

                let turn = script.lock().unwrap().pop_front().unwrap_or(ScriptedTurn {
                    approvals: vec![],
                    reply_on_approve: "fallback".into(),
                    reply_on_deny: "denied".into(),
                    post_approval_delay: Duration::ZERO,
                });

                run_seq += 1;
                let run_id = format!("chatcmpl-{run_seq}");
                if sock.write_all(SSE_HEAD.as_bytes()).await.is_err() {
                    return;
                }

                let mut all_approved = true;
                for app in &turn.approvals {
                    let (tx, rx) = oneshot::channel();
                    waiters.lock().unwrap().insert(app.request_id.clone(), tx);
                    let mut ev = json!({
                        "event": "approval.request",
                        "run_id": run_id,
                        "request_id": app.request_id,
                        "description": app.description,
                        "choices": ["once", "deny", "session", "always"],
                    });
                    if let Some(g) = app.execution_generation {
                        ev["execution_generation"] = json!(g);
                    }
                    let frame = format!("event: approval.request\ndata: {ev}\n\n");
                    if sock.write_all(frame.as_bytes()).await.is_err() {
                        return;
                    }
                    match rx.await {
                        Ok(choice) if choice == "once" => {}
                        _ => {
                            all_approved = false;
                            break;
                        }
                    }
                }

                if !turn.post_approval_delay.is_zero() {
                    tokio::time::sleep(turn.post_approval_delay).await;
                }

                let reply = if all_approved {
                    &turn.reply_on_approve
                } else {
                    &turn.reply_on_deny
                };
                let tail = format!("{}data: [DONE]\n\n", delta(reply));
                let _ = sock.write_all(tail.as_bytes()).await;
            });
        }
    });

    FakeHermes {
        base_url,
        approvals_seen,
        chat_prompts,
    }
}

fn fast_timing() -> ConfirmTiming {
    ConfirmTiming {
        ttl: Duration::from_secs(5),
        partial_stable: Duration::from_millis(80),
        speech_wait: Duration::from_millis(180),
        voice_done_grace: Duration::from_millis(80),
    }
}

async fn spawn_gateway_with_hermes(hermes_url: String, tokens: Vec<TokenPrincipal>) -> Fixture {
    let fx = spawn_with(
        Options {
            push: false,
            allow_private: false,
            tokens,
        },
        move |cfg| {
            let agent = cfg.agents.get_mut("assistant").unwrap();
            agent.adapter = AdapterKind::Hermes;
            agent.transport = HermesTransport::Http;
            agent.base_url = hermes_url;
        },
    )
    .await;
    fx.state.confirmations.set_timing(fast_timing());
    fx
}

fn web_principal(subject: &str) -> TokenPrincipal {
    TokenPrincipal {
        client_id: format!("web:{subject}"),
        subject: subject.into(),
        display_name: Some(subject.to_uppercase()),
        token: String::new(),
        channel: "voice-web".into(),
        agent: "assistant".into(),
        scopes: ["session:chat", "personal:read"]
            .into_iter()
            .map(String::from)
            .collect(),
        allowed_context_sources: vec![],
        allowed_notify_subjects: vec![],
    }
}

async fn wait_for_meta_event(rx: &mut mpsc::Receiver<LiveServerEvent>, kind: &str) -> Value {
    tokio::time::timeout(Duration::from_secs(3), async {
        while let Some(ev) = rx.recv().await {
            if let LiveServerEvent::Meta(v) = ev
                && v["type"] == kind
            {
                return v;
            }
        }
        panic!("live channel closed while waiting for {kind}");
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {kind}"))
}

#[tokio::test]
async fn voice_delegation_question_then_sim_returns_result_and_updates_session() {
    let hermes = spawn_fake_hermes(vec![ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: "req_a1".into(),
            description: "Enviar e-mail para Bob".into(),
            execution_generation: Some(2),
        }],
        reply_on_approve: "E-mail enviado com sucesso.".into(),
        reply_on_deny: "Cancelado.".into(),
        post_approval_delay: Duration::ZERO,
    }])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();

    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    // 1. Initial delegation returns NeedsConfirmation early.
    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Manda um e-mail para o Bob",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match &first {
        DelegationOutcome::NeedsConfirmation {
            description,
            strong,
            ..
        } => {
            assert_eq!(description, "Enviar e-mail para Bob");
            assert!(!strong);
        }
        other => panic!("expected NeedsConfirmation, got {other:?}"),
    }
    let prompt_text = first.to_voice_response_text("pt-BR");
    assert!(prompt_text.contains("NÃO foi executada"));
    assert!(prompt_text.contains("Enviar e-mail para Bob"));

    let req_ev = wait_for_meta_event(&mut live_rx, "confirm.request").await;
    assert_eq!(req_ev["id"], "req_a1");
    assert_eq!(req_ev["text"], "Enviar e-mail para Bob");
    assert_eq!(req_ev["strong"], false);

    // 2. Assistant asks, user says "sim", second delegation collects the final text.
    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "sim");

    let res_ev = wait_for_meta_event(&mut live_rx, "confirm.resolved").await;
    assert_eq!(res_ev["approved"], true);
    assert_eq!(res_ev["by"], "voice");

    let second = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "sim",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match second {
        DelegationOutcome::Completed { text, .. } => {
            assert_eq!(text, "E-mail enviado com sucesso.");
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    let updated = fx
        .state
        .store
        .get_session(&sess.session_id)
        .unwrap()
        .unwrap();
    assert_eq!(updated.backend_session_id.as_deref(), Some("hs_confirm"));
    assert_eq!(hermes.approvals_seen.lock().unwrap().len(), 1);
    assert_eq!(hermes.approvals_seen.lock().unwrap()[0]["choice"], "once");
}

#[tokio::test]
async fn speech_before_question_does_not_approve_and_partial_must_stabilize() {
    let hermes = spawn_fake_hermes(vec![ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: "req_pre".into(),
            description: "Apagar evento da agenda".into(),
            execution_generation: Some(1),
        }],
        reply_on_approve: "Evento apagado.".into(),
        reply_on_deny: "Evento mantido.".into(),
        post_approval_delay: Duration::ZERO,
    }])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Apaga o evento",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));

    // User says "sim" BEFORE assistant transcript arrives -> must NOT count!
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "sim");
    assert!(hermes.approvals_seen.lock().unwrap().is_empty());

    // Follow-up delegation with no post-question speech waits speech_wait and stays pending.
    let still_waiting = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "sim",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(
        matches!(still_waiting, DelegationOutcome::NeedsConfirmation { .. }),
        "{still_waiting:?}"
    );
    assert!(hermes.approvals_seen.lock().unwrap().is_empty());

    // Now assistant asks; a partial "pode" sitting past partial_stable must NEVER decide on its own.
    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_partial(&sess.session_id, "pode");
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(hermes.approvals_seen.lock().unwrap().is_empty());

    // Refresh partial right as the follow-up delegation starts, then change it to "não pode"
    // before partial_stable elapses: the stability timer must reset and evaluate "não pode".
    fx.state
        .confirmations
        .on_user_partial(&sess.session_id, "pode sim");
    let state_clone = Arc::clone(&fx.state);
    let sid_clone = sess.session_id.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(25)).await;
        state_clone
            .confirmations
            .on_user_partial(&sid_clone, "não pode");
    });

    let denied = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "não pode",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match denied {
        DelegationOutcome::Completed { text, .. } => assert_eq!(text, "Evento mantido."),
        other => panic!("expected Completed after deny, got {other:?}"),
    }
    assert_eq!(hermes.approvals_seen.lock().unwrap()[0]["choice"], "deny");
}

#[tokio::test]
async fn undecided_speech_and_new_request_denies_pending_and_runs_new_turn() {
    let hermes = spawn_fake_hermes(vec![
        ScriptedTurn {
            approvals: vec![ScriptedApproval {
                request_id: "req_old".into(),
                description: "Transferir saldo".into(),
                execution_generation: Some(1),
            }],
            reply_on_approve: "Transferido.".into(),
            reply_on_deny: "Não transferido.".into(),
            post_approval_delay: Duration::ZERO,
        },
        ScriptedTurn {
            approvals: vec![],
            reply_on_approve: "Vai fazer sol amanhã.".into(),
            reply_on_deny: String::new(),
            post_approval_delay: Duration::ZERO,
        },
    ])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Transfere o saldo",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));
    wait_for_meta_event(&mut live_rx, "confirm.request").await;

    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    // Neither yes nor no: a completely different question.
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "Qual a previsão do tempo amanhã?");

    let second = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Qual a previsão do tempo amanhã?",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match second {
        DelegationOutcome::Completed { text, .. } => assert_eq!(text, "Vai fazer sol amanhã."),
        other => panic!("expected new turn result, got {other:?}"),
    }

    let resolved = wait_for_meta_event(&mut live_rx, "confirm.resolved").await;
    assert_eq!(resolved["approved"], false);
    assert_eq!(resolved["by"], "superseded");
    assert_eq!(hermes.chat_prompts.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn confirmation_expiry_denies_and_emits_timeout() {
    let hermes = spawn_fake_hermes(vec![ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: "req_ttl".into(),
            description: "Reiniciar servidor".into(),
            execution_generation: Some(1),
        }],
        reply_on_approve: "Reiniciado.".into(),
        reply_on_deny: "Não reiniciado.".into(),
        post_approval_delay: Duration::ZERO,
    }])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    fx.state.confirmations.set_timing(ConfirmTiming {
        ttl: Duration::from_millis(120),
        ..fast_timing()
    });
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Reinicia o servidor",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));

    let resolved = wait_for_meta_event(&mut live_rx, "confirm.resolved").await;
    assert_eq!(resolved["id"], "req_ttl");
    assert_eq!(resolved["approved"], false);
    assert_eq!(resolved["by"], "timeout");

    // Wait briefly for Hermes approval POST to be recorded.
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if !hermes.approvals_seen.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(hermes.approvals_seen.lock().unwrap()[0]["choice"], "deny");
}

#[tokio::test]
async fn voice_bridge_ending_denies_pending_confirmation() {
    let hermes = spawn_fake_hermes(vec![ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: "req_end".into(),
            description: "Enviar arquivo".into(),
            execution_generation: Some(1),
        }],
        reply_on_approve: "Enviado.".into(),
        reply_on_deny: "Cancelado.".into(),
        post_approval_delay: Duration::ZERO,
    }])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, _live_rx) = mpsc::channel(32);
    let live_gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Envia o arquivo",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));

    fx.state.confirmations.end_live(&sess.session_id, live_gen);

    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if !hermes.approvals_seen.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(hermes.approvals_seen.lock().unwrap()[0]["choice"], "deny");
}

#[tokio::test]
async fn text_inbox_and_turns_endpoints_handle_confirmation_and_follow_up() {
    let hermes = spawn_fake_hermes(vec![
        // Turn 1: text inbox
        ScriptedTurn {
            approvals: vec![ScriptedApproval {
                request_id: "req_inbox".into(),
                description: "Pagar conta de luz".into(),
                execution_generation: Some(1),
            }],
            reply_on_approve: "Conta paga.".into(),
            reply_on_deny: "Pagamento cancelado.".into(),
            post_approval_delay: Duration::ZERO,
        },
        // Turn 2: /v1/sessions/{id}/turns JSON
        ScriptedTurn {
            approvals: vec![ScriptedApproval {
                request_id: "req_json".into(),
                description: "Apagar rascunho".into(),
                execution_generation: Some(2),
            }],
            reply_on_approve: "Rascunho apagado.".into(),
            reply_on_deny: "Rascunho mantido.".into(),
            post_approval_delay: Duration::ZERO,
        },
        // Turn 3: /v1/sessions/{id}/turns SSE
        ScriptedTurn {
            approvals: vec![ScriptedApproval {
                request_id: "req_sse".into(),
                description: "Publicar nota".into(),
                execution_generation: Some(3),
            }],
            reply_on_approve: "Nota publicada.".into(),
            reply_on_deny: "Nota não publicada.".into(),
            post_approval_delay: Duration::ZERO,
        },
    ])
    .await;

    let mut chat_tok = notify_token("cli", "tok-cli", "alice", "session:chat");
    chat_tok.channel = "voice-web".into();
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![chat_tok]).await;
    let alice_cookie = cookie(&fx.base, "alice", "alice-pass").await;
    let client = reqwest::Client::new();

    // 1. Text inbox: question, then "sim"
    let first: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "Paga a conta de luz" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        first["reply"]["body"],
        "Preciso da sua confirmação: Pagar conta de luz. Responda sim ou não."
    );

    let second: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "sim" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(second["reply"]["body"], "Conta paga.");

    // 2. /v1/sessions/{id}/turns JSON: question with status "needs_confirmation", then "não"
    let created: Value = client
        .post(format!("{}/v1/sessions", fx.base))
        .header("Authorization", "Bearer tok-cli")
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = created["session_id"].as_str().unwrap();

    let json_q: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .header("Authorization", "Bearer tok-cli")
        .json(&json!({ "text": "Apaga o rascunho" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(json_q["status"], "needs_confirmation");
    assert_eq!(
        json_q["text"],
        "Preciso da sua confirmação: Apagar rascunho. Responda sim ou não."
    );

    let json_no: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .header("Authorization", "Bearer tok-cli")
        .json(&json!({ "text": "não" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(json_no["status"], "completed");
    assert_eq!(json_no["text"], "Rascunho mantido.");

    // 3. /v1/sessions/{id}/turns SSE: question with status "needs_confirmation", then "sim"
    let sse_q = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .header("Authorization", "Bearer tok-cli")
        .json(&json!({ "text": "Publica a nota", "stream": true }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        sse_q.contains("\"status\":\"needs_confirmation\""),
        "{sse_q}"
    );
    assert!(sse_q.contains("Publicar nota"), "{sse_q}");

    let sse_yes = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .header("Authorization", "Bearer tok-cli")
        .json(&json!({ "text": "sim", "stream": true }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_yes.contains("Nota publicada."), "{sse_yes}");
    assert!(sse_yes.contains("\"status\":\"completed\""), "{sse_yes}");
}

#[tokio::test]
async fn tap_endpoint_enforces_cookie_ownership_origin_and_emits_done() {
    let hermes = spawn_fake_hermes(vec![ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: "req_tap".into(),
            description: "Destrancar porta".into(),
            execution_generation: Some(4),
        }],
        reply_on_approve: "Porta destrancada.".into(),
        reply_on_deny: "Mantida trancada.".into(),
        post_approval_delay: Duration::from_millis(30),
    }])
    .await;

    let mut bearer = notify_token("cli", "tok-alice", "alice", "session:chat");
    bearer.channel = "voice-web".into();
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![bearer]).await;
    let alice_cookie = cookie(&fx.base, "alice", "alice-pass").await;
    let bob_cookie = cookie(&fx.base, "bob", "bob-pass").await;
    let client = reqwest::Client::new();

    let created: Value = client
        .post(format!("{}/v1/sessions", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = created["session_id"].as_str().unwrap().to_string();

    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _gen = fx.state.confirmations.begin_live(&sid, live_tx);

    let principal = web_principal("alice");
    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sid,
        "Destranca a porta",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));
    let req_ev = wait_for_meta_event(&mut live_rx, "confirm.request").await;
    assert_eq!(req_ev["id"], "req_tap");

    let url = format!("{}/v1/sessions/{sid}/confirmations/req_tap", fx.base);

    // Bearer token is refused (401/403).
    let bearer_resp = client
        .post(&url)
        .header("Authorization", "Bearer tok-alice")
        .json(&json!({ "approve": true }))
        .send()
        .await
        .unwrap();
    assert!(
        bearer_resp.status() == StatusCode::UNAUTHORIZED
            || bearer_resp.status() == StatusCode::FORBIDDEN,
        "got {}",
        bearer_resp.status()
    );

    // Other user's session is refused (403).
    let bob_resp = client
        .post(&url)
        .header("Cookie", &bob_cookie)
        .json(&json!({ "approve": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(bob_resp.status(), StatusCode::FORBIDDEN);

    // Cross-origin cookie request is refused (403).
    let xorigin_resp = client
        .post(&url)
        .header("Cookie", &alice_cookie)
        .header("Origin", "https://evil.example")
        .json(&json!({ "approve": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(xorigin_resp.status(), StatusCode::FORBIDDEN);

    // Unknown confirmation id -> 404.
    let unknown = client
        .post(format!("{}/v1/sessions/{sid}/confirmations/nope", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "approve": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);

    // Legitimate owner tap approves -> 200 OK.
    let ok = client
        .post(&url)
        .header("Cookie", &alice_cookie)
        .json(&json!({ "approve": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);

    // Second tap on already-decided id -> 409 Conflict.
    let again = client
        .post(&url)
        .header("Cookie", &alice_cookie)
        .json(&json!({ "approve": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(again.status(), StatusCode::CONFLICT);

    let res_ev = wait_for_meta_event(&mut live_rx, "confirm.resolved").await;
    assert_eq!(res_ev["id"], "req_tap");
    assert_eq!(res_ev["approved"], true);
    assert_eq!(res_ev["by"], "tap");

    let done_ev = wait_for_meta_event(&mut live_rx, "confirm.done").await;
    assert_eq!(done_ev["id"], "req_tap");
    assert_eq!(done_ev["text"], "Porta destrancada.");
}

#[tokio::test]
async fn multiple_sequential_approvals_in_one_turn_complete_cleanly() {
    let hermes = spawn_fake_hermes(vec![ScriptedTurn {
        approvals: vec![
            ScriptedApproval {
                request_id: "req_step1".into(),
                description: "Baixar anexo".into(),
                execution_generation: Some(1),
            },
            ScriptedApproval {
                request_id: "req_step2".into(),
                description: "Enviar anexo para Carol".into(),
                execution_generation: Some(2),
            },
        ],
        reply_on_approve: "Tudo enviado.".into(),
        reply_on_deny: "Interrompido.".into(),
        post_approval_delay: Duration::ZERO,
    }])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let alice_cookie = cookie(&fx.base, "alice", "alice-pass").await;
    let client = reqwest::Client::new();

    let first: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "Encaminha o anexo para a Carol" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        first["reply"]["body"]
            .as_str()
            .unwrap()
            .contains("Baixar anexo")
    );

    let second: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "sim" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        second["reply"]["body"]
            .as_str()
            .unwrap()
            .contains("Enviar anexo para Carol")
    );

    let third: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "confirmo" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(third["reply"]["body"], "Tudo enviado.");
}

#[tokio::test]
async fn cancelling_follow_up_delegation_does_not_cancel_approved_run_and_emits_done() {
    let hermes = spawn_fake_hermes(vec![ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: "req_barge".into(),
            description: "Agendar pagamento".into(),
            execution_generation: Some(1),
        }],
        reply_on_approve: "Pagamento agendado.".into(),
        reply_on_deny: "Cancelado.".into(),
        post_approval_delay: Duration::from_millis(120),
    }])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _live_gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Agenda o pagamento",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));
    wait_for_meta_event(&mut live_rx, "confirm.request").await;

    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "sim");
    wait_for_meta_event(&mut live_rx, "confirm.resolved").await;

    // Simulate toolCallCancellation cancelling the follow-up delegation while the approved run
    // is still executing: the backend run must still finish and emit `confirm.done`.
    let follow_cancel = CancellationToken::new();
    let cancel_trigger = follow_cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel_trigger.cancel();
    });

    let interrupted = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "sim",
        "general",
        None,
        "pt-BR",
        follow_cancel,
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(interrupted, DelegationOutcome::Interrupted { .. }));

    let done = wait_for_meta_event(&mut live_rx, "confirm.done").await;
    assert_eq!(done["id"], "req_barge");
    assert_eq!(done["text"], "Pagamento agendado.");
}

fn one_approval(request_id: &str) -> ScriptedTurn {
    ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: request_id.into(),
            description: "Apagar evento da agenda".into(),
            execution_generation: Some(1),
        }],
        reply_on_approve: "Evento apagado.".into(),
        reply_on_deny: "Evento mantido.".into(),
        post_approval_delay: Duration::ZERO,
    }
}

#[tokio::test]
async fn a_yes_only_answers_the_question_the_assistant_asked_last() {
    let hermes = spawn_fake_hermes(vec![one_approval("req_a"), one_approval("req_b")]).await;
    let approvals = Arc::clone(&hermes.approvals_seen);
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let confirm = &fx.state.confirmations;

    for (moved_on, expected) in [(true, 0), (false, 1)] {
        let sess = fx
            .state
            .store
            .create_session("alice", "voice-web", "assistant", "voice", &[])
            .unwrap();
        let sid = &sess.session_id;
        let first = execute_delegation(
            Arc::clone(&fx.state),
            &principal,
            sid,
            "Apaga o evento",
            "general",
            None,
            "pt-BR",
            CancellationToken::new(),
            None,
            false,
            DelegationDepth::Quick,
        )
        .await;
        assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));

        // The tail of "deixa eu ver" is not the question.
        confirm.on_assistant_transcript(sid);
        confirm.on_user_final(sid, "pode");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(approvals.lock().unwrap().len(), 0);

        confirm.on_question_sent(sid);
        confirm.on_assistant_transcript(sid);
        confirm.on_user_final(sid, "qual a capital da Austrália?");
        if moved_on {
            // "Camberra. Quer saber mais?" - "Sim."
            confirm.on_assistant_transcript(sid);
        }
        confirm.on_user_final(sid, "sim");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(approvals.lock().unwrap().len(), expected, "{moved_on}");
        if moved_on {
            confirm.cancel_session(sid);
            tokio::time::sleep(Duration::from_millis(100)).await;
            approvals.lock().unwrap().clear();
        } else {
            assert_eq!(approvals.lock().unwrap()[0]["choice"], "once");
        }
    }
}

#[tokio::test]
async fn an_explicit_interrupt_denies_the_pending_confirmation() {
    let hermes = spawn_fake_hermes(vec![one_approval("req_stop")]).await;
    let approvals = Arc::clone(&hermes.approvals_seen);
    let mut token = notify_token("cli", "tok-cli", "alice", "session:chat");
    token.channel = "voice-web".into();
    token.scopes.insert("session:interrupt".into());
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![token]).await;
    let client = reqwest::Client::new();
    let post = |path: String, body: Value| {
        let req = client
            .post(format!("{}/v1/sessions{path}", fx.base))
            .bearer_auth("tok-cli")
            .json(&body);
        async move { req.send().await.unwrap().json::<Value>().await.unwrap() }
    };

    let sid = post(String::new(), json!({})).await["session_id"]
        .as_str()
        .unwrap()
        .to_string();
    let asked = post(format!("/{sid}/turns"), json!({ "text": "Apaga o evento" })).await;
    assert_eq!(asked["status"], "needs_confirmation");

    let stopped = post(
        format!("/{sid}/interrupt"),
        json!({ "turn_id": asked["turn_id"] }),
    )
    .await;
    assert_eq!(stopped["interrupted"], true);
    tokio::time::timeout(Duration::from_secs(3), async {
        while approvals.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("Hermes was told");
    assert_eq!(approvals.lock().unwrap()[0]["choice"], "deny");
}

#[tokio::test]
async fn bearer_cannot_approve_web_confirmation_via_turns_but_can_deny() {
    let hermes = spawn_fake_hermes(vec![
        one_approval("req_web_lock"),
        one_approval("req_bearer_own"),
    ])
    .await;
    let approvals = Arc::clone(&hermes.approvals_seen);
    let mut bearer = notify_token("cli", "tok-alice", "alice", "session:chat");
    bearer.channel = "voice-web".into();
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![bearer]).await;
    let alice_cookie = cookie(&fx.base, "alice", "alice-pass").await;
    let client = reqwest::Client::new();

    // 1. Cookie session triggers a confirmation.
    let created: Value = client
        .post(format!("{}/v1/sessions", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = created["session_id"].as_str().unwrap().to_string();

    let asked: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "Apaga o evento" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(asked["status"], "needs_confirmation");

    // Bearer "sim" must NOT approve it: re-asks and leaves it pending.
    let blocked: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "text": "sim" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(blocked["status"], "needs_confirmation");
    assert!(approvals.lock().unwrap().is_empty());

    // Bearer "não" CAN deny it.
    let denied: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "text": "não" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(denied["status"], "completed");
    assert_eq!(approvals.lock().unwrap()[0]["choice"], "deny");

    // 2. Bearer-originated turn keeps working with bearer "sim".
    let bearer_asked: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "text": "Apaga outro evento" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bearer_asked["status"], "needs_confirmation");

    let bearer_ok: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "text": "sim" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bearer_ok["text"], "Evento apagado.");
    assert_eq!(approvals.lock().unwrap()[1]["choice"], "once");
}

#[tokio::test]
async fn tap_resolution_waits_for_backend_then_runs_next_turn() {
    let hermes = spawn_fake_hermes(vec![
        ScriptedTurn {
            approvals: vec![ScriptedApproval {
                request_id: "req_tap_seq".into(),
                description: "Apagar arquivo".into(),
                execution_generation: Some(1),
            }],
            reply_on_approve: "Apagado.".into(),
            reply_on_deny: "Cancelado no backend.".into(),
            post_approval_delay: Duration::from_millis(120),
        },
        ScriptedTurn {
            approvals: vec![],
            reply_on_approve: "Vai fazer sol amanhã.".into(),
            reply_on_deny: String::new(),
            post_approval_delay: Duration::ZERO,
        },
    ])
    .await;
    let prompts = Arc::clone(&hermes.chat_prompts);
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Apaga o arquivo",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));
    wait_for_meta_event(&mut live_rx, "confirm.request").await;

    fx.state
        .confirmations
        .resolve_by_tap(&sess.session_id, "req_tap_seq", false)
        .unwrap();

    // Immediate next turn must wait for the tapped run to finish (not swallow or race it).
    let t0 = std::time::Instant::now();
    let second = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Qual a previsão do tempo?",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(t0.elapsed() >= Duration::from_millis(100));
    match second {
        DelegationOutcome::Completed { text, .. } => assert_eq!(text, "Vai fazer sol amanhã."),
        other => panic!("expected fresh turn reply, got {other:?}"),
    }
    assert_eq!(prompts.lock().unwrap().len(), 2);
    let done = wait_for_meta_event(&mut live_rx, "confirm.done").await;
    assert_eq!(done["id"], "req_tap_seq");
    assert_eq!(done["text"], "Cancelado no backend.");
}

#[tokio::test]
async fn dropped_http_text_turn_neither_wedges_lock_nor_loses_inbox_reply() {
    let hermes = spawn_fake_hermes(vec![
        ScriptedTurn {
            approvals: vec![ScriptedApproval {
                request_id: "req_drop_http".into(),
                description: "Apagar nota".into(),
                execution_generation: Some(1),
            }],
            reply_on_approve: "Nota apagada com sucesso.".into(),
            reply_on_deny: "Mantida.".into(),
            post_approval_delay: Duration::from_millis(160),
        },
        ScriptedTurn {
            approvals: vec![],
            reply_on_approve: "Tudo certo por aqui.".into(),
            reply_on_deny: String::new(),
            post_approval_delay: Duration::ZERO,
        },
    ])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let alice_cookie = cookie(&fx.base, "alice", "alice-pass").await;
    let client = reqwest::Client::new();

    let r1 = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "Apaga a nota" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);

    // Phone drops the HTTP request 30ms after sending "sim".
    let short_client = reqwest::Client::builder()
        .timeout(Duration::from_millis(30))
        .build()
        .unwrap();
    let _ = short_client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "sim" }))
        .send()
        .await;

    tokio::time::sleep(Duration::from_millis(300)).await;

    // Inbox must contain the persisted reply AND the next message must succeed (not 409).
    let list: Value = client
        .get(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let bodies: Vec<&str> = list["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["body"].as_str())
        .collect();
    assert!(
        bodies.contains(&"Nota apagada com sucesso."),
        "reply lost from inbox: {bodies:?}"
    );

    let r3 = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "Oi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let body3: Value = r3.json().await.unwrap();
    assert_eq!(body3["reply"]["body"], "Tudo certo por aqui.");
}

#[tokio::test]
async fn end_live_cancels_run_and_queued_second_approval_asks_immediately() {
    // 1. Parallel approvals emitted up front: after voice approves the first, the promoted
    //    second approval must return NeedsConfirmation immediately without burning speech_wait.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let approvals: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let approvals_srv = Arc::clone(&approvals);
    let waiters: Arc<Mutex<std::collections::HashMap<String, oneshot::Sender<String>>>> =
        Arc::new(Mutex::new(std::collections::HashMap::new()));
    let waiters_srv = Arc::clone(&waiters);
    let disconnected = Arc::new(tokio::sync::Notify::new());
    let disc_srv = Arc::clone(&disconnected);

    let turn_seq = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let turn_seq_srv = Arc::clone(&turn_seq);

    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let app_c = Arc::clone(&approvals_srv);
            let wait_c = Arc::clone(&waiters_srv);
            let disc_c = Arc::clone(&disc_srv);
            let seq_c = Arc::clone(&turn_seq_srv);
            tokio::spawn(async move {
                let (line, body) = read_http(&mut sock).await;
                if line.contains("/approval ") {
                    let parsed: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                    app_c.lock().unwrap().push(parsed.clone());
                    let req_id = parsed["request_id"].as_str().unwrap_or("").to_string();
                    let choice = parsed["choice"].as_str().unwrap_or("deny").to_string();
                    if let Some(tx) = wait_c.lock().unwrap().remove(&req_id) {
                        let _ = tx.send(choice);
                    }
                    let resp =
                        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                    let _ = sock.write_all(resp.as_bytes()).await;
                    return;
                }
                let turn_idx = seq_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                let _ = sock.write_all(SSE_HEAD.as_bytes()).await;
                if turn_idx == 1 {
                    let (tx1, rx1) = oneshot::channel();
                    let (tx2, rx2) = oneshot::channel();
                    wait_c.lock().unwrap().insert("req_q1".into(), tx1);
                    wait_c.lock().unwrap().insert("req_q2".into(), tx2);
                    for (id, desc) in [("req_q1", "Passo 1"), ("req_q2", "Passo 2")] {
                        let ev = json!({"run_id": "r-par", "request_id": id, "description": desc});
                        let _ = sock
                            .write_all(
                                format!("event: approval.request\ndata: {ev}\n\n").as_bytes(),
                            )
                            .await;
                    }
                    let _ = rx1.await;
                    let _ = rx2.await;
                    let tail = format!("{}data: [DONE]\n\n", delta("Pronto."));
                    let _ = sock.write_all(tail.as_bytes()).await;
                } else {
                    let (tx1, _rx1) = oneshot::channel();
                    wait_c.lock().unwrap().insert("req_hang".into(), tx1);
                    let ev = json!({"run_id": "r-end", "request_id": "req_hang", "description": "Passo 1"});
                    let _ = sock
                        .write_all(format!("event: approval.request\ndata: {ev}\n\n").as_bytes())
                        .await;
                    let mut tmp = [0u8; 32];
                    while matches!(sock.read(&mut tmp).await, Ok(n) if n > 0) {}
                    disc_c.notify_one();
                }
            });
        }
    });

    let fx = spawn_gateway_with_hermes(base_url, vec![]).await;
    fx.state.confirmations.set_timing(ConfirmTiming {
        speech_wait: Duration::from_millis(600),
        ..fast_timing()
    });
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "faz os dois",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));
    tokio::time::sleep(Duration::from_millis(30)).await;

    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "sim");
    tokio::time::sleep(Duration::from_millis(30)).await;

    let t0 = std::time::Instant::now();
    let second = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "sim",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(
        t0.elapsed() < Duration::from_millis(200),
        "must not burn speech_wait on unasked queued approval: {:?}",
        t0.elapsed()
    );
    match second {
        DelegationOutcome::NeedsConfirmation { description, .. } => {
            assert_eq!(description, "Passo 2")
        }
        other => panic!("expected NeedsConfirmation for Passo 2, got {other:?}"),
    }
    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "não");
    let third = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "não",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(third, DelegationOutcome::Completed { .. }));

    // 2. end_live must cancel run_cancel so Hermes sees the stream drop immediately.
    let (live_tx, _live_rx) = mpsc::channel(8);
    let live_gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);
    let fourth = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "mais um",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(
        fourth,
        DelegationOutcome::NeedsConfirmation { .. }
    ));
    fx.state.confirmations.end_live(&sess.session_id, live_gen);
    tokio::time::timeout(Duration::from_secs(2), disconnected.notified())
        .await
        .expect("end_live must cancel the backend SSE stream");
    tokio::time::timeout(Duration::from_secs(2), async {
        while approvals.lock().unwrap().len() < 3 {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("all three approvals settled");
    let choices: Vec<String> = approvals
        .lock()
        .unwrap()
        .iter()
        .filter_map(|v| v["choice"].as_str().map(str::to_string))
        .collect();
    assert_eq!(choices, vec!["once", "deny", "deny"]);
}

#[tokio::test]
async fn collector_cancelled_at_finish_still_emits_done_and_clears_slot() {
    let hermes = spawn_fake_hermes(vec![
        ScriptedTurn {
            approvals: vec![ScriptedApproval {
                request_id: "req_race_done".into(),
                description: "Enviar relatório".into(),
                execution_generation: Some(1),
            }],
            reply_on_approve: "Relatório enviado.".into(),
            reply_on_deny: "Cancelado.".into(),
            post_approval_delay: Duration::from_millis(60),
        },
        ScriptedTurn {
            approvals: vec![],
            reply_on_approve: "Resposta nova.".into(),
            reply_on_deny: String::new(),
            post_approval_delay: Duration::ZERO,
        },
    ])
    .await;
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _live_gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Envia o relatório",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(first, DelegationOutcome::NeedsConfirmation { .. }));
    wait_for_meta_event(&mut live_rx, "confirm.request").await;

    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "sim");
    wait_for_meta_event(&mut live_rx, "confirm.resolved").await;

    // Cancel the collector right around backend completion; coordinator must still emit
    // `confirm.done` and clear the slot so the next turn is never hijacked.
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(55)).await;
        cancel_trigger.cancel();
    });
    let follow = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "sim",
        "general",
        None,
        "pt-BR",
        cancel,
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    if matches!(follow, DelegationOutcome::Interrupted { .. }) {
        let done = wait_for_meta_event(&mut live_rx, "confirm.done").await;
        assert_eq!(done["id"], "req_race_done");
        assert_eq!(done["text"], "Relatório enviado.");
    }

    assert!(!fx.state.confirmations.has_active(&sess.session_id));
    let fresh = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Pergunta nova",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match fresh {
        DelegationOutcome::Completed { text, .. } => assert_eq!(text, "Resposta nova."),
        other => panic!("expected fresh turn, got {other:?}"),
    }
}

fn strong_turn(request_id: &str, description: &str) -> ScriptedTurn {
    ScriptedTurn {
        approvals: vec![ScriptedApproval {
            request_id: request_id.into(),
            description: format!("[strong] {description}"),
            execution_generation: Some(1),
        }],
        reply_on_approve: "Ação executada.".into(),
        reply_on_deny: "Ação cancelada.".into(),
        post_approval_delay: Duration::ZERO,
    }
}

fn parse_test_digest(phrase: &str) -> [u8; 32] {
    let hex = phrase_sha256_hex(phrase);
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
    }
    out
}

#[tokio::test]
async fn strong_voice_confirmation_needs_phrase_supports_split_partials_and_hides_prefix() {
    let hermes = spawn_fake_hermes(vec![
        strong_turn("req_s1", "Destrancar porta"),
        strong_turn("req_s2", "Abrir portão"),
    ])
    .await;
    let approvals = Arc::clone(&hermes.approvals_seen);
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    fx.state
        .confirmations
        .set_phrase_digest(Some(parse_test_digest("lua azul de cobre")));

    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    // 1. Strong prefix is stripped from outcome, model text, and confirm.request event.
    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Destranca a porta",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match &first {
        DelegationOutcome::NeedsConfirmation {
            description,
            strong,
            plain_yes_rejected,
            phrase_configured,
        } => {
            assert_eq!(description, "Destrancar porta");
            assert!(*strong);
            assert!(!plain_yes_rejected);
            assert!(*phrase_configured);
        }
        other => panic!("expected strong NeedsConfirmation, got {other:?}"),
    }
    for (lang, codex, must_have) in [
        ("pt-BR", false, "frase de confirmação"),
        ("pt-BR", true, "delegue novamente"),
        ("en-US", false, "confirmation phrase"),
        ("en-US", true, "hand off again"),
    ] {
        let prompt = first.to_voice_response_text_for(lang, codex);
        assert!(!prompt.contains("[strong]"), "prefix leaked: {prompt}");
        assert!(prompt.contains(must_have), "{lang}/{codex}: {prompt}");
    }

    let req_ev = wait_for_meta_event(&mut live_rx, "confirm.request").await;
    assert_eq!(req_ev["strong"], true);
    assert_eq!(req_ev["text"], "Destrancar porta");

    // 2. Plain "sim" must NOT approve; follow-up delegation re-asks explaining why.
    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    assert_eq!(
        fx.state
            .confirmations
            .on_user_final(&sess.session_id, "sim"),
        SpeechConfirmCheck::StrongPending
    );
    assert!(approvals.lock().unwrap().is_empty());

    let reask = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "sim",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match &reask {
        DelegationOutcome::NeedsConfirmation {
            strong,
            plain_yes_rejected,
            ..
        } => {
            assert!(*strong);
            assert!(*plain_yes_rejected);
        }
        other => panic!("expected strong re-ask, got {other:?}"),
    }
    assert!(
        reask
            .to_voice_response_text("pt-BR")
            .contains("só 'sim' não basta")
    );
    assert!(
        reask
            .to_voice_response_text("en-US")
            .contains("plain 'yes' is not enough")
    );

    // 3. Re-asked -> reversed words across partial + final must not match by double-appending;
    //    then split phrase across partial fragments approves immediately on the partial.
    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    assert_eq!(
        fx.state.confirmations.on_user_partial_fragment(
            &sess.session_id,
            "de cobre lua azul",
            "de cobre lua azul",
        ),
        SpeechConfirmCheck::StrongPending
    );
    assert_eq!(
        fx.state
            .confirmations
            .on_user_final(&sess.session_id, "de cobre lua azul"),
        SpeechConfirmCheck::StrongPending
    );
    fx.state.confirmations.end_user_turn(&sess.session_id);
    assert_eq!(
        fx.state.confirmations.on_user_partial_fragment(
            &sess.session_id,
            "pode ir lua azul",
            "pode ir lua azul",
        ),
        SpeechConfirmCheck::StrongPending
    );
    assert_eq!(
        fx.state.confirmations.on_user_partial_fragment(
            &sess.session_id,
            " de cobre",
            "pode ir lua azul de cobre",
        ),
        SpeechConfirmCheck::StrongApproved
    );
    let res_ev = wait_for_meta_event(&mut live_rx, "confirm.resolved").await;
    assert_eq!(res_ev["approved"], true);
    assert_eq!(res_ev["by"], "voice");

    let done = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "ok",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match done {
        DelegationOutcome::Completed { text, .. } => assert_eq!(text, "Ação executada."),
        other => panic!("expected Completed, got {other:?}"),
    }

    // 4. Refusal ("não") still denies a strong confirmation immediately.
    let second = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Abre o portão",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(
        second,
        DelegationOutcome::NeedsConfirmation { strong: true, .. }
    ));
    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "não");
    let denied = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "não",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match denied {
        DelegationOutcome::Completed { text, .. } => assert_eq!(text, "Ação cancelada."),
        other => panic!("expected Completed after deny, got {other:?}"),
    }
    assert_eq!(approvals.lock().unwrap()[0]["choice"], "once");
    assert_eq!(approvals.lock().unwrap()[1]["choice"], "deny");
}

#[tokio::test]
async fn strong_confirmation_claims_phrase_over_pending_coding_plan() {
    let hermes = spawn_fake_hermes(vec![strong_turn("req_claim", "Destrancar porta")]).await;
    let phrase = "lua azul de cobre";
    let phrase_hash = phrase_sha256_hex(phrase);

    // Fake coding webhook to accept `coding.plan` and verify `coding.execute` is NEVER sent.
    let webhook = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let webhook_url = format!("http://{}/hook", webhook.local_addr().unwrap());
    let hook_events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_events_srv = Arc::clone(&hook_events);
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = webhook.accept().await {
            let events_c = Arc::clone(&hook_events_srv);
            tokio::spawn(async move {
                let (_, body) = read_http(&mut sock).await;
                let parsed: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                if let Some(ev) = parsed["event"].as_str() {
                    events_c.lock().unwrap().push(ev.to_string());
                }
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await;
            });
        }
    });

    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    fx.state
        .confirmations
        .set_phrase_digest(Some(parse_test_digest(phrase)));

    let coding_reg = CodingDispatchRegistry::new(&CodingDispatchConfig {
        enabled: true,
        webhook_url: Some(webhook_url),
        hmac_secret_file: None,
        hmac_secret_env: None,
        hmac_secret: SecretBytes(b"0123456789abcdef0123".to_vec()),
        magic_phrase_sha256: Some(phrase_hash),
        allowed_projects: vec!["api".into()],
        allowed_subjects: vec!["alice".into()],
        approval_ttl_secs: 300,
    });
    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let _cgen = coding_reg.begin(&sess.session_id, &principal).unwrap();
    let dispatch = coding_reg.get(&sess.session_id).unwrap();
    dispatch
        .plan("api", "Fix bug", "Fix the bug")
        .await
        .unwrap();
    assert!(dispatch.status_text("en-US").contains("still waiting"));

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Destranca a porta",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(
        first,
        DelegationOutcome::NeedsConfirmation { strong: true, .. }
    ));
    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);

    // Strong confirmation claims the phrase first; coding dispatch must NOT receive it.
    let check = fx
        .state
        .confirmations
        .check_strong_phrase(&sess.session_id, phrase);
    assert_eq!(check, SpeechConfirmCheck::StrongApproved);
    assert!(
        dispatch.status_text("en-US").contains("still waiting"),
        "coding plan must remain pending"
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(*hook_events.lock().unwrap(), vec!["coding.plan"]);
}

#[tokio::test]
async fn strong_confirmation_without_phrase_is_tap_only_on_voice() {
    let hermes = spawn_fake_hermes(vec![strong_turn("req_tap_only", "Destrancar porta")]).await;
    let approvals = Arc::clone(&hermes.approvals_seen);
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
    assert!(!fx.state.confirmations.has_phrase_configured());

    let principal = web_principal("alice");
    let sess = fx
        .state
        .store
        .create_session("alice", "voice-web", "assistant", "voice", &[])
        .unwrap();
    let (live_tx, mut live_rx) = mpsc::channel(32);
    let _gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);

    let first = execute_delegation(
        Arc::clone(&fx.state),
        &principal,
        &sess.session_id,
        "Destranca a porta",
        "general",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match &first {
        DelegationOutcome::NeedsConfirmation {
            strong,
            phrase_configured,
            ..
        } => {
            assert!(*strong);
            assert!(!phrase_configured);
        }
        other => panic!("expected tap-only strong NeedsConfirmation, got {other:?}"),
    }
    let prompt_pt = first.to_voice_response_text("pt-BR");
    assert!(prompt_pt.contains("tocar em Confirmar"));
    assert!(!prompt_pt.contains("frase de confirmação"));
    let prompt_en = first.to_voice_response_text("en-US");
    assert!(prompt_en.contains("tap Confirm"));
    assert!(!prompt_en.contains("confirmation phrase"));

    fx.state.confirmations.on_question_sent(&sess.session_id);
    fx.state
        .confirmations
        .on_assistant_transcript(&sess.session_id);
    fx.state
        .confirmations
        .on_user_final(&sess.session_id, "sim");
    assert!(approvals.lock().unwrap().is_empty());

    fx.state
        .confirmations
        .resolve_by_tap(&sess.session_id, "req_tap_only", true)
        .unwrap();
    let done = wait_for_meta_event(&mut live_rx, "confirm.done").await;
    assert_eq!(done["text"], "Ação executada.");
    assert_eq!(approvals.lock().unwrap()[0]["choice"], "once");
}

#[tokio::test]
async fn strong_confirmation_in_text_chat_accepts_cookie_sim_and_blocks_bearer() {
    let hermes = spawn_fake_hermes(vec![
        strong_turn("req_txt_web", "Destrancar porta"),
        strong_turn("req_txt_bearer", "Abrir portão"),
    ])
    .await;
    let approvals = Arc::clone(&hermes.approvals_seen);
    let mut bearer = notify_token("cli", "tok-alice", "alice", "session:chat");
    bearer.channel = "voice-web".into();
    let fx = spawn_gateway_with_hermes(hermes.base_url, vec![bearer]).await;
    fx.state
        .confirmations
        .set_phrase_digest(Some(parse_test_digest("lua azul de cobre")));
    let alice_cookie = cookie(&fx.base, "alice", "alice-pass").await;
    let client = reqwest::Client::new();

    // 1. Logged-in web cookie text chat: asks without mentioning phrase, accepts typed "sim".
    let q_web: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "Destranca a porta" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let q_body = q_web["reply"]["body"].as_str().unwrap();
    assert!(q_body.contains("Destrancar porta"), "{q_body}");
    assert!(!q_body.contains("[strong]"), "{q_body}");
    assert!(!q_body.contains("frase"), "{q_body}");

    let ok_web: Value = client
        .post(format!("{}/v1/web/messages", fx.base))
        .header("Cookie", &alice_cookie)
        .json(&json!({ "text": "sim" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ok_web["reply"]["body"], "Ação executada.");
    assert_eq!(approvals.lock().unwrap()[0]["choice"], "once");

    // 2. Bearer-originated turn with strong approval: bearer cannot approve it at all.
    let created: Value = client
        .post(format!("{}/v1/sessions", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sid = created["session_id"].as_str().unwrap();

    let q_bearer: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "text": "Abre o portão" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(q_bearer["status"], "needs_confirmation");
    assert!(!q_bearer["text"].as_str().unwrap().contains("[strong]"));
    assert!(!q_bearer["text"].as_str().unwrap().contains("frase"));

    let blocked: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "text": "sim" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(blocked["status"], "needs_confirmation");
    assert_eq!(approvals.lock().unwrap().len(), 1);

    let denied: Value = client
        .post(format!("{}/v1/sessions/{sid}/turns", fx.base))
        .bearer_auth("tok-alice")
        .json(&json!({ "text": "não" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(denied["text"], "Ação cancelada.");
    assert_eq!(approvals.lock().unwrap()[1]["choice"], "deny");
}

#[tokio::test]
async fn a_refusal_word_inside_the_phrase_approves_but_around_it_denies() {
    for (answer, expected) in [
        ("Nunca é tarde.", SpeechConfirmCheck::StrongApproved),
        ("Não, nunca é tarde", SpeechConfirmCheck::StrongPending),
        ("Nunca!", SpeechConfirmCheck::StrongPending),
    ] {
        let hermes = spawn_fake_hermes(vec![strong_turn("req_w", "Destrancar porta")]).await;
        let approvals = Arc::clone(&hermes.approvals_seen);
        let fx = spawn_gateway_with_hermes(hermes.base_url, vec![]).await;
        fx.state
            .confirmations
            .set_phrase_digest(Some(parse_test_digest("nunca é tarde")));
        let sess = fx
            .state
            .store
            .create_session("alice", "voice-web", "assistant", "voice", &[])
            .unwrap();
        let (live_tx, _live_rx) = mpsc::channel(32);
        let _gen = fx.state.confirmations.begin_live(&sess.session_id, live_tx);
        execute_delegation(
            Arc::clone(&fx.state),
            &web_principal("alice"),
            &sess.session_id,
            "Destranca a porta",
            "general",
            None,
            "pt-BR",
            CancellationToken::new(),
            None,
            false,
            DelegationDepth::Quick,
        )
        .await;
        fx.state.confirmations.on_question_sent(&sess.session_id);
        fx.state
            .confirmations
            .on_assistant_transcript(&sess.session_id);

        let check = fx
            .state
            .confirmations
            .on_user_final(&sess.session_id, answer);
        assert_eq!(check, expected, "{answer}");
        for _ in 0..100 {
            if !approvals.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let seen = format!("{:?}", approvals.lock().unwrap());
        let choice = if expected == SpeechConfirmCheck::StrongApproved {
            "once"
        } else {
            "deny"
        };
        assert!(seen.contains(choice), "{answer}: {seen}");
    }
}
