//! Unit and end-to-end HTTP/SSE integration tests for agenttalk-gateway.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use agenttalk_gateway::adapters::hermes::HermesAdapter;
use agenttalk_gateway::adapters::{AgentAdapter, TurnEvent, TurnRequest};
use agenttalk_gateway::auth::{
    Authenticator, require_channel_access, require_session_ownership,
    validate_shared_context_channels,
};
use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, DelegationDepth, GatewayConfig,
    HermesTransport, ServerConfig, TokenPrincipal, VoiceConfig, WebConfig,
};
use agenttalk_gateway::policy::{
    Sensitivity, authorize_turn_intent, build_adapter_prompt, is_personal_query,
};
use agenttalk_gateway::server::{GatewayState, build_router};

fn scopes(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn mock_agent(name: &str, supports_interrupt: bool, mock_delay_ms: u64) -> AgentConfig {
    AgentConfig {
        name: name.into(),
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
        supports_interrupt,
        mock_delay_ms,
        models: AgentModelsConfig::default(),
        voice: AgentVoiceConfig::default(),
    }
}

async fn spawn_test_server() -> (String, TempDir, tokio::task::JoinHandle<()>) {
    let tmp = TempDir::new().expect("tempdir");
    let mut agents = BTreeMap::new();
    agents.insert("assistant".into(), mock_agent("assistant", true, 0));
    agents.insert("slow".into(), mock_agent("slow", true, 400));
    agents.insert("no_interrupt".into(), mock_agent("no_interrupt", false, 0));

    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("gateway.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig::default(),
        web: WebConfig::default(),
        agents,
        tokens: vec![
            TokenPrincipal {
                client_id: "voice-owner".into(),
                subject: "owner".into(),
                display_name: None,
                token: "tok-owner".into(),
                channel: "voice-desktop".into(),
                agent: "assistant".into(),
                scopes: scopes(&["session:chat", "personal:read", "context:share"]),
                allowed_context_sources: vec!["cli".into()],
                allowed_notify_subjects: vec![],
            },
            TokenPrincipal {
                client_id: "cli-owner".into(),
                subject: "owner".into(),
                display_name: None,
                token: "tok-cli".into(),
                channel: "cli".into(),
                agent: "assistant".into(),
                scopes: scopes(&["session:chat", "personal:read"]),
                allowed_context_sources: vec![],
                allowed_notify_subjects: vec![],
            },
            TokenPrincipal {
                client_id: "guest-no-personal".into(),
                subject: "guest".into(),
                display_name: None,
                token: "tok-guest".into(),
                channel: "guest-voice".into(),
                agent: "assistant".into(),
                scopes: scopes(&["session:chat"]),
                allowed_context_sources: vec![],
                allowed_notify_subjects: vec![],
            },
            TokenPrincipal {
                client_id: "voice-slow".into(),
                subject: "owner".into(),
                display_name: None,
                token: "tok-slow".into(),
                channel: "voice-slow".into(),
                agent: "slow".into(),
                scopes: scopes(&["session:chat"]),
                allowed_context_sources: vec![],
                allowed_notify_subjects: vec![],
            },
            TokenPrincipal {
                client_id: "voice-no-int".into(),
                subject: "owner".into(),
                display_name: None,
                token: "tok-noint".into(),
                channel: "voice-noint".into(),
                agent: "no_interrupt".into(),
                scopes: scopes(&["session:chat"]),
                allowed_context_sources: vec![],
                allowed_notify_subjects: vec![],
            },
        ],
        web_users: vec![],
    };

    let state = GatewayState::new(cfg).expect("gateway state");
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), tmp, handle)
}

#[test]
fn auth_policy_and_channel_isolation() {
    let owner = TokenPrincipal {
        client_id: "voice-1".into(),
        subject: "user-a".into(),
        display_name: None,
        token: "tok-voice".into(),
        channel: "voice-desktop".into(),
        agent: "assistant".into(),
        scopes: scopes(&["session:chat", "personal:read", "context:share"]),
        allowed_context_sources: vec!["cli".into()],
        allowed_notify_subjects: vec![],
    };
    let guest = TokenPrincipal {
        client_id: "guest-1".into(),
        subject: "user-a".into(),
        display_name: None,
        token: "tok-guest".into(),
        channel: "guest-cli".into(),
        agent: "assistant".into(),
        scopes: scopes(&["session:chat"]),
        allowed_context_sources: vec![],
        allowed_notify_subjects: vec![],
    };
    let auth = Authenticator::new(vec![owner.clone(), guest.clone()]);

    assert_eq!(
        auth.authenticate(Some("Bearer tok-voice"))
            .unwrap()
            .client_id,
        "voice-1"
    );
    assert_eq!(
        auth.authenticate(None).unwrap_err().status,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        auth.authenticate(Some("Bearer wrong")).unwrap_err().status,
        StatusCode::UNAUTHORIZED
    );

    assert!(is_personal_query("O que eu tenho na minha agenda hoje?"));
    assert!(is_personal_query("Quais são minhas tarefas pendentes?"));
    assert!(is_personal_query("What do you remember about me?"));
    assert!(!is_personal_query("Qual é a capital do Brasil?"));

    assert_eq!(
        authorize_turn_intent(&owner, "O que tem na minha agenda hoje?", "auto").unwrap(),
        Sensitivity::Personal
    );
    let denied =
        authorize_turn_intent(&guest, "O que tem na minha agenda hoje?", "auto").unwrap_err();
    assert_eq!(denied.status, StatusCode::FORBIDDEN);
    assert_eq!(denied.required_scope, Some("personal:read"));

    assert_eq!(
        require_channel_access(&owner, None).unwrap(),
        "voice-desktop"
    );
    assert_eq!(
        require_channel_access(&owner, Some("telegram"))
            .unwrap_err()
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        require_session_ownership(&guest, "user-a", "voice-desktop")
            .unwrap_err()
            .status,
        StatusCode::FORBIDDEN
    );

    assert_eq!(
        validate_shared_context_channels(&owner, &["cli".into()]).unwrap(),
        vec!["cli".to_string()]
    );
    assert_eq!(
        validate_shared_context_channels(&owner, &["telegram".into()])
            .unwrap_err()
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        validate_shared_context_channels(&guest, &["cli".into()])
            .unwrap_err()
            .required_scope,
        Some("context:share")
    );

    let prompt = build_adapter_prompt(
        "Resumo da agenda",
        Sensitivity::Personal,
        true,
        &[("cli".into(), "User: oi | Reply: olá".into())],
    );
    assert!(prompt.contains("read-only personal query"));
    assert!(prompt.contains("(cli): User: oi | Reply: olá"));
}

#[tokio::test]
async fn http_contract_open_resume_personal_refusal_sse_and_interrupt() {
    let (base, _tmp, server_task) = spawn_test_server().await;
    let client = reqwest::Client::new();

    // /healthz & /v1/capabilities
    let health: Value = client
        .get(format!("{base}/healthz"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");

    let unauth = client
        .get(format!("{base}/v1/capabilities"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let caps: Value = client
        .get(format!("{base}/v1/capabilities"))
        .bearer_auth("tok-owner")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(caps["channel"], "voice-desktop");
    assert_eq!(caps["features"]["personal_read"], true);
    assert_eq!(caps["features"]["shared_context"], true);

    // Open session
    let open_resp = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-owner")
        .json(&json!({ "title": "Voice test" }))
        .send()
        .await
        .unwrap();
    assert_eq!(open_resp.status(), StatusCode::CREATED);
    let sess: Value = open_resp.json().await.unwrap();
    let sid = sess["session_id"].as_str().unwrap().to_string();
    assert_eq!(sess["resumed"], false);

    // Turn 1 (general)
    let t1: Value = client
        .post(format!("{base}/v1/sessions/{sid}/turns"))
        .bearer_auth("tok-owner")
        .json(&json!({ "text": "Olá" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(t1["sensitivity"], "general");
    assert!(t1["text"].as_str().unwrap().contains("[general] Olá"));

    // Resume session
    let res_resp = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-owner")
        .json(&json!({ "session_id": sid, "resume": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(res_resp.status(), StatusCode::OK);
    let resumed: Value = res_resp.json().await.unwrap();
    assert_eq!(resumed["resumed"], true);

    // Turn 2 verifies resumed backend session
    let t2: Value = client
        .post(format!("{base}/v1/sessions/{sid}/turns"))
        .bearer_auth("tok-owner")
        .json(&json!({ "text": "Continuando" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        t2["text"]
            .as_str()
            .unwrap()
            .contains("[resumed:1] Continuando")
    );

    // Turn 3: personal read-only query succeeds with personal:read
    let t3: Value = client
        .post(format!("{base}/v1/sessions/{sid}/turns"))
        .bearer_auth("tok-owner")
        .json(&json!({ "text": "O que eu tenho na minha agenda hoje?" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(t3["sensitivity"], "personal");
    assert!(t3["text"].as_str().unwrap().contains("[personal-read]"));

    // Cross-channel access refused
    let cross = client
        .get(format!("{base}/v1/sessions/{sid}"))
        .bearer_auth("tok-cli")
        .send()
        .await
        .unwrap();
    assert_eq!(cross.status(), StatusCode::FORBIDDEN);

    // Guest without personal:read refused on personal query
    let guest_sess: Value = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-guest")
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let gsid = guest_sess["session_id"].as_str().unwrap();
    let refused_resp = client
        .post(format!("{base}/v1/sessions/{gsid}/turns"))
        .bearer_auth("tok-guest")
        .json(&json!({ "text": "O que eu tenho na minha agenda hoje?" }))
        .send()
        .await
        .unwrap();
    assert_eq!(refused_resp.status(), StatusCode::FORBIDDEN);
    let refused: Value = refused_resp.json().await.unwrap();
    assert_eq!(refused["error"]["required_scope"], "personal:read");

    // Authorized shared context + SSE streaming
    let cli_sess: Value = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-cli")
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let _ = client
        .post(format!(
            "{base}/v1/sessions/{}/turns",
            cli_sess["session_id"].as_str().unwrap()
        ))
        .bearer_auth("tok-cli")
        .json(&json!({ "text": "Nota CLI" }))
        .send()
        .await
        .unwrap();

    let denied_shared = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-owner")
        .json(&json!({ "shared_context": { "from_channels": ["telegram"] } }))
        .send()
        .await
        .unwrap();
    assert_eq!(denied_shared.status(), StatusCode::FORBIDDEN);

    let voice_shared: Value = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-owner")
        .json(&json!({ "shared_context": { "from_channels": ["cli"] } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let vsid = voice_shared["session_id"].as_str().unwrap();

    let sse_text = client
        .post(format!("{base}/v1/sessions/{vsid}/turns"))
        .bearer_auth("tok-owner")
        .header("Accept", "text/event-stream")
        .json(&json!({ "text": "Oi streaming", "stream": true }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_text.contains("event: turn.started"));
    assert!(sse_text.contains("event: text.delta"));
    assert!(sse_text.contains("event: turn.completed"));

    // Interrupt active turn
    let slow_sess: Value = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-slow")
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let slow_sid = slow_sess["session_id"].as_str().unwrap().to_string();

    let turn_client = client.clone();
    let turn_url = format!("{base}/v1/sessions/{slow_sid}/turns");
    let turn_task = tokio::spawn(async move {
        turn_client
            .post(turn_url)
            .bearer_auth("tok-slow")
            .json(&json!({ "text": "Demora" }))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(80)).await;

    let intr: Value = client
        .post(format!("{base}/v1/sessions/{slow_sid}/interrupt"))
        .bearer_auth("tok-slow")
        .json(&json!({ "reason": "barge_in" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(intr["interrupted"], true);
    let slow_result = turn_task.await.unwrap();
    assert_eq!(slow_result["interrupted"], true);

    // Unsupported interrupt returns 501
    let noint_sess: Value = client
        .post(format!("{base}/v1/sessions"))
        .bearer_auth("tok-noint")
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let noint_resp = client
        .post(format!(
            "{base}/v1/sessions/{}/interrupt",
            noint_sess["session_id"].as_str().unwrap()
        ))
        .bearer_auth("tok-noint")
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(noint_resp.status(), StatusCode::NOT_IMPLEMENTED);

    // Close session
    let closed: Value = client
        .delete(format!("{base}/v1/sessions/{slow_sid}"))
        .bearer_auth("tok-slow")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(closed["status"], "closed");

    server_task.abort();
}

fn agent_with_models(models: AgentModelsConfig) -> AgentConfig {
    AgentConfig {
        name: "assistant".into(),
        adapter: AdapterKind::Hermes,
        transport: HermesTransport::Cli,
        profile: "default".into(),
        ssh_host: String::new(),
        hermes_bin: "hermes".into(),
        source_prefix: "agenttalk-proto".into(),
        general_toolsets: vec![],
        personal_read_toolsets: vec![],
        read_only_guardrail: true,
        reasoning: "medium".into(),
        model: "agent-default".into(),
        models,
        base_url: String::new(),
        api_key_env: String::new(),
        api_key: String::new(),
        supports_interrupt: true,
        mock_delay_ms: 0,
        voice: AgentVoiceConfig::default(),
    }
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

fn depth_request(depth: DelegationDepth) -> TurnRequest {
    TurnRequest {
        turn_id: "t1".into(),
        session_id: "s1".into(),
        channel: "voice-desktop".into(),
        prompt: "hello".into(),
        raw_user_text: "hello".into(),
        sensitivity: Sensitivity::General,
        backend_session_id: None,
        timeout_seconds: 10.0,
        depth,
        confirm: None,
    }
}

/// Model-by-need: the delegation depth picks `-m`/`--reasoning`, each falling back to the
/// agent's own value when the depth does not configure one.
#[test]
fn hermes_adapter_picks_model_and_reasoning_by_delegation_depth() {
    let tuned = AgentModelsConfig {
        quick: Some("fast-model".into()),
        deep: Some("strong-model".into()),
        quick_reasoning: Some("low".into()),
        deep_reasoning: None,
    };
    let adapter = HermesAdapter::new(agent_with_models(tuned));

    let (_, quick) = adapter.build_cli_command(&depth_request(DelegationDepth::Quick));
    assert_eq!(flag_value(&quick, "-m").as_deref(), Some("fast-model"));
    assert_eq!(flag_value(&quick, "--reasoning").as_deref(), Some("low"));

    let (_, deep) = adapter.build_cli_command(&depth_request(DelegationDepth::Deep));
    assert_eq!(flag_value(&deep, "-m").as_deref(), Some("strong-model"));
    // deep_reasoning is unset, so the agent's own effort applies.
    assert_eq!(flag_value(&deep, "--reasoning").as_deref(), Some("medium"));

    let plain = HermesAdapter::new(agent_with_models(AgentModelsConfig::default()));
    for depth in [DelegationDepth::Quick, DelegationDepth::Deep] {
        let (_, args) = plain.build_cli_command(&depth_request(depth));
        assert_eq!(flag_value(&args, "-m").as_deref(), Some("agent-default"));
        assert_eq!(flag_value(&args, "--reasoning").as_deref(), Some("medium"));
    }
}

#[tokio::test]
async fn hermes_cli_command_stream_json_and_interruption() {
    let ssh_cfg = AgentConfig {
        name: "assistant".into(),
        adapter: AdapterKind::Hermes,
        transport: HermesTransport::Cli,
        profile: "custom-profile".into(),
        ssh_host: "remote-hermes".into(),
        hermes_bin: "hermes".into(),
        source_prefix: "agenttalk-proto".into(),
        general_toolsets: vec!["web".into()],
        personal_read_toolsets: vec!["memory".into(), "session_search".into()],
        read_only_guardrail: true,
        reasoning: "low".into(),
        model: String::new(),
        base_url: String::new(),
        api_key_env: String::new(),
        api_key: String::new(),
        supports_interrupt: true,
        mock_delay_ms: 0,
        models: AgentModelsConfig::default(),
        voice: AgentVoiceConfig::default(),
    };
    let ssh_adapter = HermesAdapter::new(ssh_cfg);

    let general_req = TurnRequest {
        turn_id: "t1".into(),
        session_id: "s1".into(),
        channel: "voice-desktop".into(),
        prompt: "hello".into(),
        raw_user_text: "hello".into(),
        sensitivity: Sensitivity::General,
        backend_session_id: None,
        timeout_seconds: 10.0,
        depth: DelegationDepth::Quick,
        confirm: None,
    };
    let (program, args) = ssh_adapter.build_cli_command(&general_req);
    assert_eq!(program, "ssh");
    assert_eq!(args[4], "remote-hermes");
    let remote_cmd = &args[5];
    assert!(remote_cmd.contains("-p custom-profile"));
    assert!(remote_cmd.contains("--source cli"));
    assert!(remote_cmd.contains("--continue agenttalk-proto-voice-desktop-s1 --create-if-missing"));
    assert!(remote_cmd.contains("-t web"));
    assert!(!remote_cmd.contains("memory"));
    assert!(remote_cmd.contains("--reasoning low"));

    let personal_req = TurnRequest {
        sensitivity: Sensitivity::Personal,
        backend_session_id: Some("hermes_sess_123".into()),
        ..general_req
    };
    let (_, pargs) = ssh_adapter.build_cli_command(&personal_req);
    assert!(pargs[5].contains("--resume hermes_sess_123"));
    assert!(pargs[5].contains("-t memory,session_search"));

    // Fake local Hermes executable to verify stream-json parsing & interruption
    let tmp = TempDir::new().unwrap();
    let script = tmp.path().join("fake_hermes.sh");
    fs::write(
        &script,
        r#"#!/bin/sh
prompt="$(cat)"
printf '{"type":"system","subtype":"init","session_id":"hs_abc"}\n'
printf '{"type":"tool_use","name":"memory","input":{"secret":"hidden"}}\n'
printf '{"type":"text","text":"Olá "}\n'
case "$prompt" in
  *SLOW*) sleep 5 ;;
esac
printf '{"type":"text","text":"mundo"}\n'
printf '{"type":"result","session_id":"hs_abc","exit_code":0,"text":"Olá mundo"}\n'
"#,
    )
    .unwrap();
    let mut perms = fs::metadata(&script).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script, perms).unwrap();

    let local_cfg = AgentConfig {
        name: "assistant".into(),
        adapter: AdapterKind::Hermes,
        transport: HermesTransport::Cli,
        profile: "default".into(),
        ssh_host: String::new(),
        hermes_bin: script.to_string_lossy().into_owned(),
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
        voice: AgentVoiceConfig::default(),
    };
    let local_adapter = HermesAdapter::new(local_cfg);

    let (ev_tx, mut ev_rx) = mpsc::channel::<TurnEvent>(16);
    let fast_req = TurnRequest {
        turn_id: "t1".into(),
        session_id: "s1".into(),
        channel: "voice-desktop".into(),
        prompt: "FAST".into(),
        raw_user_text: "FAST".into(),
        sensitivity: Sensitivity::Personal,
        backend_session_id: None,
        timeout_seconds: 10.0,
        depth: DelegationDepth::Quick,
        confirm: None,
    };
    let res = local_adapter
        .run_turn(fast_req.clone(), CancellationToken::new(), Some(ev_tx))
        .await
        .unwrap();
    assert_eq!(res.text, "Olá mundo");
    assert_eq!(res.backend_session_id.as_deref(), Some("hs_abc"));
    assert!(!res.interrupted);

    let mut tool_events = Vec::new();
    while let Ok(ev) = ev_rx.try_recv() {
        if ev.event_type == "tool.started" {
            tool_events.push(ev.payload);
        }
    }
    assert_eq!(tool_events, vec![json!({ "tool": "memory" })]);

    // Interruption test
    let slow_req = TurnRequest {
        turn_id: "t2".into(),
        prompt: "SLOW".into(),
        raw_user_text: "SLOW".into(),
        sensitivity: Sensitivity::General,
        ..fast_req
    };
    let cancel = CancellationToken::new();
    let cancel_clone = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        cancel_clone.cancel();
    });
    let started = Instant::now();
    let intr_res = local_adapter
        .run_turn(slow_req, cancel, None)
        .await
        .unwrap();
    assert!(intr_res.interrupted);
    assert_eq!(intr_res.status, "interrupted");
    assert!(started.elapsed() < Duration::from_secs(2));
}
