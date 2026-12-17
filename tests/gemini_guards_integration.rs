//! Integration tests for the Gemini Live safety guards: fail-closed metering errors, the periodic
//! spend tick (cutoff date + wall-clock floor), bounded deferred hard stops, repeated GoAway
//! reconnects, AI Studio pre-flight budget checks and per-turn transcript accumulation.
//! The guards run on shortened timings through `run_gemini_live_session_with_timing`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message as WsMessage;

use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, AiStudioBackendConfig,
    GatewayConfig, GeminiBackendKind, GeminiPricingConfig, GeminiVoiceConfig, HermesTransport,
    ServerConfig, SpendBudgetConfig, SpendPeriod, TokenPrincipal, VoiceConfig, WebConfig,
};
use agenttalk_gateway::server::GatewayState;
use agenttalk_gateway::voice::delegation::TranscriptRingBuffer;
use agenttalk_gateway::voice::gemini_live::{
    GeminiLiveParams, GeminiLiveTiming, run_gemini_live_session_with_timing,
};
use agenttalk_gateway::voice::meter::GeminiUsageTokens;
use agenttalk_gateway::voice::{EngineExitReason, LiveClientEvent, LiveServerEvent};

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
                gemini_voice: Some("Charon".into()),
                ..AgentVoiceConfig::default()
            },
        },
    );
    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("guards.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice,
        web: WebConfig::default(),
        agents,
        tokens: vec![owner()],
        web_users: vec![],
    };
    GatewayState::new(cfg).unwrap()
}

/// $1 per audio token so cost assertions are exact; margin 1.0.
fn unit_pricing() -> GeminiPricingConfig {
    GeminiPricingConfig {
        audio_input_per_1m_usd: 1_000_000.0,
        audio_output_per_1m_usd: 1_000_000.0,
        text_input_per_1m_usd: 1_000_000.0,
        text_output_per_1m_usd: 1_000_000.0,
    }
}

fn studio_voice(addr: std::net::SocketAddr, budget: SpendBudgetConfig) -> VoiceConfig {
    VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::AiStudio],
            safety_margin_multiplier: 1.0,
            pricing: unit_pricing(),
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "mock-key".into(),
                endpoint: format!("ws://{addr}"),
                budget,
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    }
}

fn roomy_budget() -> SpendBudgetConfig {
    SpendBudgetConfig {
        period: SpendPeriod::MonthlyUtc,
        credit_usd: 1_000_000.0,
        warn_usd: 800_000.0,
        soft_stop_usd: 900_000.0,
        hard_stop_usd: 1_000_000.0,
        expires_at: None,
    }
}

fn tight_budget() -> SpendBudgetConfig {
    SpendBudgetConfig {
        period: SpendPeriod::MonthlyUtc,
        credit_usd: 10.0,
        warn_usd: 5.0,
        soft_stop_usd: 8.0,
        hard_stop_usd: 10.0,
        expires_at: None,
    }
}

fn fast_timing() -> GeminiLiveTiming {
    GeminiLiveTiming {
        meter_tick: Duration::from_millis(100),
        hard_stop_deadline: Duration::from_millis(400),
    }
}

fn params(session: &str) -> GeminiLiveParams {
    GeminiLiveParams {
        backend: GeminiBackendKind::AiStudio,
        session_id: session.into(),
        language: "pt-BR".into(),
        output_sample_rate: 24_000,
        voice_name: "Charon".into(),
        display_name: "Assistant".into(),
        speaker_name: None,
        persona: None,
    }
}

struct Session {
    client_tx: mpsc::Sender<LiveClientEvent>,
    server_rx: mpsc::Receiver<LiveServerEvent>,
    join: JoinHandle<EngineExitReason>,
    buf: Arc<Mutex<TranscriptRingBuffer>>,
}

fn start_session(state: &Arc<GatewayState>, timing: GeminiLiveTiming) -> Session {
    let (client_tx, mut client_rx) = mpsc::channel::<LiveClientEvent>(32);
    let (server_tx, server_rx) = mpsc::channel::<LiveServerEvent>(256);
    let buf = Arc::new(Mutex::new(TranscriptRingBuffer::new(8)));
    let st = Arc::clone(state);
    let p = params("sess_guard");
    let buf_run = Arc::clone(&buf);
    let join = tokio::spawn(async move {
        run_gemini_live_session_with_timing(
            st,
            owner(),
            p,
            &mut client_rx,
            &server_tx,
            buf_run,
            timing,
        )
        .await
    });
    Session {
        client_tx,
        server_rx,
        join,
        buf,
    }
}

async fn wait_exit(session: Session, within: Duration) -> (EngineExitReason, Duration) {
    let started = Instant::now();
    let exit = tokio::time::timeout(within, session.join)
        .await
        .expect("session must terminate within the guard deadline")
        .unwrap();
    (exit, started.elapsed())
}

fn fallback_reason(exit: &EngineExitReason) -> (&str, u64) {
    match exit {
        EngineExitReason::Fallback {
            reason,
            cooldown_secs,
        } => (reason.as_str(), *cooldown_secs),
        other => panic!("expected Fallback, got {other:?}"),
    }
}

async fn accept_ws(
    listener: &TcpListener,
) -> tokio_tungstenite::WebSocketStream<tokio::net::TcpStream> {
    let (stream, _) = listener.accept().await.unwrap();
    tokio_tungstenite::accept_async(stream).await.unwrap()
}

fn text(v: Value) -> WsMessage {
    WsMessage::Text(v.to_string().into())
}

fn audio_frame() -> WsMessage {
    text(json!({
        "serverContent": {
            "modelTurn": { "parts": [{
                "inlineData": {
                    "mimeType": "audio/pcm;rate=24000",
                    "data": BASE64_STD.encode([0x10u8, 0, 0x20, 0, 0x30, 0])
                }
            }]}
        }
    }))
}

async fn wait_ready(session: &mut Session) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Ok(Some(LiveServerEvent::Ready { .. })) =
            tokio::time::timeout(Duration::from_millis(500), session.server_rx.recv()).await
        {
            return;
        }
    }
    panic!("never saw live.ready");
}

#[tokio::test]
async fn metering_error_on_usage_frame_fails_closed() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mock = tokio::spawn(async move {
        let ws = accept_ws(&listener).await;
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
        // Give the test time to break the ledger, then send a usage frame the gateway cannot book.
        tokio::time::sleep(Duration::from_millis(500)).await;
        tx.send(text(json!({
            "usageMetadata": { "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 1 }] }
        })))
        .await
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), rx.next()).await;
    });

    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, roomy_budget()));
    let mut session = start_session(&state, GeminiLiveTiming::default());
    wait_ready(&mut session).await;

    // Break the ledger behind the gateway's back (simulates a full disk / corrupted DB).
    let conn = rusqlite::Connection::open(&state.config.server.state_db).unwrap();
    conn.execute_batch("DROP TABLE gemini_usage_ledger;")
        .unwrap();

    let (exit, _) = wait_exit(session, Duration::from_secs(5)).await;
    assert_eq!(fallback_reason(&exit), ("gemini_meter_error", 900));
    mock.abort();
}

#[tokio::test]
async fn periodic_tick_enforces_cutoff_date_without_usage_frames() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mock = tokio::spawn(async move {
        let ws = accept_ws(&listener).await;
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
        // The bot is mid-sentence and the server never reports usage.
        tx.send(audio_frame()).await.unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(10), rx.next()).await;
    });

    let tmp = TempDir::new().unwrap();
    let mut budget = roomy_budget();
    budget.expires_at = Some(chrono::Utc::now() + chrono::Duration::milliseconds(700));
    let state = build_gateway(&tmp, studio_voice(addr, budget));
    // A long hard-stop deadline proves expiry is never deferred behind the speaking bot.
    let timing = GeminiLiveTiming {
        meter_tick: Duration::from_millis(100),
        hard_stop_deadline: Duration::from_secs(30),
    };
    let session = start_session(&state, timing);
    let (exit, elapsed) = wait_exit(session, Duration::from_secs(5)).await;
    assert_eq!(fallback_reason(&exit), ("gemini_budget_expired", 900));
    assert!(
        elapsed < Duration::from_secs(3),
        "cut off late: {elapsed:?}"
    );
    mock.abort();
}

#[tokio::test]
async fn wallclock_floor_is_billed_and_hits_the_cap_when_server_sends_no_usage() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mock = tokio::spawn(async move {
        let ws = accept_ws(&listener).await;
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(10), rx.next()).await;
    });

    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, tight_budget()));
    let session = start_session(&state, fast_timing());
    let (exit, _) = wait_exit(session, Duration::from_secs(5)).await;
    assert_eq!(fallback_reason(&exit), ("gemini_credit_cap_reached", 900));

    let spent = state
        .voice_meter
        .gemini_backend_spend(GeminiBackendKind::AiStudio, &tight_budget())
        .unwrap()
        .spent_usd;
    assert!(
        spent >= 10.0,
        "wall-clock floor must have been booked, got {spent}"
    );
    mock.abort();
}

#[tokio::test]
async fn deferred_hard_stop_is_cut_at_the_deadline_when_turn_never_completes() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mock = tokio::spawn(async move {
        let ws = accept_ws(&listener).await;
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
        tx.send(audio_frame()).await.unwrap(); // bot starts speaking...
        tokio::time::sleep(Duration::from_millis(100)).await;
        tx.send(text(json!({
            "usageMetadata": { "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 50 }] }
        })))
        .await
        .unwrap();
        // ...and `turnComplete` never arrives.
        let _ = tokio::time::timeout(Duration::from_secs(10), rx.next()).await;
    });

    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, tight_budget()));
    let timing = GeminiLiveTiming {
        meter_tick: Duration::from_secs(60),
        hard_stop_deadline: Duration::from_millis(500),
    };
    let session = start_session(&state, timing);
    let (exit, elapsed) = wait_exit(session, Duration::from_secs(5)).await;
    assert_eq!(fallback_reason(&exit), ("gemini_credit_cap_reached", 900));
    assert!(
        elapsed >= Duration::from_millis(450),
        "hard stop must be deferred while the bot speaks: {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(3),
        "deferral must be bounded: {elapsed:?}"
    );
    mock.abort();
}

#[tokio::test]
async fn deferred_hard_stop_fires_immediately_on_turn_complete() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mock = tokio::spawn(async move {
        let ws = accept_ws(&listener).await;
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
        tx.send(audio_frame()).await.unwrap();
        tx.send(text(json!({
            "usageMetadata": { "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 50 }] }
        })))
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        tx.send(text(json!({ "serverContent": { "turnComplete": true } })))
            .await
            .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(10), rx.next()).await;
    });

    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, tight_budget()));
    let timing = GeminiLiveTiming {
        meter_tick: Duration::from_secs(60),
        hard_stop_deadline: Duration::from_secs(8),
    };
    let session = start_session(&state, timing);
    let (exit, elapsed) = wait_exit(session, Duration::from_secs(5)).await;
    assert_eq!(fallback_reason(&exit), ("gemini_credit_cap_reached", 900));
    assert!(elapsed < Duration::from_secs(3), "{elapsed:?}");
    mock.abort();
}

#[tokio::test]
async fn multiple_goaway_cycles_keep_resuming_the_session() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let setups = Arc::new(Mutex::new(Vec::<Value>::new()));
    let setups_ref = Arc::clone(&setups);
    let mock = tokio::spawn(async move {
        for idx in 0..3 {
            let ws = accept_ws(&listener).await;
            let (mut tx, mut rx) = ws.split();
            if let Some(Ok(WsMessage::Text(t))) = rx.next().await {
                setups_ref
                    .lock()
                    .unwrap()
                    .push(serde_json::from_str(&t).unwrap());
            }
            tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
            tx.send(text(json!({
                "sessionResumptionUpdate": { "newHandle": format!("handle-{idx}"), "resumable": true }
            })))
            .await
            .unwrap();
            if idx < 2 {
                tx.send(text(json!({ "goAway": { "timeLeft": "1s" } })))
                    .await
                    .unwrap();
                let _ = tokio::time::timeout(Duration::from_secs(1), rx.next()).await;
            } else {
                let _ = tokio::time::timeout(Duration::from_secs(5), rx.next()).await;
            }
        }
    });

    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, roomy_budget()));
    let mut session = start_session(&state, GeminiLiveTiming::default());
    wait_ready(&mut session).await;

    // Wait for the third connection's setup, then close cleanly: it must not have fallen back.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && setups.lock().unwrap().len() < 3 {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        setups.lock().unwrap().len(),
        3,
        "two GoAway cycles must both reconnect"
    );
    assert!(
        !session.join.is_finished(),
        "session ended instead of resuming again"
    );
    session
        .client_tx
        .send(LiveClientEvent::Close)
        .await
        .unwrap();
    let (exit, _) = wait_exit(session, Duration::from_secs(5)).await;
    assert!(matches!(exit, EngineExitReason::ClientClosed), "{exit:?}");

    let setups = setups.lock().unwrap();
    assert_eq!(
        setups[1]["setup"]["sessionResumption"]["handle"],
        "handle-0"
    );
    assert_eq!(
        setups[2]["setup"]["sessionResumption"]["handle"],
        "handle-1"
    );
    mock.abort();
}

#[tokio::test]
async fn ai_studio_preflight_blocks_capped_or_expired_budget_without_connecting() {
    // (a) Monthly cap already consumed.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, tight_budget()));
    state
        .voice_meter
        .record_gemini_usage(
            GeminiBackendKind::AiStudio,
            "prev",
            "m",
            GeminiUsageTokens {
                audio_in: 11,
                ..GeminiUsageTokens::default()
            },
            &unit_pricing(),
            1.0,
            &tight_budget(),
        )
        .unwrap();
    let session = start_session(&state, fast_timing());
    let (exit, _) = wait_exit(session, Duration::from_secs(3)).await;
    assert_eq!(
        fallback_reason(&exit),
        ("ai_studio_credit_cap_reached", 900)
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(200), listener.accept())
            .await
            .is_err(),
        "no upstream connection may be opened once the cap is reached"
    );

    // (b) Cutoff date already passed.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let tmp2 = TempDir::new().unwrap();
    let mut expired = tight_budget();
    expired.expires_at = Some(chrono::Utc::now() - chrono::Duration::hours(1));
    let state2 = build_gateway(&tmp2, studio_voice(addr, expired));
    let session = start_session(&state2, fast_timing());
    let (exit, _) = wait_exit(session, Duration::from_secs(3)).await;
    assert_eq!(fallback_reason(&exit), ("ai_studio_budget_expired", 900));
    assert!(
        tokio::time::timeout(Duration::from_millis(200), listener.accept())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn ai_studio_preflight_runs_again_on_goaway_reconnect() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (go_tx, go_rx) = tokio::sync::oneshot::channel::<()>();
    let mock = tokio::spawn(async move {
        let ws = accept_ws(&listener).await;
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
        tx.send(text(json!({
            "sessionResumptionUpdate": { "newHandle": "h", "resumable": true }
        })))
        .await
        .unwrap();
        let _ = go_rx.await;
        tx.send(text(json!({ "goAway": { "timeLeft": "1s" } })))
            .await
            .unwrap();
        // A second connection must never be attempted.
        let second = tokio::time::timeout(Duration::from_secs(1), listener.accept()).await;
        assert!(
            second.is_err(),
            "reconnect must be blocked by the pre-flight"
        );
    });

    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, tight_budget()));
    let mut session = start_session(&state, GeminiLiveTiming::default());
    wait_ready(&mut session).await;

    // Cap is exhausted while the session is up (e.g. by a concurrent session), then GoAway arrives.
    state
        .voice_meter
        .record_gemini_usage(
            GeminiBackendKind::AiStudio,
            "other",
            "m",
            GeminiUsageTokens {
                audio_in: 11,
                ..GeminiUsageTokens::default()
            },
            &unit_pricing(),
            1.0,
            &tight_budget(),
        )
        .unwrap();
    go_tx.send(()).unwrap();

    let (exit, _) = wait_exit(session, Duration::from_secs(5)).await;
    assert_eq!(
        fallback_reason(&exit),
        ("ai_studio_credit_cap_reached", 900)
    );
    mock.await.unwrap();
}

#[tokio::test]
async fn transcript_fragments_are_committed_once_per_turn() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (turn_tx, turn_rx) = tokio::sync::oneshot::channel::<()>();
    let mock = tokio::spawn(async move {
        let ws = accept_ws(&listener).await;
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await;
        tx.send(text(json!({ "setupComplete": {} }))).await.unwrap();
        for frag in ["Oi, ", "tudo ", "bem?"] {
            tx.send(text(
                json!({ "serverContent": { "inputTranscription": { "text": frag } } }),
            ))
            .await
            .unwrap();
        }
        for frag in ["Tudo ", "ótimo", ", obrigado!"] {
            tx.send(text(
                json!({ "serverContent": { "outputTranscription": { "text": frag } } }),
            ))
            .await
            .unwrap();
        }
        let _ = turn_rx.await;
        tx.send(text(json!({ "serverContent": { "turnComplete": true } })))
            .await
            .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), rx.next()).await;
    });

    let tmp = TempDir::new().unwrap();
    let state = build_gateway(&tmp, studio_voice(addr, roomy_budget()));
    let mut session = start_session(&state, GeminiLiveTiming::default());

    // Drain events until the last partial assistant caption arrives (turn still in flight).
    let mut events: Vec<LiveServerEvent> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        assert!(Instant::now() < deadline, "partial captions never arrived");
        if let Ok(Some(ev)) =
            tokio::time::timeout(Duration::from_millis(500), session.server_rx.recv()).await
        {
            let done = matches!(&ev, LiveServerEvent::Transcript { role, text, is_final: false }
                if role == "assistant" && text == "Tudo ótimo, obrigado!");
            events.push(ev);
            if done {
                break;
            }
        }
    }

    {
        let entries = session.buf.lock().unwrap().entries();
        assert_eq!(
            entries.len(),
            1,
            "only the finished user utterance may be committed mid-turn: {entries:?}"
        );
        assert_eq!(entries[0].role, "user");
        assert_eq!(entries[0].text, "Oi, tudo bem?");
    }

    turn_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if session.buf.lock().unwrap().entries().len() >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    while let Ok(ev) = session.server_rx.try_recv() {
        events.push(ev);
    }

    let entries = session.buf.lock().unwrap().entries();
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert_eq!(entries[1].role, "assistant");
    assert_eq!(entries[1].text, "Tudo ótimo, obrigado!");

    let initial = session.buf.lock().unwrap().to_codex_initial_items();
    assert_eq!(
        initial.len(),
        2,
        "continuity items must be whole turns, not fragments"
    );

    let finals: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|e| match e {
            LiveServerEvent::Transcript {
                role,
                text,
                is_final: true,
            } => Some((role.as_str(), text.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        finals,
        vec![
            ("user", "Oi, tudo bem?"),
            ("assistant", "Tudo ótimo, obrigado!")
        ]
    );

    session
        .client_tx
        .send(LiveClientEvent::Close)
        .await
        .unwrap();
    let _ = wait_exit(session, Duration::from_secs(5)).await;
    mock.abort();
}
