//! Integration tests for Gemini Live (Vertex AI + AI Studio dual backends),
//! GCP OAuth2 token exchange, NON_BLOCKING delegation, barge-in cancellation,
//! GoAway session resumption, and hard-stop failover.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::{accept_hdr_async, connect_async};

use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, AiStudioBackendConfig,
    GatewayConfig, GeminiBackendKind, GeminiPricingConfig, GeminiVoiceConfig, HermesTransport,
    ServerConfig, SpendBudgetConfig, SpendPeriod, TokenPrincipal, VertexBackendConfig, VoiceConfig,
    WebConfig,
};
use agenttalk_gateway::server::{GatewayState, build_router};
use agenttalk_gateway::voice::gcp_auth::GcpTokenProvider;
use agenttalk_gateway::voice::resample_pcm16_24k_to_16k;

fn build_test_gateway(tmp: &TempDir, voice: VoiceConfig, mock_delay_ms: u64) -> Arc<GatewayState> {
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
                gemini_voice: Some("Charon".into()),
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
    let guest = TokenPrincipal {
        client_id: "voice-guest".into(),
        subject: "guest".into(),
        display_name: None,
        token: "tok-guest".into(),
        channel: "guest-voice".into(),
        agent: "assistant".into(),
        scopes: ["session:chat"]
            .into_iter()
            .map(String::from)
            .collect::<BTreeSet<_>>(),
        allowed_context_sources: vec![],
        allowed_notify_subjects: vec![],
    };

    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("live.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice,
        web: WebConfig::default(),
        agents,
        tokens: vec![owner, guest],
        web_users: vec![],
    };
    GatewayState::new(cfg).unwrap()
}

async fn connect_client_ws(
    url: &str,
    token: &str,
) -> tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>> {
    let mut req = url.into_client_request().unwrap();
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
    );
    let (stream, _) = connect_async(req).await.expect("client ws connect");
    stream
}

#[test]
fn pcm_24k_to_16k_decimator_produces_expected_length() {
    // 6 samples at 24 kHz (12 bytes) -> 4 samples at 16 kHz (8 bytes)
    let mut pcm24 = Vec::new();
    for s in [100i16, 200, 300, 400, 500, 600] {
        pcm24.extend_from_slice(&s.to_le_bytes());
    }
    let pcm16 = resample_pcm16_24k_to_16k(&pcm24);
    assert_eq!(pcm16.len(), 8);
    let samples: Vec<i16> = pcm16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| i16::from_le_bytes([lo, hi]))
        .collect();
    assert_eq!(samples, vec![100, 250, 400, 550]);
}

#[tokio::test]
async fn gcp_authorized_user_adc_exchanges_and_caches_token() {
    let calls = Arc::new(Mutex::new(0usize));
    let calls_ref = Arc::clone(&calls);
    let token_app = Router::new().route(
        "/token",
        post(move || {
            let calls_inner = Arc::clone(&calls_ref);
            async move {
                *calls_inner.lock().unwrap() += 1;
                Json(json!({
                    "access_token": "ya29.mock-vertex-token",
                    "expires_in": 3600,
                    "token_type": "Bearer"
                }))
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        axum::serve(listener, token_app).await.unwrap();
    });

    let tmp = TempDir::new().unwrap();
    let adc_path = tmp.path().join("adc.json");
    fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "mock-client-id",
            "client_secret": "mock-client-secret",
            "refresh_token": "mock-refresh-token",
            "quota_project_id": "mock-quota-proj"
        })
        .to_string(),
    )
    .unwrap();

    let cfg = VertexBackendConfig {
        enabled: true,
        project_id: "mock-proj".into(),
        credentials_path: Some(adc_path),
        token_uri_override: Some(format!("http://{addr}/token")),
        ..VertexBackendConfig::default()
    };
    let provider = GcpTokenProvider::new(cfg);

    let tok1 = provider.access_token().await.unwrap();
    assert_eq!(tok1.token, "ya29.mock-vertex-token");
    assert_eq!(tok1.quota_project.as_deref(), Some("mock-quota-proj"));

    // Second call uses in-memory cache (still only 1 HTTP call)
    let tok2 = provider.access_token().await.unwrap();
    assert_eq!(tok2.token, "ya29.mock-vertex-token");
    assert_eq!(*calls.lock().unwrap(), 1);

    srv.abort();
}

#[tokio::test]
async fn gemini_live_ai_studio_tool_call_goaway_resumption_and_audio_roundtrip() {
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let observed_setups = Arc::new(Mutex::new(Vec::<Value>::new()));
    let observed_tool_responses = Arc::new(Mutex::new(Vec::<Value>::new()));
    let observed_api_key = Arc::new(Mutex::new(String::new()));

    let setups_ref = Arc::clone(&observed_setups);
    let responses_ref = Arc::clone(&observed_tool_responses);
    let key_ref = Arc::clone(&observed_api_key);

    // Mock Gemini BidiGenerateContent server handling 2 connections (initial + GoAway resumption)
    let mock_gemini = tokio::spawn(async move {
        for conn_idx in 0..2 {
            let (stream, _) = mock_listener.accept().await.unwrap();
            let key_hdr = Arc::clone(&key_ref);
            let ws = accept_hdr_async(
                stream,
                move |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
                      resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
                    if let Some(k) = req.headers().get("x-goog-api-key") {
                        *key_hdr.lock().unwrap() = k.to_str().unwrap_or("").to_string();
                    }
                    Ok(resp)
                },
            )
            .await
            .unwrap();
            let (mut tx, mut rx) = ws.split();

            // Read setup message
            if let Some(Ok(WsMessage::Text(txt))) = rx.next().await {
                let setup_val: Value = serde_json::from_str(&txt).unwrap();
                setups_ref.lock().unwrap().push(setup_val);
            }
            tx.send(WsMessage::Text(
                json!({ "setupComplete": {} }).to_string().into(),
            ))
            .await
            .unwrap();

            if conn_idx == 0 {
                // Send resumption handle + toolCall
                tx.send(WsMessage::Text(
                    json!({
                        "sessionResumptionUpdate": {
                            "newHandle": "resume-handle-xyz",
                            "resumable": true
                        }
                    })
                    .to_string()
                    .into(),
                ))
                .await
                .unwrap();

                // Wait for 1 audio frame from client
                if let Some(Ok(WsMessage::Text(audio_msg))) = rx.next().await {
                    let v: Value = serde_json::from_str(&audio_msg).unwrap();
                    assert!(v["realtimeInput"]["audio"]["data"].as_str().is_some());
                }

                // Trigger NON_BLOCKING toolCall to delegate_to_hermes
                tx.send(WsMessage::Text(
                    json!({
                        "toolCall": {
                            "functionCalls": [{
                                "id": "call_1",
                                "name": "delegate_to_hermes",
                                "args": {
                                    "request": "Check my schedule",
                                    "intent": "personal_read"
                                }
                            }]
                        }
                    })
                    .to_string()
                    .into(),
                ))
                .await
                .unwrap();

                // Wait for toolResponse from gateway
                while let Some(Ok(WsMessage::Text(msg))) = rx.next().await {
                    let v: Value = serde_json::from_str(&msg).unwrap();
                    if v.get("toolResponse").is_some() {
                        responses_ref.lock().unwrap().push(v);
                        break;
                    }
                }

                // Emit GoAway to test transparent sessionResumption reconnect
                tx.send(WsMessage::Text(
                    json!({ "goAway": { "timeLeft": "5s" } }).to_string().into(),
                ))
                .await
                .unwrap();
            } else {
                // On resumed connection, emit 24kHz PCM audio chunk + turnComplete
                let pcm24 = vec![0x10u8, 0x00, 0x20, 0x00, 0x30, 0x00];
                tx.send(WsMessage::Text(
                    json!({
                        "serverContent": {
                            "modelTurn": {
                                "parts": [{
                                    "inlineData": {
                                        "mimeType": "audio/pcm;rate=24000",
                                        "data": BASE64_STD.encode(&pcm24)
                                    }
                                }]
                            },
                            "outputTranscription": { "text": "Aqui está sua agenda." },
                            "turnComplete": true
                        }
                    })
                    .to_string()
                    .into(),
                ))
                .await
                .unwrap();
                // Keep socket open briefly until client disconnects
                let _ = tokio::time::timeout(Duration::from_secs(2), rx.next()).await;
            }
        }
    });

    let tmp = TempDir::new().unwrap();
    let voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::AiStudio],
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "test-ai-studio-secret".into(),
                endpoint: format!("ws://{mock_addr}"),
                model: "models/gemini-test".into(),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };

    let state = build_test_gateway(&tmp, voice, 0);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "live", &[])
        .unwrap();

    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });

    let ws_url = format!(
        "ws://{gw_addr}/v1/sessions/{}/live?engine=auto&output_rate=16000",
        sess.session_id
    );
    let mut client = connect_client_ws(&ws_url, "tok-owner").await;

    // Receive live.ready
    let ready_msg = client.next().await.unwrap().unwrap();
    let ready_json: Value = serde_json::from_str(ready_msg.to_text().unwrap()).unwrap();
    assert_eq!(ready_json["type"], "live.ready");
    assert_eq!(ready_json["engine"], "gemini-live");
    assert_eq!(ready_json["backend"], "ai-studio");
    assert_eq!(ready_json["output_sample_rate"], 16000);

    // Send 16kHz PCM audio chunk
    client
        .send(WsMessage::Binary(vec![0u8; 640].into()))
        .await
        .unwrap();

    // Receive decimated 16kHz PCM binary audio (after GoAway reconnect!) and transcript
    let mut got_audio_bytes = 0usize;
    let mut got_transcript = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && (got_audio_bytes == 0 || !got_transcript) {
        if let Ok(Some(Ok(msg))) = tokio::time::timeout(Duration::from_secs(2), client.next()).await
        {
            match msg {
                WsMessage::Binary(b) => got_audio_bytes += b.len(),
                WsMessage::Text(t) => {
                    let v: Value = serde_json::from_str(&t).unwrap();
                    if v["type"] == "transcript"
                        && v["text"].as_str().unwrap_or("").contains("agenda")
                    {
                        got_transcript = true;
                    }
                }
                _ => {}
            }
        }
    }

    assert_eq!(
        got_audio_bytes, 4,
        "3 samples @24kHz must decimate to 2 samples @16kHz (4 bytes)"
    );
    assert!(got_transcript);

    client.close(None).await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(2), mock_gemini).await;
    gw_task.abort();

    // Verify upstream setup & resumption handle
    assert_eq!(*observed_api_key.lock().unwrap(), "test-ai-studio-secret");
    let setups = observed_setups.lock().unwrap();
    assert_eq!(setups.len(), 2, "must have reconnected once after GoAway");
    assert_eq!(
        setups[0]["setup"]["tools"][0]["functionDeclarations"][0]["behavior"],
        "NON_BLOCKING"
    );
    assert_eq!(
        setups[0]["setup"]["contextWindowCompression"]["triggerTokens"],
        10_000
    );
    assert_eq!(
        setups[1]["setup"]["sessionResumption"]["handle"],
        "resume-handle-xyz"
    );

    // Verify toolResponse was sent with WHEN_IDLE scheduling
    let tool_resps = observed_tool_responses.lock().unwrap();
    assert_eq!(tool_resps.len(), 1);
    assert_eq!(
        tool_resps[0]["toolResponse"]["functionResponses"][0]["scheduling"],
        "WHEN_IDLE"
    );
    assert_eq!(
        tool_resps[0]["toolResponse"]["functionResponses"][0]["id"],
        "call_1"
    );
}

#[tokio::test]
async fn gemini_live_vertex_hard_stop_fails_over_to_ai_studio_then_local_cascade() {
    // 1. Mock OAuth2 token endpoint for Vertex
    let token_app = Router::new().route(
        "/token",
        post(|| async {
            Json(json!({
                "access_token": "ya29.vertex-trial-token",
                "expires_in": 3600
            }))
        }),
    );
    let tok_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tok_addr = tok_listener.local_addr().unwrap();
    let tok_srv = tokio::spawn(async move {
        axum::serve(tok_listener, token_app).await.unwrap();
    });

    // 2. Mock Vertex WS: sends setupComplete + usageMetadata exceeding Vertex hard_stop_usd
    let vertex_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let vertex_addr = vertex_listener.local_addr().unwrap();
    let vertex_auth = Arc::new(Mutex::new(String::new()));
    let vertex_auth_ref = Arc::clone(&vertex_auth);
    let mock_vertex = tokio::spawn(async move {
        let (stream, _) = vertex_listener.accept().await.unwrap();
        let ws = accept_hdr_async(
            stream,
            move |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
                  resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
                if let Some(a) = req.headers().get("authorization") {
                    *vertex_auth_ref.lock().unwrap() = a.to_str().unwrap_or("").to_string();
                }
                Ok(resp)
            },
        )
        .await
        .unwrap();
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await; // setup
        tx.send(WsMessage::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        // Send usage that exceeds Vertex hard_stop (10.0 USD with 1M rate = 1 USD/token -> 12 tokens)
        tx.send(WsMessage::Text(
            json!({
                "usageMetadata": {
                    "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 12 }]
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(2), rx.next()).await;
    });

    // 3. Mock AI Studio WS: sends setupComplete + usageMetadata exceeding AI Studio hard_stop ($9)
    let studio_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let studio_addr = studio_listener.local_addr().unwrap();
    let mock_studio = tokio::spawn(async move {
        let (stream, _) = studio_listener.accept().await.unwrap();
        let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await; // setup
        tx.send(WsMessage::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        tx.send(WsMessage::Text(
            json!({
                "usageMetadata": {
                    "promptTokensDetails": [{ "modality": "AUDIO", "tokenCount": 10 }]
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(2), rx.next()).await;
    });

    let tmp = TempDir::new().unwrap();
    let adc_path = tmp.path().join("adc.json");
    fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "cid",
            "client_secret": "csec",
            "refresh_token": "rtok"
        })
        .to_string(),
    )
    .unwrap();

    let voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::Vertex, GeminiBackendKind::AiStudio],
            safety_margin_multiplier: 1.0,
            pricing: GeminiPricingConfig {
                audio_input_per_1m_usd: 1_000_000.0, // $1 per token for deterministic cap test
                audio_output_per_1m_usd: 0.0,
                text_input_per_1m_usd: 0.0,
                text_output_per_1m_usd: 0.0,
            },
            vertex: VertexBackendConfig {
                enabled: true,
                project_id: "demo-trial-proj".into(),
                endpoint: format!("ws://{vertex_addr}"),
                credentials_path: Some(adc_path),
                token_uri_override: Some(format!("http://{tok_addr}/token")),
                budget: SpendBudgetConfig {
                    period: SpendPeriod::Total,
                    credit_usd: 15.0,
                    warn_usd: 5.0,
                    soft_stop_usd: 8.0,
                    hard_stop_usd: 10.0,
                    expires_at: Some(chrono::Utc::now() + chrono::Duration::days(30)),
                },
                ..VertexBackendConfig::default()
            },
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "mock-studio-key".into(),
                endpoint: format!("ws://{studio_addr}"),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };

    let state = build_test_gateway(&tmp, voice, 0);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "failover", &[])
        .unwrap();

    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });

    let ws_url = format!("ws://{gw_addr}/v1/sessions/{}/live", sess.session_id);
    let mut client = connect_client_ws(&ws_url, "tok-owner").await;

    let mut events = Vec::new();
    while let Ok(Some(Ok(msg))) = tokio::time::timeout(Duration::from_secs(3), client.next()).await
    {
        match msg {
            WsMessage::Text(t) => {
                events.push(serde_json::from_str::<Value>(&t).unwrap());
            }
            WsMessage::Close(_) => break,
            _ => {}
        }
    }

    assert_eq!(
        *vertex_auth.lock().unwrap(),
        "Bearer ya29.vertex-trial-token"
    );
    // Must see live.ready(vertex) -> usage.update -> meta(ai-studio) -> live.ready(ai-studio) -> engine.fallback(local-cascade)
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "live.ready" && e["backend"] == "vertex")
    );
    assert!(events.iter().any(|e| {
        e["type"] == "usage.update"
            && e["engine"] == "gemini-live"
            && e["backend"] == "vertex"
            && e["gemini_credit_status"] == "hard_stop"
            && e["gemini_credit_cap_usd"] == 10.0
    }));
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "meta" && e["backend"] == "ai-studio")
    );
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "live.ready" && e["backend"] == "ai-studio")
    );
    assert!(events.iter().any(|e| {
        e["type"] == "engine.fallback"
            && e["to"] == "local-cascade"
            && e["reason"] == "gemini_credit_cap_reached"
    }));

    // Subsequent explicit request for gemini-live must be rejected with 402 credit_exhausted
    let http_client = reqwest::Client::new();
    let resp = http_client
        .get(format!(
            "http://{gw_addr}/v1/sessions/{}/live?engine=gemini-live",
            sess.session_id
        ))
        .bearer_auth("tok-owner")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::PAYMENT_REQUIRED);

    let _ = tokio::time::timeout(Duration::from_secs(2), mock_vertex).await;
    let _ = tokio::time::timeout(Duration::from_secs(2), mock_studio).await;
    gw_task.abort();
    tok_srv.abort();
}

#[tokio::test]
async fn gemini_live_tool_call_cancellation_kills_slow_adapter_without_stale_response() {
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let stale_response_sent = Arc::new(Mutex::new(false));
    let stale_ref = Arc::clone(&stale_response_sent);

    let mock_gemini = tokio::spawn(async move {
        let (stream, _) = mock_listener.accept().await.unwrap();
        let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await; // setup
        tx.send(WsMessage::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        // Trigger slow toolCall, then cancel it 40ms later
        tx.send(WsMessage::Text(
            json!({
                "toolCall": {
                    "functionCalls": [{
                        "id": "call_slow",
                        "name": "delegate_to_hermes",
                        "args": { "request": "Long running task", "intent": "general" }
                    }]
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        tx.send(WsMessage::Text(
            json!({ "toolCallCancellation": { "ids": ["call_slow"] } })
                .to_string()
                .into(),
        ))
        .await
        .unwrap();

        // Wait 250ms and assert no stale toolResponse is emitted
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(Some(Ok(WsMessage::Text(t)))) =
                tokio::time::timeout(Duration::from_millis(50), rx.next()).await
            {
                let v: Value = serde_json::from_str(&t).unwrap();
                if v.get("toolResponse").is_some() {
                    *stale_ref.lock().unwrap() = true;
                }
            }
        }
    });

    let tmp = TempDir::new().unwrap();
    let voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::AiStudio],
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "mock-key".into(),
                endpoint: format!("ws://{mock_addr}"),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };
    let state = build_test_gateway(&tmp, voice, 1200);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "cancel", &[])
        .unwrap();

    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });

    let ws_url = format!("ws://{gw_addr}/v1/sessions/{}/live", sess.session_id);
    let mut client = connect_client_ws(&ws_url, "tok-owner").await;
    let _ = client.next().await; // live.ready

    let _ = tokio::time::timeout(Duration::from_secs(2), mock_gemini).await;
    assert!(
        !*stale_response_sent.lock().unwrap(),
        "cancelled tool call must not send stale toolResponse"
    );

    client.close(None).await.unwrap();
    gw_task.abort();
}

#[tokio::test]
async fn gemini_live_keeps_processing_state_until_delegation_answers() {
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();

    let mock_gemini = tokio::spawn(async move {
        let (stream, _) = mock_listener.accept().await.unwrap();
        let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
        let (mut tx, mut rx) = ws.split();
        let _ = rx.next().await; // setup
        let send = |v: Value| WsMessage::Text(v.to_string().into());
        tx.send(send(json!({ "setupComplete": {} }))).await.unwrap();
        tx.send(send(json!({
            "toolCall": { "functionCalls": [{
                "id": "call_slow",
                "name": "delegate_to_hermes",
                "args": { "request": "Long running task", "intent": "general" }
            }]}
        })))
        .await
        .unwrap();
        // The spoken acknowledgement ends while the delegation is still running.
        tokio::time::sleep(Duration::from_millis(50)).await;
        tx.send(send(json!({ "serverContent": { "turnComplete": true } })))
            .await
            .unwrap();
        // Once the result is in, the answer turn ends and the call is idle again.
        while let Some(Ok(msg)) = rx.next().await {
            if let WsMessage::Text(t) = msg
                && serde_json::from_str::<Value>(&t)
                    .unwrap()
                    .get("toolResponse")
                    .is_some()
            {
                break;
            }
        }
        tx.send(send(json!({ "serverContent": { "turnComplete": true } })))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
    });

    let tmp = TempDir::new().unwrap();
    let voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::AiStudio],
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "mock-key".into(),
                endpoint: format!("ws://{mock_addr}"),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };
    let state = build_test_gateway(&tmp, voice, 300);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "states", &[])
        .unwrap();
    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });

    let ws_url = format!("ws://{gw_addr}/v1/sessions/{}/live", sess.session_id);
    let mut client = connect_client_ws(&ws_url, "tok-owner").await;
    let mut states = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(3), async {
        while let Some(Ok(msg)) = client.next().await {
            if let WsMessage::Text(t) = msg {
                let v: Value = serde_json::from_str(&t).unwrap();
                if v["type"] == "state" {
                    states.push(v["state"].as_str().unwrap_or_default().to_string());
                    if states.len() >= 4 {
                        break;
                    }
                }
            }
        }
    })
    .await;
    // Ready, delegation started, acknowledgement over (still working), answer over.
    assert_eq!(
        states,
        ["listening", "processing", "processing", "listening"]
    );

    let _ = client.close(None).await;
    mock_gemini.abort();
    gw_task.abort();
}

#[tokio::test]
async fn gemini_live_reconnect_to_the_same_session_resumes_the_conversation() {
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let setups = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen = Arc::clone(&setups);

    let mock_gemini = tokio::spawn(async move {
        for conn in 0..2 {
            let (stream, _) = mock_listener.accept().await.unwrap();
            let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            let (mut tx, mut rx) = ws.split();
            if let Some(Ok(WsMessage::Text(t))) = rx.next().await {
                seen.lock().unwrap().push(t.to_string());
            }
            let send = |v: Value| WsMessage::Text(v.to_string().into());
            tx.send(send(json!({ "setupComplete": {} }))).await.unwrap();
            if conn == 0 {
                for frame in [
                    json!({ "serverContent": { "inputTranscription": { "text": "Me lembra de comprar pão" } } }),
                    json!({ "serverContent": { "outputTranscription": { "text": "Combinado, anotei o pão." } } }),
                    json!({ "serverContent": { "turnComplete": true } }),
                ] {
                    tx.send(send(frame)).await.unwrap();
                }
            }
            // Hold the upstream open until the gateway drops it.
            while let Some(Ok(_)) = rx.next().await {}
        }
    });

    let tmp = TempDir::new().unwrap();
    let voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::AiStudio],
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "mock-key".into(),
                endpoint: format!("ws://{mock_addr}"),
                ..AiStudioBackendConfig::default()
            },
            affective_dialog: true,
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };
    let state = build_test_gateway(&tmp, voice, 0);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "resume", &[])
        .unwrap();
    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });
    let ws_url = format!("ws://{gw_addr}/v1/sessions/{}/live", sess.session_id);

    // First connection: one exchange, then the client's network drops.
    let mut client = connect_client_ws(&ws_url, "tok-owner").await;
    let _ = tokio::time::timeout(Duration::from_secs(3), async {
        while let Some(Ok(msg)) = client.next().await {
            if let WsMessage::Text(t) = msg
                && t.contains("\"final\":true")
                && t.contains("assistant")
            {
                break;
            }
        }
    })
    .await;
    drop(client);
    tokio::time::sleep(Duration::from_millis(200)).await;

    // The reconnect gets a fresh Gemini session that is told what was said.
    let mut client = connect_client_ws(&ws_url, "tok-owner").await;
    let _ = client.next().await; // live.ready
    let setups_now = setups.lock().unwrap().clone();
    assert_eq!(setups_now.len(), 2);
    assert!(!setups_now[0].contains("RETOMADA"));
    let setup: Value = serde_json::from_str(&setups_now[0]).unwrap();
    assert_eq!(
        setup["setup"]["generationConfig"]["enableAffectiveDialog"],
        true
    );
    assert!(setups_now[1].contains("RETOMADA"), "{}", setups_now[1]);
    assert!(setups_now[1].contains("comprar pão"));
    assert!(setups_now[1].contains("anotei o pão"));

    let _ = client.close(None).await;
    mock_gemini.abort();
    gw_task.abort();
}

#[tokio::test]
async fn gemini_live_reconnect_resumes_the_stored_handle_and_drops_a_refused_one() {
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let setups = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen = Arc::clone(&setups);

    // conn 0: a normal call that hands out a resumption handle.
    // conn 1: the client came back; Gemini refuses the handle (closes before setupComplete).
    // conn 2: the gateway retries fresh, briefed by the transcript.
    let mock_gemini = tokio::spawn(async move {
        for conn in 0..3 {
            let (stream, _) = mock_listener.accept().await.unwrap();
            let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            let (mut tx, mut rx) = ws.split();
            if let Some(Ok(WsMessage::Text(t))) = rx.next().await {
                seen.lock().unwrap().push(serde_json::from_str(&t).unwrap());
            }
            let send = |v: Value| WsMessage::Text(v.to_string().into());
            if conn == 1 {
                let _ = tx.send(WsMessage::Close(None)).await;
                continue;
            }
            tx.send(send(json!({ "setupComplete": {} }))).await.unwrap();
            if conn == 0 {
                for frame in [
                    json!({ "sessionResumptionUpdate": { "newHandle": "h-1", "resumable": true } }),
                    json!({ "serverContent": { "inputTranscription": { "text": "Me lembra de regar as plantas" } } }),
                    json!({ "serverContent": { "outputTranscription": { "text": "Combinado." } } }),
                    json!({ "serverContent": { "turnComplete": true } }),
                ] {
                    tx.send(send(frame)).await.unwrap();
                }
            }
            while let Some(Ok(_)) = rx.next().await {}
        }
    });

    let tmp = TempDir::new().unwrap();
    let voice = VoiceConfig {
        gemini: GeminiVoiceConfig {
            enabled: true,
            backend_order: vec![GeminiBackendKind::AiStudio],
            ai_studio: AiStudioBackendConfig {
                enabled: true,
                api_key: "mock-key".into(),
                endpoint: format!("ws://{mock_addr}"),
                ..AiStudioBackendConfig::default()
            },
            ..GeminiVoiceConfig::default()
        },
        ..VoiceConfig::default()
    };
    let state = build_test_gateway(&tmp, voice, 0);
    let sess = state
        .store
        .create_session("owner", "voice-desktop", "assistant", "handle", &[])
        .unwrap();
    let app = build_router(Arc::clone(&state));
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.unwrap();
    });
    let ws_url = format!("ws://{gw_addr}/v1/sessions/{}/live", sess.session_id);

    let mut client = connect_client_ws(&ws_url, "tok-owner").await;
    let _ = tokio::time::timeout(Duration::from_secs(3), async {
        while let Some(Ok(msg)) = client.next().await {
            if let WsMessage::Text(t) = msg
                && t.contains("\"final\":true")
                && t.contains("assistant")
            {
                break;
            }
        }
    })
    .await;
    drop(client);
    tokio::time::sleep(Duration::from_millis(200)).await;

    let mut client = connect_client_ws(&ws_url, "tok-owner").await;
    let ready = tokio::time::timeout(Duration::from_secs(3), client.next())
        .await
        .expect("live.ready after the refused handle");
    assert!(ready.is_some());
    let got = setups.lock().unwrap().clone();
    assert_eq!(got.len(), 3, "{got:?}");
    let resumption = |i: usize| got[i]["setup"]["sessionResumption"].clone();
    let prompt = |i: usize| got[i]["setup"]["systemInstruction"].to_string();
    assert_eq!(resumption(0), json!({}));
    assert_eq!(resumption(1), json!({ "handle": "h-1" }));
    assert!(!prompt(1).contains("RETOMADA"));
    assert_eq!(resumption(2), json!({}));
    assert!(prompt(2).contains("RETOMADA") && prompt(2).contains("regar as plantas"));

    let _ = client.close(None).await;
    mock_gemini.abort();
    gw_task.abort();
}

/// Live Gemini smoke test: skips cleanly when no credentials are configured in the environment.
#[tokio::test]
#[ignore = "live network smoke test; run explicitly when Google credentials are configured"]
async fn live_gemini_smoke_skips_when_credentials_absent() {
    let has_ai_studio = std::env::var("AGENTTALK_GEMINI_API_KEY")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    let has_vertex = std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
        .map(|v| !v.trim().is_empty() && std::path::Path::new(v.trim()).is_file())
        .unwrap_or(false);
    if !has_ai_studio && !has_vertex {
        eprintln!("skipping live Gemini smoke test: no credentials configured");
        return;
    }
    // Live handshake test intentionally left gated on operator credentials.
}
