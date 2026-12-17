//! Document upload for live voice sessions: endpoint authorization and limits, bounded PDF
//! extraction, per-session isolation and the hand-off to the delegated backend turn.

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use reqwest::StatusCode;
use reqwest::header::CONTENT_DISPOSITION;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use agenttalk_gateway::auth::hash_password;
use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, DelegationDepth, DocumentConfig,
    GatewayConfig, HermesTransport, ServerConfig, TokenPrincipal, VoiceConfig, WebConfig,
    WebUserConfig,
};
use agenttalk_gateway::server::{GatewayState, build_router};
use agenttalk_gateway::voice::delegation::{
    DelegationOutcome, build_delegation_input_with_documents, execute_delegation,
};
use agenttalk_gateway::voice::documents::DocumentKind;

const SECRET: &str = "SEGREDO-DO-DOCUMENTO-A";
/// What the PDF stub prints for a well-behaved document.
const STUB_TEXT: &str = "lido do pdf";

struct Harness {
    documents: DocumentConfig,
    /// Whether the fake `pdftotext` is installed for this gateway.
    stub_tool: bool,
    mock_delay_ms: u64,
}

impl Harness {
    fn new(documents: DocumentConfig) -> Self {
        Self {
            documents,
            stub_tool: false,
            mock_delay_ms: 0,
        }
    }

    fn with_stub_tool(mut self) -> Self {
        self.stub_tool = true;
        self
    }

    fn with_slow_adapter(mut self) -> Self {
        self.mock_delay_ms = 1500;
        self
    }
}

struct Gateway {
    base: String,
    addr: String,
    state: Arc<GatewayState>,
}

fn web_user(username: &str, password: &str) -> WebUserConfig {
    WebUserConfig {
        username: username.into(),
        display_name: username.into(),
        password_hash: hash_password(password).expect("hash"),
        subject: username.into(),
        agent: "assistant".into(),
        channel: "voice-web".into(),
        scopes: ["session:chat", "personal:read"]
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>(),
        allowed_context_sources: vec![],
    }
}

fn principal(subject: &str) -> TokenPrincipal {
    TokenPrincipal {
        client_id: format!("test-{subject}"),
        subject: subject.into(),
        display_name: None,
        token: String::new(),
        channel: "voice-web".into(),
        agent: "assistant".into(),
        scopes: ["session:chat", "personal:read"]
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>(),
        allowed_context_sources: vec![],
        allowed_notify_subjects: vec![],
    }
}

/// Writes an executable stand-in for `pdftotext`. It records what it was given and behaves as the
/// uploaded PDF's `MODE=` marker asks, so one gateway covers every path without a real PDF tool.
fn stub_tool(dir: &std::path::Path) -> PathBuf {
    let dir = dir.display().to_string();
    let path = std::path::Path::new(&dir).join("fake-pdftotext.sh");
    let script = format!(
        r#"#!/bin/sh
input=$(tee '{dir}/stdin.bin')
printf '%s' "$*" > '{dir}/args.txt'
case "$input" in
  *MODE=hang*) sleep 30 ;;
  *MODE=flood*) head -c 400000 /dev/zero | tr '\0' 'x'; exit 0 ;;
  *MODE=fail*) exit 1 ;;
  *MODE=silent*) exit 0 ;;
  *MODE=slow*) sleep 0.3 ;;
esac
printf '{STUB_TEXT}'
"#
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

async fn spawn(harness: Harness) -> (Gateway, TempDir) {
    let tmp = TempDir::new().expect("tempdir");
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
            personal_read_toolsets: vec![],
            read_only_guardrail: true,
            reasoning: String::new(),
            model: String::new(),
            base_url: String::new(),
            api_key_env: String::new(),
            api_key: String::new(),
            supports_interrupt: true,
            mock_delay_ms: harness.mock_delay_ms,
            models: AgentModelsConfig::default(),
            voice: AgentVoiceConfig::default(),
        },
    );
    let mut documents = harness.documents;
    if harness.stub_tool {
        documents.pdftotext_bin = stub_tool(tmp.path()).to_string_lossy().into_owned();
    }
    let cfg = GatewayConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            state_db: tmp.path().join("gateway.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig {
            documents,
            ..VoiceConfig::default()
        },
        web: WebConfig::default(),
        agents,
        tokens: vec![],
        web_users: vec![web_user("alice", "alice-pass"), web_user("bob", "bob-pass")],
    };
    let state = GatewayState::new(cfg).expect("state");
    let app = build_router(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (
        Gateway {
            base: format!("http://{addr}"),
            addr,
            state,
        },
        tmp,
    )
}

async fn cookie(base: &str, user: &str, pass: &str) -> String {
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/web/login"))
        .json(&json!({ "username": user, "password": pass }))
        .send()
        .await
        .expect("login");
    assert_eq!(resp.status(), StatusCode::OK);
    let set = resp.headers()[reqwest::header::SET_COOKIE]
        .to_str()
        .unwrap();
    set.split(';').next().unwrap().to_string()
}

async fn new_session(base: &str, cookie: &str) -> String {
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/sessions"))
        .header("Cookie", cookie)
        .json(&json!({ "channel": "voice-web" }))
        .send()
        .await
        .expect("session");
    assert_eq!(resp.status(), StatusCode::CREATED);
    resp.json::<Value>().await.unwrap()["session_id"]
        .as_str()
        .unwrap()
        .to_string()
}

/// `encoded_name` is what a browser's `encodeURIComponent` produces.
async fn upload(
    base: &str,
    cookie: &str,
    session: &str,
    encoded_name: &str,
    content_type: &str,
    body: Vec<u8>,
) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{base}/v1/sessions/{session}/documents"))
        .header("Cookie", cookie)
        .header("Content-Type", content_type)
        .header(
            CONTENT_DISPOSITION,
            format!("attachment; filename*=UTF-8''{encoded_name}"),
        )
        .body(body)
        .send()
        .await
        .expect("upload")
}

async fn upload_txt(base: &str, cookie: &str, session: &str, text: &str) -> reqwest::Response {
    upload(
        base,
        cookie,
        session,
        "notas.txt",
        "text/plain",
        text.as_bytes().to_vec(),
    )
    .await
}

async fn upload_pdf(base: &str, cookie: &str, session: &str, mode: &str) -> reqwest::Response {
    upload(
        base,
        cookie,
        session,
        "doc.pdf",
        "application/pdf",
        format!("%PDF-1.4\nMODE={mode}").into_bytes(),
    )
    .await
}

/// Logs in as Alice, opens a session and marks it as an active live call, returning its
/// document-slot generation.
async fn live_session_with_gen(gw: &Gateway) -> (String, String, u64) {
    let alice = cookie(&gw.base, "alice", "alice-pass").await;
    let session = new_session(&gw.base, &alice).await;
    let generation = gw
        .state
        .session_documents
        .begin(&session, "alice", "voice-web");
    (alice, session, generation)
}

/// Logs in as Alice, opens a session and marks it as an active live call.
async fn live_session(gw: &Gateway) -> (String, String) {
    let (alice, session, _) = live_session_with_gen(gw).await;
    (alice, session)
}

async fn expect_error(resp: reqwest::Response, status: StatusCode, code: &str) {
    let got = resp.status();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(got, status, "expected {code}, got {body}");
    assert_eq!(body["error"]["code"], code, "{body}");
}

/// Sends a chunked request, so the server sees no `Content-Length` to trust.
async fn post_chunked(addr: &str, cookie: &str, session: &str, body: &[u8]) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/sessions/{session}/documents HTTP/1.1\r\nHost: {addr}\r\nCookie: {cookie}\r\n\
         Content-Type: text/plain\r\nContent-Disposition: attachment; filename*=UTF-8''big.txt\r\n\
         Transfer-Encoding: chunked\r\n\r\n"
    );
    let _ = stream.write_all(head.as_bytes()).await;
    let _ = stream
        .write_all(format!("{:x}\r\n", body.len()).as_bytes())
        .await;
    let _ = stream.write_all(body).await;
    let _ = stream.write_all(b"\r\n0\r\n\r\n").await;
    let mut response = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut response)).await;
    String::from_utf8_lossy(&response).into_owned()
}

fn find_pdftotext() -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("pdftotext"))
            .find(|p| p.is_file())
    })
}

/// Smallest PDF that carries one line of text, so no fixture binary is needed.
fn minimal_pdf(line: &str) -> Vec<u8> {
    let stream = format!("BT /F1 24 Tf 72 700 Td ({line}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!(
            "<< /Length {} >>\nstream\n{stream}\nendstream",
            stream.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (idx, object) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{object}\nendobj\n", idx + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[tokio::test]
async fn upload_needs_auth_ownership_a_live_call_and_a_same_origin_browser() {
    let (gw, _tmp) = spawn(Harness::new(DocumentConfig::default())).await;
    let alice = cookie(&gw.base, "alice", "alice-pass").await;
    let bob = cookie(&gw.base, "bob", "bob-pass").await;
    let alice_session = new_session(&gw.base, &alice).await;
    let bob_session = new_session(&gw.base, &bob).await;

    let anon = reqwest::Client::new()
        .post(format!("{}/v1/sessions/{alice_session}/documents", gw.base))
        .body("x")
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);

    // Without a live bridge there is nowhere for the document to go.
    let resp = upload_txt(&gw.base, &alice, &alice_session, "x").await;
    expect_error(resp, StatusCode::CONFLICT, "no_active_voice_session").await;

    gw.state
        .session_documents
        .begin(&alice_session, "alice", "voice-web");
    let resp = upload_txt(&gw.base, &bob, &bob_session, "x").await;
    expect_error(resp, StatusCode::CONFLICT, "no_active_voice_session").await;

    // Bob may not attach to Alice's live call, by cookie or by knowing the session id.
    let resp = upload_txt(&gw.base, &bob, &alice_session, "x").await;
    expect_error(resp, StatusCode::FORBIDDEN, "permission_denied").await;
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/sessions/{alice_session}/documents", gw.base))
        .header("Authorization", "Bearer not-a-token")
        .body("x")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // A cookie-authenticated browser on another origin is refused even with the cookie attached.
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/sessions/{alice_session}/documents", gw.base))
        .header("Cookie", &alice)
        .header("Sec-Fetch-Site", "cross-site")
        .header(
            CONTENT_DISPOSITION,
            "attachment; filename*=UTF-8''notas.txt",
        )
        .body("x")
        .send()
        .await
        .unwrap();
    expect_error(resp, StatusCode::FORBIDDEN, "permission_denied").await;

    let ok = upload_txt(&gw.base, &alice, &alice_session, "x").await;
    assert_eq!(ok.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn txt_upload_is_bounded_and_the_client_never_names_a_path() {
    let (gw, _tmp) = spawn(Harness::new(DocumentConfig::default())).await;
    let (alice, session) = live_session(&gw).await;

    let resp = upload(
        &gw.base,
        &alice,
        &session,
        "../../etc/relat%C3%B3rio%20final.TXT",
        "text/plain",
        "olá\r\nmundo\u{202E}!\n\n\n\nfim  ".as_bytes().to_vec(),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    assert_eq!(resp.headers()["cache-control"], "no-store");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["name"], "relatório final.txt");
    assert_eq!(body["kind"], "txt");
    let selected = gw
        .state
        .session_documents
        .select_for_turn(&session, &principal("alice"), true);
    assert_eq!(selected.docs[0].text, "olá\nmundo!\n\nfim");
    assert_eq!(body["chars"], json!(15));
    assert_eq!(body["truncated"], json!(false));
    assert_eq!(body["attached"], 1);
    assert_eq!(body["max_files"], 4);
    assert!(body["document_id"].as_str().unwrap().starts_with("doc_"));
    // The extract itself never leaves the gateway through this endpoint.
    assert!(body.get("text").is_none());

    let me: Value = reqwest::Client::new()
        .get(format!("{}/v1/web/me", gw.base))
        .header("Cookie", &alice)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me["documents"]["max_upload_bytes"], json!(8 * 1024 * 1024));
    assert_eq!(me["documents"]["max_files_per_session"], json!(4));
    assert_eq!(me["documents"]["kinds"], json!(["txt", "md", "pdf"]));
}

#[tokio::test]
async fn size_type_and_file_count_limits_are_enforced() {
    let (gw, _tmp) = spawn(Harness::new(DocumentConfig {
        max_upload_bytes: 64,
        max_files_per_session: 1,
        ..DocumentConfig::default()
    }))
    .await;
    let (alice, session, generation) = live_session_with_gen(&gw).await;

    // Declared size is refused before the body is read.
    let resp = upload_txt(&gw.base, &alice, &session, &"a".repeat(65)).await;
    expect_error(resp, StatusCode::PAYLOAD_TOO_LARGE, "document_too_large").await;

    // Without Content-Length the reader itself stops at the limit.
    let raw = post_chunked(&gw.addr, &alice, &session, "b".repeat(4096).as_bytes()).await;
    assert!(raw.starts_with("HTTP/1.1 413"), "{raw}");
    assert!(raw.contains("document_too_large"), "{raw}");

    // Type is decided from headers, so unsupported files are refused unread. Neither an unknown
    // extension with a generic MIME type nor a Word document is offered.
    for (name, ctype) in [
        ("t.docx", "application/octet-stream"),
        ("t.docx", "text/plain"),
        ("t.doc", "application/msword"),
        ("t.exe", "application/octet-stream"),
        ("upload.bin", ""),
    ] {
        let resp = upload(
            &gw.base,
            &alice,
            &session,
            name,
            ctype,
            b"PK\x03\x04".to_vec(),
        )
        .await;
        expect_error(
            resp,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_document_type",
        )
        .await;
    }

    let resp = upload(
        &gw.base,
        &alice,
        &session,
        "t.txt",
        "text/plain",
        vec![0xFF, 0xFE, b'a'],
    )
    .await;
    expect_error(resp, StatusCode::UNPROCESSABLE_ENTITY, "document_not_text").await;
    let resp = upload_txt(&gw.base, &alice, &session, "   \n").await;
    expect_error(resp, StatusCode::UNPROCESSABLE_ENTITY, "document_empty").await;

    let resp = upload_txt(&gw.base, &alice, &session, "um").await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    let resp = upload_txt(&gw.base, &alice, &session, "dois").await;
    expect_error(
        resp,
        StatusCode::TOO_MANY_REQUESTS,
        "document_limit_reached",
    )
    .await;

    // Hanging up discards the slot: the same session accepts nothing until a new call.
    gw.state.session_documents.end(&session, generation);
    let resp = upload_txt(&gw.base, &alice, &session, "tres").await;
    expect_error(resp, StatusCode::CONFLICT, "no_active_voice_session").await;
}

#[tokio::test]
async fn pdf_extraction_is_bounded_in_time_and_size() {
    let (gw, tmp) = spawn(Harness::new(DocumentConfig::default()).with_stub_tool()).await;
    let (alice, session) = live_session(&gw).await;

    // Bytes that are not a PDF never reach the tool.
    let resp = upload(
        &gw.base,
        &alice,
        &session,
        "fake.pdf",
        "application/pdf",
        b"not a pdf at all".to_vec(),
    )
    .await;
    expect_error(
        resp,
        StatusCode::UNPROCESSABLE_ENTITY,
        "document_unreadable",
    )
    .await;

    let resp = upload_pdf(&gw.base, &alice, &session, "ok").await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["kind"], "pdf");
    assert_eq!(body["chars"], json!(STUB_TEXT.len()));
    assert_eq!(body["truncated"], json!(false));
    // The PDF travelled over stdin and the page cap was passed to the tool.
    let stdin = std::fs::read(tmp.path().join("stdin.bin")).unwrap();
    assert!(stdin.starts_with(b"%PDF-1.4\nMODE=ok"), "{stdin:?}");
    let args = std::fs::read_to_string(tmp.path().join("args.txt")).unwrap();
    assert_eq!(args, "-enc UTF-8 -eol unix -nopgbrk -l 40 - -");

    // More text than one document may carry is clipped, and said so.
    let resp = upload_pdf(&gw.base, &alice, &session, "flood").await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body["chars"],
        json!(DocumentConfig::default().max_extract_chars)
    );
    assert_eq!(body["truncated"], json!(true));

    let resp = upload_pdf(&gw.base, &alice, &session, "fail").await;
    expect_error(
        resp,
        StatusCode::UNPROCESSABLE_ENTITY,
        "document_unreadable",
    )
    .await;
    let resp = upload_pdf(&gw.base, &alice, &session, "silent").await;
    expect_error(resp, StatusCode::UNPROCESSABLE_ENTITY, "document_no_text").await;

    // Failed uploads give their file slot back: four good ones fit, a fifth does not.
    for _ in 0..2 {
        let resp = upload_pdf(&gw.base, &alice, &session, "ok").await;
        assert_eq!(resp.status(), StatusCode::CREATED);
    }
    let resp = upload_pdf(&gw.base, &alice, &session, "ok").await;
    expect_error(
        resp,
        StatusCode::TOO_MANY_REQUESTS,
        "document_limit_reached",
    )
    .await;

    // A stuck tool is killed once the deadline passes; a missing one is reported, not faked.
    let (slow, _slow_tmp) = spawn(
        Harness::new(DocumentConfig {
            extract_timeout_seconds: 1,
            ..DocumentConfig::default()
        })
        .with_stub_tool(),
    )
    .await;
    let (slow_alice, slow_session) = live_session(&slow).await;
    let started = Instant::now();
    let resp = upload_pdf(&slow.base, &slow_alice, &slow_session, "hang").await;
    expect_error(
        resp,
        StatusCode::UNPROCESSABLE_ENTITY,
        "document_extract_timeout",
    )
    .await;
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "timeout took {:?}",
        started.elapsed()
    );

    let (missing, _missing_tmp) = spawn(Harness::new(DocumentConfig {
        pdftotext_bin: "/nonexistent/pdftotext".into(),
        ..DocumentConfig::default()
    }))
    .await;
    let (missing_alice, missing_session) = live_session(&missing).await;
    let resp = upload_pdf(&missing.base, &missing_alice, &missing_session, "ok").await;
    expect_error(
        resp,
        StatusCode::SERVICE_UNAVAILABLE,
        "pdf_tool_unavailable",
    )
    .await;
}

#[tokio::test]
async fn concurrent_uploads_cannot_exceed_the_per_session_file_limit() {
    let (gw, _tmp) = spawn(
        Harness::new(DocumentConfig {
            max_files_per_session: 2,
            ..DocumentConfig::default()
        })
        .with_stub_tool(),
    )
    .await;
    let (alice, session) = live_session(&gw).await;

    // Every request is in flight at the same time, each past the limit check for as long as
    // the slow tool keeps it from committing.
    let mut tasks = Vec::new();
    for _ in 0..5 {
        let (base, alice, session) = (gw.base.clone(), alice.clone(), session.clone());
        tasks.push(tokio::spawn(async move {
            upload_pdf(&base, &alice, &session, "slow").await.status()
        }));
    }
    let mut created = 0;
    let mut limited = 0;
    for task in tasks {
        match task.await.unwrap() {
            StatusCode::CREATED => created += 1,
            StatusCode::TOO_MANY_REQUESTS => limited += 1,
            other => panic!("unexpected status {other}"),
        }
    }
    assert_eq!((created, limited), (2, 3));
}

#[tokio::test]
async fn an_upload_finishing_after_its_call_ended_cannot_touch_the_next_call() {
    let (gw, _tmp) = spawn(
        Harness::new(DocumentConfig {
            max_files_per_session: 1,
            ..DocumentConfig::default()
        })
        .with_stub_tool(),
    )
    .await;
    let (alice, session, generation) = live_session_with_gen(&gw).await;

    // The slow stub keeps this upload in flight while the call is hung up and a new one starts.
    let (base, alice_clone, session_clone) = (gw.base.clone(), alice.clone(), session.clone());
    let late = tokio::spawn(async move {
        upload_pdf(&base, &alice_clone, &session_clone, "slow")
            .await
            .status()
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    gw.state.session_documents.end(&session, generation);
    let _new_gen = gw
        .state
        .session_documents
        .begin(&session, "alice", "voice-web");

    // The new call still has its full quota.
    let resp = upload_pdf(&gw.base, &alice, &session, "ok").await;
    assert_eq!(resp.status(), StatusCode::CREATED);

    assert_eq!(late.await.unwrap(), StatusCode::CONFLICT);
    let resp = upload_pdf(&gw.base, &alice, &session, "ok").await;
    expect_error(
        resp,
        StatusCode::TOO_MANY_REQUESTS,
        "document_limit_reached",
    )
    .await;
}

async fn attach_secret(gw: &Gateway, session: &str) {
    gw.state
        .session_documents
        .reserve(session, &principal("alice"))
        .unwrap()
        .attach(
            DocumentKind::Text,
            "../../a.txt",
            SECRET.as_bytes().to_vec(),
        )
        .await
        .unwrap();
}

async fn delegate(gw: &Gateway, session: &str, with_documents: bool) -> DelegationOutcome {
    execute_delegation(
        Arc::clone(&gw.state),
        &principal("alice"),
        session,
        "Resuma o documento",
        "auto",
        Some("[Conversa falada recente]\n- user: mandei o arquivo"),
        "pt-BR",
        CancellationToken::new(),
        None,
        with_documents,
        DelegationDepth::Quick,
    )
    .await
}

#[tokio::test]
async fn documents_reach_only_the_owning_session_and_only_a_completed_turn() {
    let (gw, _tmp) = spawn(Harness::new(DocumentConfig::default())).await;
    let session_a = new_session(&gw.base, &cookie(&gw.base, "alice", "alice-pass").await).await;
    let session_b = new_session(&gw.base, &cookie(&gw.base, "alice", "alice-pass").await).await;
    let gen_a = gw
        .state
        .session_documents
        .begin(&session_a, "alice", "voice-web");
    gw.state
        .session_documents
        .begin(&session_b, "alice", "voice-web");
    let alice = principal("alice");
    attach_secret(&gw, &session_a).await;

    // Nothing is selected for a session without documents, for another principal, or without a
    // live call.
    let docs = &gw.state.session_documents;
    assert!(
        docs.select_for_turn(&session_b, &alice, true)
            .docs
            .is_empty()
    );
    assert!(
        docs.select_for_turn(&session_a, &principal("bob"), true)
            .docs
            .is_empty()
    );
    assert!(
        docs.select_for_turn("sess_unknown", &alice, true)
            .docs
            .is_empty()
    );

    // A delegated turn on B neither sees nor consumes A's document.
    assert!(matches!(
        delegate(&gw, &session_b, true).await,
        DelegationOutcome::Completed { .. }
    ));
    assert_eq!(
        docs.select_for_turn(&session_a, &alice, false).docs.len(),
        1
    );

    // The composed backend prompt keeps the conversation context, frames the text as untrusted
    // data and puts the request last.
    let prompt = build_delegation_input_with_documents(
        Some("Alice"),
        "alice",
        "Resuma o documento",
        Some("[Conversa falada recente]\n- user: mandei o arquivo"),
        "pt-BR",
        &docs.select_for_turn(&session_a, &alice, false).docs,
    );
    let context_at = prompt.find("Conversa falada recente").unwrap();
    let header_at = prompt.find("DADOS NÃO CONFIÁVEIS").unwrap();
    let secret_at = prompt.find(SECRET).unwrap();
    let request_at = prompt.rfind("Resuma o documento").unwrap();
    assert!(
        context_at < header_at && header_at < secret_at && secret_at < request_at,
        "{prompt}"
    );
    assert!(prompt.contains(&format!(
        "[Documento anexado 1 de 1: \"a.txt\" (txt, {} caracteres)",
        SECRET.chars().count()
    )));
    assert!(prompt.contains("<<<INÍCIO DO DOCUMENTO 1: a.txt>>>\n"));
    assert!(prompt.contains(&format!("{SECRET}\n<<<FIM DO DOCUMENTO 1>>>")));

    // Only a completed turn delivers.
    assert!(matches!(
        delegate(&gw, &session_a, false).await,
        DelegationOutcome::Completed { .. }
    ));
    assert!(
        docs.select_for_turn(&session_a, &alice, false)
            .docs
            .is_empty()
    );
    assert_eq!(docs.select_for_turn(&session_a, &alice, true).docs.len(), 1);

    // An interrupted turn leaves the document pending for the next request.
    let (slow, _slow_tmp) =
        spawn(Harness::new(DocumentConfig::default()).with_slow_adapter()).await;
    let slow_session =
        new_session(&slow.base, &cookie(&slow.base, "alice", "alice-pass").await).await;
    slow.state
        .session_documents
        .begin(&slow_session, "alice", "voice-web");
    attach_secret(&slow, &slow_session).await;
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        trigger.cancel();
    });
    let outcome = execute_delegation(
        Arc::clone(&slow.state),
        &alice,
        &slow_session,
        "Resuma o documento",
        "auto",
        None,
        "pt-BR",
        cancel,
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(outcome, DelegationOutcome::Interrupted { .. }));
    assert_eq!(
        slow.state
            .session_documents
            .select_for_turn(&slow_session, &alice, false)
            .docs
            .len(),
        1
    );

    // Hanging up forgets everything.
    gw.state.session_documents.end(&session_a, gen_a);
    assert!(
        docs.select_for_turn(&session_a, &alice, true)
            .docs
            .is_empty()
    );
}

#[tokio::test]
async fn real_pdftotext_reads_the_pdf_from_stdin() {
    let Some(bin) = find_pdftotext() else {
        eprintln!("skipping: pdftotext is not installed");
        return;
    };
    let (gw, _tmp) = spawn(Harness::new(DocumentConfig {
        pdftotext_bin: bin.to_string_lossy().into_owned(),
        ..DocumentConfig::default()
    }))
    .await;
    let (alice, session) = live_session(&gw).await;

    let resp = upload(
        &gw.base,
        &alice,
        &session,
        "probe.pdf",
        "application/pdf",
        minimal_pdf("Hello poppler stdin probe"),
    )
    .await;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let selected = gw
        .state
        .session_documents
        .select_for_turn(&session, &principal("alice"), true);
    assert!(
        selected.docs[0].text.contains("Hello poppler stdin probe"),
        "{:?}",
        selected.docs[0].text
    );
}
