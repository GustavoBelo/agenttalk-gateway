//! Tests for voice delegation bridge: plain_for_voice, junk filter, transcript continuity buffer,
//! scope enforcement, and fast barge-in cancellation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

use agenttalk_gateway::config::{
    AdapterKind, AgentConfig, AgentModelsConfig, AgentVoiceConfig, DelegationDepth, GatewayConfig,
    HermesTransport, ServerConfig, TokenPrincipal, VoiceConfig, WebConfig,
};
use agenttalk_gateway::policy::Sensitivity;
use agenttalk_gateway::server::GatewayState;
use agenttalk_gateway::voice::delegation::{
    DelegationOutcome, TranscriptRingBuffer, build_delegation_input, build_voice_system_prompt,
    codex_known_details_item, execute_delegation, is_junk_delegation, plain_for_voice,
};

#[test]
fn plain_for_voice_strips_markdown_code_and_urls() {
    let raw = "# Resumo\nVeja **o resultado** com `cargo test` e [este link](https://example.com/a).\n\n```rust\nfn main() {}\n```\n\n\nLink solto: https://example.org/secret";
    let clean = plain_for_voice(raw, 500, "pt-BR");
    assert!(!clean.contains("```"));
    assert!(!clean.contains("**"));
    assert!(!clean.contains("https://"));
    assert!(clean.contains("bloco de código omitido"));
    assert!(clean.contains("o resultado"));
    assert!(clean.contains("cargo test"));
    assert!(clean.contains("este link"));
    assert!(!clean.contains("\n\n\n"));

    let truncated = plain_for_voice("áéíóú12345", 5, "pt-BR");
    assert_eq!(truncated, "áéíóú");
}

#[test]
fn junk_delegation_filter_catches_multilingual_fillers_but_keeps_tasks() {
    assert!(is_junk_delegation(""));
    assert!(is_junk_delegation("Oi, tudo bem?"));
    assert!(is_junk_delegation("Alô? Tá me ouvindo?"));
    assert!(is_junk_delegation("Beleza, valeu!"));
    assert!(is_junk_delegation("ok, entendi"));
    assert!(is_junk_delegation("Hey, hello!"));
    assert!(is_junk_delegation("Dale, gracias"));

    assert!(!is_junk_delegation("Olha minha agenda de amanhã"));
    assert!(!is_junk_delegation("Check the failing unit tests in main"));
    assert!(!is_junk_delegation("Resumo das vagas salvas hoje"));
}

#[test]
fn transcript_ring_buffer_bounds_size_and_builds_codex_initial_items() {
    let mut buf = TranscriptRingBuffer::new(3);
    buf.push("user", "primeira fala");
    buf.push("assistant", "primeira resposta");
    buf.push("user", "segunda fala");
    buf.push("assistant", "segunda resposta");

    let entries = buf.entries();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].text, "primeira resposta");
    assert_eq!(buf.last_user_text().as_deref(), Some("segunda fala"));

    let ctx = buf.recent_context_block(2, "pt-BR").unwrap();
    assert!(ctx.contains("Conversa falada recente"));
    assert!(ctx.contains("segunda resposta"));

    let items = buf.to_codex_initial_items();
    assert_eq!(items.len(), 3);
    assert_eq!(items[2]["role"], "assistant");
    assert_eq!(items[2]["text"], "segunda resposta");
}

#[test]
fn voice_system_prompt_contains_policy_and_identity() {
    let prompt = build_voice_system_prompt(
        "Assistant",
        "pt-BR",
        Some("Calm and direct."),
        Some("Alice"),
    );
    assert!(prompt.contains("Assistant"));
    assert!(prompt.contains("VOICE DELEGATION POLICY"));
    assert!(prompt.contains("Calm and direct."));
    assert!(prompt.contains("authenticated speaker in this voice session is Alice"));
    // Chit-chat and general knowledge answered by the backend cost a round trip of dead air.
    assert!(prompt.contains("'como você está?'"));
    assert!(prompt.contains("general knowledge and curiosities"));
    assert!(prompt.len() < 2500);
}

#[test]
fn codex_known_details_item_carries_the_rule_and_the_persona() {
    let pt = codex_known_details_item(Some("  Eles moram em Springfield.  "), "pt-BR");
    assert_eq!(pt["role"], "developer");
    let text = pt["text"].as_str().unwrap();
    assert!(text.contains("nunca pergunte esses detalhes"), "{text}");
    assert!(text.ends_with("Eles moram em Springfield."), "{text}");

    let en = codex_known_details_item(Some("   "), "en-US");
    let text = en["text"].as_str().unwrap();
    assert!(text.ends_with("never ask for those details."), "{text}");
}

#[test]
fn delegation_input_includes_speaker_display_name_and_subject_fallback() {
    let with_name = build_delegation_input(
        Some("Alice Silva"),
        "alice",
        "Qual minha agenda hoje?",
        None,
        "pt-BR",
    );
    assert!(with_name.contains("Falante autenticado: Alice Silva (subject: alice)"));
    assert!(with_name.contains("Qual minha agenda hoje?"));

    let fallback_subject = build_delegation_input(None, "bob", "Check my schedule", None, "en-US");
    assert!(fallback_subject.contains("Authenticated speaker: bob"));
    assert!(!fallback_subject.contains("(subject:"));
}

fn build_state(mock_delay_ms: u64) -> (Arc<GatewayState>, TokenPrincipal, TokenPrincipal, TempDir) {
    let tmp = TempDir::new().unwrap();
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
            voice: AgentVoiceConfig::default(),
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
            state_db: tmp.path().join("deleg.sqlite3"),
            turn_timeout_seconds: 10.0,
        },
        voice: VoiceConfig::default(),
        web: WebConfig::default(),
        agents,
        tokens: vec![owner.clone(), guest.clone()],
        web_users: vec![],
    };
    let state = GatewayState::new(cfg).unwrap();
    (state, owner, guest, tmp)
}

#[tokio::test]
async fn delegation_enforces_personal_read_scope_and_persists_turns() {
    let (state, owner, guest, _tmp) = build_state(0);
    let owner_sess = state
        .store
        .create_session(&owner.subject, &owner.channel, &owner.agent, "voice", &[])
        .unwrap();
    let guest_sess = state
        .store
        .create_session(&guest.subject, &guest.channel, &guest.agent, "guest", &[])
        .unwrap();

    // Guest without personal:read is denied for personal_read intent
    let denied = execute_delegation(
        Arc::clone(&state),
        &guest,
        &guest_sess.session_id,
        "O que tem na minha agenda hoje?",
        "auto",
        None,
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    assert!(matches!(denied, DelegationOutcome::Denied { .. }));
    assert!(
        denied
            .to_voice_response_text("pt-BR")
            .contains("não está autorizado")
    );

    // Owner with personal:read succeeds and records turn in SQLite
    let ok = execute_delegation(
        Arc::clone(&state),
        &owner,
        &owner_sess.session_id,
        "O que tem na minha agenda hoje?",
        "personal_read",
        Some("[Conversa falada recente]\n- user: oi"),
        "pt-BR",
        CancellationToken::new(),
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;
    match ok {
        DelegationOutcome::Completed {
            text, sensitivity, ..
        } => {
            assert_eq!(sensitivity, Sensitivity::Personal);
            assert!(text.contains("agenda"));
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    let updated = state
        .store
        .get_session(&owner_sess.session_id)
        .unwrap()
        .unwrap();
    assert_eq!(updated.turn_count, 1);
}

#[tokio::test]
async fn delegation_cancellation_stops_slow_adapter_under_150ms() {
    let (state, owner, _guest, _tmp) = build_state(1500);
    let sess = state
        .store
        .create_session(&owner.subject, &owner.channel, &owner.agent, "slow", &[])
        .unwrap();

    let cancel = CancellationToken::new();
    let cancel_clone = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        cancel_clone.cancel();
    });

    let started = Instant::now();
    let outcome = execute_delegation(
        Arc::clone(&state),
        &owner,
        &sess.session_id,
        "Executa algo demorado",
        "general",
        None,
        "pt-BR",
        cancel,
        None,
        false,
        DelegationDepth::Quick,
    )
    .await;

    assert!(matches!(outcome, DelegationOutcome::Interrupted { .. }));
    assert!(
        started.elapsed() < Duration::from_millis(150),
        "cancellation took {:?}",
        started.elapsed()
    );
}

#[test]
fn spoken_replies_drop_the_leading_speaker_name() {
    use agenttalk_gateway::voice::delegation::strip_leading_address;
    assert_eq!(
        strip_leading_address("Alice, vai chover amanhã.", "Alice Silva"),
        "Vai chover amanhã."
    );
    assert_eq!(
        strip_leading_address("alice — pronto, marquei.", "Alice"),
        "Pronto, marquei."
    );
    assert_eq!(
        strip_leading_address("Alice! tudo certo.", "Alice"),
        "Tudo certo."
    );
    // Only an address is removed: the name as the subject of a sentence stays.
    assert_eq!(
        strip_leading_address("Alice e Bob têm Pilates.", "Alice"),
        "Alice e Bob têm Pilates."
    );
    assert_eq!(strip_leading_address("Alicia, oi.", "Alice"), "Alicia, oi.");
    assert_eq!(strip_leading_address("Pronto.", "Alice"), "Pronto.");
    assert_eq!(strip_leading_address("Alice!", "Alice"), "Alice!");
    assert_eq!(strip_leading_address("Alice!!", "Alice"), "Alice!!");
    assert_eq!(
        strip_leading_address("Alice,\n\"pronto\"", "Alice"),
        "\"Pronto\""
    );
    assert_eq!(strip_leading_address("Alice, oi.", "\"Alice\""), "Oi.");
    assert_eq!(
        strip_leading_address("Júlia, tudo certo.", "JÚLIA"),
        "Tudo certo."
    );
}
