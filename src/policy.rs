//! Intent classification, read-only personal guardrails, and authorized context injection.

use std::sync::OnceLock;

use axum::http::StatusCode;
use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::auth::{ApiError, require_scope};
use crate::config::TokenPrincipal;

pub const READ_ONLY_PERSONAL_GUARDRAIL: &str = "\
[AgentTalk Gateway Policy: Authenticated read-only personal query from an isolated prototype channel. \
Answer concisely for voice playback. You may read authorized personal context/memory/tools, \
but MUST NOT modify files, create/edit/delete calendar events, tasks, reminders, messages, \
memory entries, or trigger external side effects.]";

pub const GENERAL_ISOLATION_GUARDRAIL: &str = "\
[AgentTalk Gateway Policy: General non-personal turn from an isolated prototype channel. \
Answer concisely for voice playback. Do NOT access personal data, private memory, or perform side effects.]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sensitivity {
    General,
    Personal,
}

impl Sensitivity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Personal => "personal",
        }
    }
}

fn personal_patterns() -> &'static [Regex] {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        [
            r"\b(minha agenda|meus compromissos|na agenda|tenho (reuniao|compromisso)|calendario|meu calendario)\b",
            r"\b(minhas tarefas|meus lembretes|tarefas pendentes|meus afazeres|minha lista)\b",
            r"\b(meus emails|meu email|minhas mensagens|meu whatsapp|meu telegram|minhas notas|minhas anotacoes)\b",
            r"\b(minha memoria|o que voce lembra|o que voce sabe sobre mim|meu perfil|minhas preferencias)\b",
            r"\b(o que|algo|alguma coisa)\s+(eu )?(tenho|preciso)\s+(hoje|amanha|essa semana|esta semana|fazer)\b",
            r"\b(my calendar|my schedule|my agenda|my tasks|my reminders|my emails|my messages|my notes)\b",
            r"\b(what do i have|do i have any meetings|what do you remember about me|my preferences)\b",
        ]
        .into_iter()
        .map(|pat| Regex::new(pat).expect("valid static regex"))
        .collect()
    })
}

fn normalize(text: &str) -> String {
    text.to_lowercase()
        .nfkd()
        .filter(|ch| !unicode_normalization::char::is_combining_mark(*ch))
        .collect()
}

pub fn is_personal_query(text: &str) -> bool {
    let normalized = normalize(text);
    personal_patterns()
        .iter()
        .any(|re| re.is_match(&normalized))
}

pub fn authorize_turn_intent(
    principal: &TokenPrincipal,
    text: &str,
    requested_intent: &str,
) -> Result<Sensitivity, ApiError> {
    let intent = requested_intent.trim().to_ascii_lowercase();
    let needs_personal = match intent.as_str() {
        "" | "auto" => is_personal_query(text),
        "general" => false,
        "personal_read" => true,
        _ => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "bad_request",
                format!("Unsupported intent: '{requested_intent}'"),
            ));
        }
    };

    if needs_personal {
        require_scope(
            principal,
            "personal:read",
            Some("Personal read access is not authorized for this token."),
        )?;
        Ok(Sensitivity::Personal)
    } else {
        Ok(Sensitivity::General)
    }
}

pub fn build_adapter_prompt(
    user_text: &str,
    sensitivity: Sensitivity,
    read_only_guardrail: bool,
    shared_context_entries: &[(String, String)],
) -> String {
    let mut sections = Vec::new();
    if read_only_guardrail {
        sections.push(match sensitivity {
            Sensitivity::Personal => READ_ONLY_PERSONAL_GUARDRAIL.to_string(),
            Sensitivity::General => GENERAL_ISOLATION_GUARDRAIL.to_string(),
        });
    }
    if !shared_context_entries.is_empty() {
        let mut lines = vec![
            "[Authorized Shared Context — read-only excerpts from approved channels]".to_string(),
        ];
        for (source_channel, summary) in shared_context_entries {
            lines.push(format!("- ({source_channel}): {summary}"));
        }
        sections.push(lines.join("\n"));
    }
    sections.push(user_text.trim().to_string());
    sections.join("\n\n")
}
