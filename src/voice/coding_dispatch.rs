//! Two-stage voice coding dispatch.
//!
//! Stage 1 (plan): the live voice model may call `dispatch_coding_plan`, which signs and POSTs a
//! `coding.plan` event to the configured webhook and parks the request as the session's single
//! pending approval.
//!
//! Stage 2 (execute): only the gateway can approve. It watches the *user's* transcribed speech on
//! an authenticated web voice session for a magic phrase and, on a match, consumes the pending
//! approval and POSTs `coding.execute`. The phrase is never stored: the config holds only the
//! SHA-256 of its normalized form, and every 1..=[`MAX_PHRASE_WORDS`]-word window of what the
//! user says is hashed and compared in constant time. The model has no tool that reaches stage 2.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ring::digest::{SHA256, digest};
use ring::hmac;
use serde_json::{Value, json};
use subtle::ConstantTimeEq;
use tokio::sync::mpsc;
use unicode_normalization::UnicodeNormalization;

use crate::config::{CodingDispatchConfig, TokenPrincipal};
use crate::store::random_id;
use crate::voice::LiveServerEvent;

/// Longest magic phrase the matcher can recognize (the size of the largest hashed window).
pub const MAX_PHRASE_WORDS: usize = 6;
const MAX_TITLE_CHARS: usize = 120;
const MAX_PROMPT_CHARS: usize = 8000;
/// Spoken words kept for matching; enough to hold a phrase split across transcript fragments.
const HEARD_TAIL_CHARS: usize = 600;
const WEBHOOK_TIMEOUT: Duration = Duration::from_secs(10);
/// After the phrase approves a plan, new plans are refused for this long: the model tends to
/// react to the spoken confirmation by calling the plan tool again, which would re-send the same
/// work as a fresh plan.
const PLAN_COOLDOWN_AFTER_APPROVAL: Duration = Duration::from_secs(30);
/// Plan rejections that leave the session's current plan intact; the PWA shows no error for them.
pub const SOFT_PLAN_REJECTIONS: [&str; 2] = ["plan_already_pending", "plan_just_approved"];
/// Name of the function the voice model sees for stage 1.
pub const CODING_PLAN_TOOL: &str = "dispatch_coding_plan";
/// Read-only tool the voice model can call to check whether a coding task was approved/executed.
pub const CODING_STATUS_TOOL: &str = "check_coding_dispatch_status";
/// Codex handoff text that asks for the same read-only status (realtime has no custom tools).
pub const CODING_STATUS_MARKER: &str = "CODING_STATUS";
pub const SIGNATURE_HEADER: &str = "X-AgentTalk-Signature";

/// Canonical form both `hash-phrase` and the live matcher hash: lowercase, accents folded,
/// apostrophes dropped, every other punctuation or symbol turned into a word break, whitespace
/// collapsed. Speech-to-text punctuates unpredictably, so it must not decide a match.
pub fn normalize_phrase(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut at_break = true;
    for ch in input.to_lowercase().nfkd() {
        if unicode_normalization::char::is_combining_mark(ch) {
            continue;
        }
        let folded: &str = match ch {
            '\'' | '’' | '‘' | '`' | '´' => continue,
            'ß' => "ss",
            'æ' => "ae",
            'œ' => "oe",
            'ø' => "o",
            'đ' => "d",
            'ł' => "l",
            _ => "",
        };
        if !folded.is_empty() {
            out.push_str(folded);
            at_break = false;
        } else if ch.is_alphanumeric() {
            out.push(ch);
            at_break = false;
        } else if !at_break {
            out.push(' ');
            at_break = true;
        }
    }
    out.truncate(out.trim_end().len());
    out
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(digest(&SHA256, bytes).as_ref());
    out
}

pub fn to_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut acc, b| {
        let _ = write!(acc, "{b:02x}");
        acc
    })
}

pub(crate) fn parse_phrase_digest(hex: Option<&str>) -> Option<[u8; 32]> {
    from_hex32(hex?)
}

fn from_hex32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 || !hex.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Hex SHA-256 of the normalized phrase, for `[voice.coding_dispatch].magic_phrase_sha256`.
pub fn phrase_sha256_hex(phrase: &str) -> String {
    to_hex(&sha256(normalize_phrase(phrase).as_bytes()))
}

/// Whether any contiguous 1..=[`MAX_PHRASE_WORDS`]-word window of `spoken` hashes to `expected`.
/// Every window is hashed and compared without an early exit, so timing does not reveal how
/// close the user came.
pub fn contains_magic_phrase(spoken: &str, expected: &[u8; 32]) -> bool {
    let normalized = normalize_phrase(spoken);
    let words: Vec<&str> = normalized.split(' ').filter(|w| !w.is_empty()).collect();
    let mut found = 0u8;
    for start in 0..words.len() {
        let mut window = String::new();
        for word in words.iter().skip(start).take(MAX_PHRASE_WORDS) {
            if !window.is_empty() {
                window.push(' ');
            }
            window.push_str(word);
            found |= sha256(window.as_bytes()).ct_eq(expected).unwrap_u8();
        }
    }
    found == 1
}

/// `spoken` without the magic phrase, or `None` when it is not there. The phrase may contain a word
/// that means "no" on its own, so a refusal has to be looked for around it.
pub fn words_around_magic_phrase(spoken: &str, expected: &[u8; 32]) -> Option<String> {
    let normalized = normalize_phrase(spoken);
    let words: Vec<&str> = normalized.split_whitespace().collect();
    for start in 0..words.len() {
        for end in start + 1..=words.len().min(start + MAX_PHRASE_WORDS) {
            if bool::from(sha256(words[start..end].join(" ").as_bytes()).ct_eq(expected)) {
                return Some([&words[..start], &words[end..]].concat().join(" "));
            }
        }
    }
    None
}

/// `sha256=<hex>` HMAC-SHA256 of `body`, as sent in [`SIGNATURE_HEADER`].
pub fn sign_body(secret: &[u8], body: &[u8]) -> String {
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret);
    format!("sha256={}", to_hex(hmac::sign(&key, body).as_ref()))
}

#[derive(Debug, Clone)]
pub struct DispatchError {
    pub code: &'static str,
    pub message: String,
}

impl DispatchError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// What the UI and the voice model may know about a dispatch; never the prompt body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchSummary {
    pub dispatch_id: String,
    pub project: String,
    pub title: String,
    pub expires_in_secs: u64,
}

impl DispatchSummary {
    pub fn event(&self, kind: &str) -> Value {
        json!({
            "type": kind,
            "dispatch_id": self.dispatch_id,
            "project": self.project,
            "title": self.title,
            "expires_in_secs": self.expires_in_secs,
        })
    }
}

/// A pending approval the user's phrase consumed; only [`SessionDispatch::execute`] can spend it.
pub struct Approval(Pending);

pub enum HearCheck {
    Nothing,
    Expired(DispatchSummary),
    Approved(Approval),
}

#[derive(Debug)]
pub enum HearOutcome {
    Nothing,
    /// The pending approval timed out before the phrase was heard.
    Expired(DispatchSummary),
    Executed(DispatchSummary),
    /// The phrase matched and the approval was consumed, but the webhook did not accept it.
    ExecuteFailed(DispatchSummary, String),
}

struct Pending {
    dispatch_id: String,
    project: String,
    title: String,
    prompt: String,
    ttl_secs: u64,
    expires_at: Instant,
}

impl Pending {
    fn summary(&self) -> DispatchSummary {
        DispatchSummary {
            dispatch_id: self.dispatch_id.clone(),
            project: self.project.clone(),
            title: self.title.clone(),
            expires_in_secs: self.ttl_secs,
        }
    }
}

#[derive(Debug, Clone)]
enum LastOutcome {
    Executing {
        title: String,
        project: String,
    },
    Executed {
        title: String,
        project: String,
    },
    ExecuteFailed {
        title: String,
        project: String,
        error: String,
    },
    Expired {
        title: String,
        project: String,
    },
}

#[derive(Default)]
struct SessionState {
    pending: Option<Pending>,
    /// Raw tail of what the user said since the plan was registered.
    heard: String,
    /// The same fragments joined with a space. Speech-to-text sometimes sends whole words without
    /// their leading space, which fuses them in `heard`; sub-word fragments are only whole in
    /// `heard`. Matching either keeps both transcript styles working.
    heard_spaced: String,
    /// A `plan` call is between its guard and its webhook answer; a second one must not race it.
    planning: bool,
    /// When the phrase last consumed an approval, for [`PLAN_COOLDOWN_AFTER_APPROVAL`].
    approved_at: Option<Instant>,
    /// Last completed/in-flight outcome so the voice model can always report status accurately.
    last_outcome: Option<LastOutcome>,
}

impl SessionState {
    fn clear_heard(&mut self) {
        self.heard.clear();
        self.heard_spaced.clear();
    }

    fn hear(&mut self, fragment: &str) {
        self.heard.push_str(fragment);
        self.heard_spaced.push(' ');
        self.heard_spaced.push_str(fragment);
        keep_tail(&mut self.heard);
        keep_tail(&mut self.heard_spaced);
    }
}

fn keep_tail(text: &mut String) {
    let excess = text.chars().count().saturating_sub(HEARD_TAIL_CHARS);
    if excess > 0 {
        *text = text.chars().skip(excess).collect();
    }
}

/// Clears [`SessionState::planning`] however `plan` returns, including a cancelled future.
struct PlanningSlot<'a>(&'a Mutex<SessionState>);

impl Drop for PlanningSlot<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.0.lock() {
            state.planning = false;
        }
    }
}

/// Process-wide pieces shared by every session.
struct Runtime {
    cfg: CodingDispatchConfig,
    digest: [u8; 32],
    http: reqwest::Client,
}

/// One authenticated web voice session's dispatch state.
pub struct SessionDispatch {
    runtime: Arc<Runtime>,
    subject: String,
    state: Mutex<SessionState>,
}

impl SessionDispatch {
    pub fn allowed_projects(&self) -> &[String] {
        &self.runtime.cfg.allowed_projects
    }

    async fn post_event(&self, body: &Value) -> Result<(), DispatchError> {
        let cfg = &self.runtime.cfg;
        let url = cfg.webhook_url.as_deref().unwrap_or_default();
        let bytes = serde_json::to_vec(body)
            .map_err(|e| DispatchError::new("encode_failed", e.to_string()))?;
        let signature = sign_body(&cfg.hmac_secret.0, &bytes);
        let resp = self
            .runtime
            .http
            .post(url)
            .header("Content-Type", "application/json")
            .header(SIGNATURE_HEADER, signature)
            .body(bytes)
            .send()
            .await
            .map_err(|e| DispatchError::new("webhook_unreachable", e.without_url().to_string()))?;
        if resp.status().is_success() {
            Ok(())
        } else {
            Err(DispatchError::new(
                "webhook_rejected",
                format!("webhook answered HTTP {}", resp.status().as_u16()),
            ))
        }
    }

    fn event_body(&self, event: &str, mode: &str, p: &Pending) -> Value {
        json!({
            "event": event,
            "dispatch_id": p.dispatch_id,
            "project": p.project,
            "title": p.title,
            "prompt": p.prompt,
            "subject": self.subject,
            "mode": mode,
            "issued_at": chrono::Utc::now().timestamp(),
        })
    }

    /// Stage 1. Validates the request, tells the webhook, and parks it as the pending approval.
    /// Rejects creating a new plan while an unexpired plan is still awaiting the user's spoken
    /// confirmation phrase, preventing the voice model from overwriting the pending approval or
    /// clearing the transcript tail when the user speaks the confirmation phrase.
    pub async fn plan(
        &self,
        project: &str,
        title: &str,
        prompt: &str,
    ) -> Result<DispatchSummary, DispatchError> {
        let _slot = {
            let mut state = self.state.lock().expect("coding state");
            if state.planning {
                return Err(DispatchError::new(
                    "plan_already_pending",
                    format!(
                        "Another plan is being prepared right now. Do NOT call {CODING_PLAN_TOOL} \
                         again; wait for its result or call {CODING_STATUS_TOOL}."
                    ),
                ));
            }
            let just_approved = matches!(state.last_outcome, Some(LastOutcome::Executing { .. }))
                || state
                    .approved_at
                    .is_some_and(|at| at.elapsed() < PLAN_COOLDOWN_AFTER_APPROVAL);
            if just_approved
                && let Some(
                    LastOutcome::Executing { title, project }
                    | LastOutcome::Executed { title, project }
                    | LastOutcome::ExecuteFailed { title, project, .. },
                ) = state.last_outcome.as_ref()
            {
                return Err(DispatchError::new(
                    "plan_just_approved",
                    format!(
                        "Plan \"{title}\" ({project}) was just approved by the user's confirmation \
                         phrase. Do NOT call {CODING_PLAN_TOOL} again for it; call \
                         {CODING_STATUS_TOOL} to report whether it was sent."
                    ),
                ));
            }
            if let Some(existing) = state.pending.as_ref() {
                if Instant::now() < existing.expires_at {
                    return Err(DispatchError::new(
                        "plan_already_pending",
                        format!(
                            "Plan \"{}\" ({}) is already waiting for the user's spoken confirmation \
                             phrase. Do NOT call {CODING_PLAN_TOOL} again to confirm or execute; \
                             wait for the user's phrase or call {CODING_STATUS_TOOL}.",
                            existing.title, existing.project
                        ),
                    ));
                }
                let expired = existing.summary();
                state.last_outcome = Some(LastOutcome::Expired {
                    title: expired.title,
                    project: expired.project,
                });
                state.pending = None;
                state.clear_heard();
            }
            state.planning = true;
            PlanningSlot(&self.state)
        };
        let project = project.trim();
        let canonical = self
            .runtime
            .cfg
            .allowed_projects
            .iter()
            .find(|p| p.eq_ignore_ascii_case(project))
            .cloned()
            .ok_or_else(|| {
                DispatchError::new(
                    "project_not_allowed",
                    format!(
                        "Project is not allowed. Allowed: {}.",
                        self.runtime.cfg.allowed_projects.join(", ")
                    ),
                )
            })?;
        let title = title.trim();
        let prompt = prompt.trim();
        if title.is_empty()
            || title.chars().count() > MAX_TITLE_CHARS
            || title.chars().any(char::is_control)
        {
            return Err(DispatchError::new(
                "invalid_title",
                format!("Title must be 1-{MAX_TITLE_CHARS} characters."),
            ));
        }
        if prompt.is_empty() || prompt.chars().count() > MAX_PROMPT_CHARS || prompt.contains('\0') {
            return Err(DispatchError::new(
                "invalid_prompt",
                format!("Prompt must be 1-{MAX_PROMPT_CHARS} characters."),
            ));
        }

        let ttl_secs = self.runtime.cfg.approval_ttl_secs;
        let pending = Pending {
            dispatch_id: random_id("disp"),
            project: canonical,
            title: title.to_string(),
            prompt: prompt.to_string(),
            ttl_secs,
            expires_at: Instant::now() + Duration::from_secs(ttl_secs),
        };
        self.post_event(&self.event_body("coding.plan", "plan", &pending))
            .await?;
        let summary = pending.summary();
        let mut state = self.state.lock().expect("coding state");
        state.pending = Some(pending);
        // Only speech after the plan can approve it.
        state.clear_heard();
        Ok(summary)
    }

    /// Stage 2, step one. Feed every *user* transcript fragment here, in order and without
    /// awaiting anything in between. A match consumes the pending approval under the lock, so
    /// concurrent callers (an engine failover, two transcript sources) cannot execute it twice.
    pub fn check_user(&self, fragment: &str) -> HearCheck {
        let mut state = self.state.lock().expect("coding state");
        let Some(pending) = state.pending.as_ref() else {
            return HearCheck::Nothing;
        };
        if Instant::now() >= pending.expires_at {
            let summary = pending.summary();
            state.last_outcome = Some(LastOutcome::Expired {
                title: summary.title.clone(),
                project: summary.project.clone(),
            });
            state.pending = None;
            state.clear_heard();
            return HearCheck::Expired(summary);
        }
        state.hear(fragment);
        // Both are always hashed (no short-circuit) to keep the comparison time flat.
        let raw = contains_magic_phrase(&state.heard, &self.runtime.digest);
        let spaced = contains_magic_phrase(&state.heard_spaced, &self.runtime.digest);
        if raw | spaced {
            state.clear_heard();
            if let Some(pending) = state.pending.take() {
                state.approved_at = Some(Instant::now());
                state.last_outcome = Some(LastOutcome::Executing {
                    title: pending.title.clone(),
                    project: pending.project.clone(),
                });
                return HearCheck::Approved(Approval(pending));
            }
        }
        HearCheck::Nothing
    }

    /// Marks the end of a user turn so the next utterance cannot fuse onto the end of the previous
    /// word (for example `"ok"` followed by the magic phrase becoming `"ok<phrase>"`).
    pub fn end_user_turn(&self) {
        let mut state = self.state.lock().expect("coding state");
        if !state.heard.is_empty() && !state.heard.ends_with(' ') {
            state.heard.push(' ');
        }
    }

    /// Stage 2, step two: tells the webhook to run an approval `check_user` consumed.
    pub async fn execute(&self, approval: Approval) -> HearOutcome {
        let pending = approval.0;
        let summary = pending.summary();
        let outcome = match self
            .post_event(&self.event_body("coding.execute", "execute", &pending))
            .await
        {
            Ok(()) => HearOutcome::Executed(summary),
            Err(err) => HearOutcome::ExecuteFailed(summary, err.message),
        };
        let mut state = self.state.lock().expect("coding state");
        state.last_outcome = match &outcome {
            HearOutcome::Executed(s) => Some(LastOutcome::Executed {
                title: s.title.clone(),
                project: s.project.clone(),
            }),
            HearOutcome::ExecuteFailed(s, err) => Some(LastOutcome::ExecuteFailed {
                title: s.title.clone(),
                project: s.project.clone(),
                error: err.clone(),
            }),
            HearOutcome::Nothing | HearOutcome::Expired(_) => state.last_outcome.clone(),
        };
        outcome
    }

    /// `check_user` and `execute` in one call, for callers that may await the webhook inline.
    pub async fn hear_user(&self, fragment: &str) -> HearOutcome {
        match self.check_user(fragment) {
            HearCheck::Nothing => HearOutcome::Nothing,
            HearCheck::Expired(summary) => HearOutcome::Expired(summary),
            HearCheck::Approved(approval) => self.execute(approval).await,
        }
    }

    /// Drops an approval that outlived its TTL and reports it, for sessions where nobody spoke.
    pub fn take_expired(&self) -> Option<DispatchSummary> {
        let mut state = self.state.lock().expect("coding state");
        if state
            .pending
            .as_ref()
            .is_some_and(|p| Instant::now() >= p.expires_at)
        {
            state.clear_heard();
            let summary = state.pending.take().map(|p| p.summary());
            if let Some(ref s) = summary {
                state.last_outcome = Some(LastOutcome::Expired {
                    title: s.title.clone(),
                    project: s.project.clone(),
                });
            }
            return summary;
        }
        None
    }

    /// Read-only summary of the current or most recent coding dispatch state in this session.
    pub fn status_text(&self, language: &str) -> String {
        let pt = crate::voice::delegation::is_portuguese(language);
        let mut state = self.state.lock().expect("coding state");
        if let Some(pending) = state.pending.as_ref() {
            let now = Instant::now();
            if now >= pending.expires_at {
                let s = pending.summary();
                state.last_outcome = Some(LastOutcome::Expired {
                    title: s.title.clone(),
                    project: s.project.clone(),
                });
                state.pending = None;
                state.clear_heard();
            } else {
                let rem_mins = pending
                    .expires_at
                    .saturating_duration_since(now)
                    .as_secs()
                    .div_ceil(60)
                    .max(1);
                return if pt {
                    format!(
                        "O plano \"{}\" ({}) está preparado e ainda aguarda a frase de \
                         confirmação (expira em cerca de {} min). Ainda não foi executado.",
                        pending.title, pending.project, rem_mins
                    )
                } else {
                    format!(
                        "Plan \"{}\" ({}) is prepared and still waiting for the confirmation \
                         phrase (expires in about {} min). Not executed yet.",
                        pending.title, pending.project, rem_mins
                    )
                };
            }
        }
        match &state.last_outcome {
            Some(LastOutcome::Executing { title, project }) => {
                if pt {
                    format!(
                        "A tarefa \"{title}\" ({project}) foi aprovada pela frase de confirmação \
                         e está sendo enviada ao T3 Code agora."
                    )
                } else {
                    format!(
                        "Task \"{title}\" ({project}) was approved by the confirmation phrase \
                         and is being sent to T3 Code now."
                    )
                }
            }
            Some(LastOutcome::Executed { title, project }) => {
                if pt {
                    format!(
                        "Sim: a tarefa \"{title}\" ({project}) JÁ FOI APROVADA pela frase de \
                         confirmação e ENVIADA com sucesso para execução no T3 Code."
                    )
                } else {
                    format!(
                        "Yes: task \"{title}\" ({project}) WAS APPROVED by the confirmation \
                         phrase and SENT to T3 Code for execution."
                    )
                }
            }
            Some(LastOutcome::ExecuteFailed {
                title,
                project,
                error,
            }) => {
                if pt {
                    format!(
                        "A aprovação da tarefa \"{title}\" ({project}) foi reconhecida, mas o \
                         envio ao T3 Code FALHOU: {error}."
                    )
                } else {
                    format!(
                        "Approval for task \"{title}\" ({project}) matched, but sending it to \
                         T3 Code FAILED: {error}."
                    )
                }
            }
            Some(LastOutcome::Expired { title, project }) => {
                if pt {
                    format!(
                        "O plano \"{title}\" ({project}) expirou antes da confirmação e não foi \
                         executado."
                    )
                } else {
                    format!(
                        "Plan \"{title}\" ({project}) expired before confirmation and was not \
                         executed."
                    )
                }
            }
            None => {
                if pt {
                    "Não há nenhum plano de código pendente ou enviado nesta sessão.".into()
                } else {
                    "There is no pending or executed coding plan in this session.".into()
                }
            }
        }
    }

    #[cfg(test)]
    pub fn has_pending(&self) -> bool {
        self.state.lock().expect("coding state").pending.is_some()
    }
}

/// Maps sessions to their dispatch state. A session only gets an entry when the feature is on
/// and the caller is an allowed subject on an authenticated *web* session: anything else (a
/// bearer-token client, a text channel) simply has no dispatch capability to abuse.
pub struct CodingDispatchRegistry {
    runtime: Option<Arc<Runtime>>,
    sessions: Mutex<HashMap<String, (u64, Arc<SessionDispatch>)>>,
    generation: AtomicU64,
}

impl CodingDispatchRegistry {
    pub fn new(cfg: &CodingDispatchConfig) -> Self {
        let runtime = cfg
            .enabled
            .then(|| {
                let digest = from_hex32(cfg.magic_phrase_sha256.as_deref()?)?;
                cfg.webhook_url.as_ref()?;
                if cfg.hmac_secret.0.is_empty() {
                    return None;
                }
                let http = reqwest::Client::builder()
                    .redirect(reqwest::redirect::Policy::none())
                    .timeout(WEBHOOK_TIMEOUT)
                    .build()
                    .ok()?;
                Some(Arc::new(Runtime {
                    cfg: cfg.clone(),
                    digest,
                    http,
                }))
            })
            .flatten();
        Self {
            runtime,
            sessions: Mutex::new(HashMap::new()),
            generation: AtomicU64::new(0),
        }
    }

    /// Whether `principal` is a logged-in web user (cookie session), not a bearer token.
    pub fn is_web_session(principal: &TokenPrincipal) -> bool {
        principal.token.is_empty() && principal.client_id.starts_with("web:")
    }

    /// Opens dispatch state for a voice session if the caller qualifies; returns a monotonically
    /// increasing generation ID when opened so a stale bridge drop cannot clear a newer bridge.
    pub fn begin(&self, session_id: &str, principal: &TokenPrincipal) -> Option<u64> {
        let runtime = self.runtime.as_ref()?;
        if !Self::is_web_session(principal)
            || !runtime
                .cfg
                .allowed_subjects
                .iter()
                .any(|s| s == &principal.subject)
        {
            return None;
        }
        let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        let dispatch = Arc::new(SessionDispatch {
            runtime: Arc::clone(runtime),
            subject: principal.subject.clone(),
            state: Mutex::new(SessionState::default()),
        });
        self.sessions
            .lock()
            .expect("coding sessions")
            .insert(session_id.to_string(), (generation, dispatch));
        Some(generation)
    }

    pub fn get(&self, session_id: &str) -> Option<Arc<SessionDispatch>> {
        self.sessions
            .lock()
            .expect("coding sessions")
            .get(session_id)
            .map(|(_, d)| Arc::clone(d))
    }

    /// Closes the session's dispatch slot only if `generation` still owns it.
    pub fn end(&self, session_id: &str, generation: u64) {
        let mut guard = self.sessions.lock().expect("coding sessions");
        if guard
            .get(session_id)
            .is_some_and(|(current, _)| *current == generation)
        {
            guard.remove(session_id);
        }
    }
}

/// Routes one user transcript fragment through stage 2 and reports the result to the PWA.
/// The consuming check runs inline (so fragments stay ordered); only the webhook call, which
/// may take seconds, is spawned off the engine's event loop.
///
/// Returns `true` when the fragment matched and consumed a pending approval, so callers can omit
/// the confirmation utterance from conversation context forwarded to backend agents.
pub fn dispatch_user_speech(
    dispatch: &Arc<SessionDispatch>,
    fragment: &str,
    language: &str,
    server_tx: &mpsc::Sender<LiveServerEvent>,
    model_notify_tx: Option<&mpsc::Sender<String>>,
) -> bool {
    let pt = crate::voice::delegation::is_portuguese(language);
    match dispatch.check_user(fragment) {
        HearCheck::Nothing => false,
        HearCheck::Expired(summary) => {
            let tx = server_tx.clone();
            let notify = model_notify_tx.cloned();
            let notice = if pt {
                format!(
                    "[Atualização do gateway: O prazo de aprovação do plano \"{}\" ({}) expirou \
                     antes da confirmação. Avise o usuário brevemente que precisa preparar \
                     novamente se ainda quiser executar.]",
                    summary.title, summary.project
                )
            } else {
                format!(
                    "[Gateway update: Approval for coding plan \"{}\" ({}) expired before \
                     confirmation. Briefly let the user know you need to prepare it again.]",
                    summary.title, summary.project
                )
            };
            tokio::spawn(async move {
                let _ = tx
                    .send(LiveServerEvent::Meta(summary.event("coding.expired")))
                    .await;
                if let Some(ntx) = notify {
                    let _ = ntx.send(notice).await;
                }
            });
            false
        }
        HearCheck::Approved(approval) => {
            let dispatch = Arc::clone(dispatch);
            let tx = server_tx.clone();
            let notify = model_notify_tx.cloned();
            tokio::spawn(async move {
                let (event, notice) = match dispatch.execute(approval).await {
                    HearOutcome::Executed(summary) => {
                        let msg = if pt {
                            format!(
                                "[Atualização do gateway: A tarefa de código \"{}\" ({}) FOI \
                                 APROVADA pela frase de confirmação e ENVIADA com sucesso para \
                                 execução no T3 Code. Confirme brevemente em voz alta ao usuário \
                                 que já foi enviada.]",
                                summary.title, summary.project
                            )
                        } else {
                            format!(
                                "[Gateway update: Coding task \"{}\" ({}) WAS APPROVED by the \
                                 confirmation phrase and SENT to T3 Code for execution. Briefly \
                                 confirm aloud to the user that it has been sent.]",
                                summary.title, summary.project
                            )
                        };
                        (summary.event("coding.executed"), msg)
                    }
                    HearOutcome::ExecuteFailed(summary, error) => {
                        let msg = if pt {
                            format!(
                                "[Atualização do gateway: A aprovação foi reconhecida, mas FALHOU \
                                 o envio da tarefa \"{}\" ({}) para o T3 Code: {}. Avise o \
                                 usuário brevemente em voz alta.]",
                                summary.title, summary.project, error
                            )
                        } else {
                            format!(
                                "[Gateway update: Approval matched, but sending task \"{}\" ({}) \
                                 to T3 Code FAILED: {}. Briefly inform the user aloud.]",
                                summary.title, summary.project, error
                            )
                        };
                        let mut ev = summary.event("coding.execute_failed");
                        ev["message"] = json!(error);
                        (ev, msg)
                    }
                    HearOutcome::Nothing | HearOutcome::Expired(_) => return,
                };
                let _ = tx.send(LiveServerEvent::Meta(event)).await;
                if let Some(ntx) = notify {
                    let _ = ntx.send(notice).await;
                }
            });
            true
        }
    }
}

/// Emits `coding.expired` to the PWA if a pending approval has outlived its TTL during silence.
pub async fn check_expired(dispatch: &SessionDispatch, server_tx: &mpsc::Sender<LiveServerEvent>) {
    if let Some(summary) = dispatch.take_expired() {
        let _ = server_tx
            .send(LiveServerEvent::Meta(summary.event("coding.expired")))
            .await;
    }
}

/// Runs stage 1 for the voice model and reports it to the PWA; returns the text for the model.
pub async fn run_plan(
    dispatch: &SessionDispatch,
    language: &str,
    project: &str,
    title: &str,
    prompt: &str,
    server_tx: &mpsc::Sender<LiveServerEvent>,
) -> String {
    let outcome = dispatch.plan(project, title, prompt).await;
    match &outcome {
        Ok(summary) => {
            let _ = server_tx
                .send(LiveServerEvent::Meta(summary.event("coding.planned")))
                .await;
        }
        Err(err) if SOFT_PLAN_REJECTIONS.contains(&err.code) => {
            // Keep the existing plan's notice visible in the PWA instead of flashing an error.
        }
        Err(err) => {
            let _ = server_tx
                .send(LiveServerEvent::Meta(json!({
                    "type": "coding.plan_failed",
                    "code": err.code,
                    "message": err.message,
                })))
                .await;
        }
    }
    plan_result_text(language, &outcome)
}

/// Instructions appended to the voice system prompt when planning is available. They describe
/// the plan stage only: the approval phrase is deliberately unknown to the model.
pub fn prompt_addendum(language: &str, projects: &[String], via_marker: bool) -> String {
    let pt = crate::voice::delegation::is_portuguese(language);
    let list = projects.join(", ");
    let status = match (via_marker, pt) {
        (false, true) => format!("chame a ferramenta {CODING_STATUS_TOOL}"),
        (false, false) => format!("call the {CODING_STATUS_TOOL} tool"),
        (true, true) => format!("delegue exatamente `{CODING_STATUS_MARKER}`"),
        (true, false) => format!("hand off exactly `{CODING_STATUS_MARKER}`"),
    };
    let how = match (via_marker, pt) {
        (false, true) => "Chame a ferramenta dispatch_coding_plan",
        (false, false) => "Call the dispatch_coding_plan tool",
        (true, true) => {
            "Delegue exatamente no formato `CODING_PLAN <projeto> | <título curto> | <instruções completas>`"
        }
        (true, false) => {
            "Hand off exactly in the form `CODING_PLAN <project> | <short title> | <full instructions>`"
        }
    };
    if pt {
        format!(
            "CODING TASKS:\nQuando o usuário pedir uma tarefa de programação em um destes \
             projetos ({list}), {how} com o projeto, um título curto e instruções completas. \
             Só vale para escrever ou mudar o código de um projeto que o usuário citou: apagar, \
             mover ou ler arquivos do computador, agenda, mensagens e casa NÃO são programação e \
             vão para o agente backend, que faz a própria confirmação. \
             Isso apenas PREPARA o trabalho: nada é executado até o usuário confirmar por voz \
             com a frase de confirmação pessoal dele. Depois de preparar, diga o título e peça \
             a confirmação. Você não conhece essa frase: nunca a peça, adivinhe ou repita. \
             NUNCA chame {CODING_PLAN_TOOL} de novo quando o usuário estiver confirmando ou \
             repetindo a frase de confirmação: essa ferramenta serve só para criar um plano novo. \
             Se o usuário perguntar sobre a frase de confirmação ou sobre o disparo para o T3 Code, \
             NÃO delegue ao agente backend: explique diretamente que o gateway valida a frase \
             configurada automaticamente por hash após você preparar um plano com {CODING_PLAN_TOOL}, \
             e que ações pessoais comuns (agenda, lembretes) usam o login do app e não precisam da \
             frase; só as graves pedem a mesma frase, quando o backend avisar. Se o usuário perguntar se o plano foi aprovado, \
             enviado ou executado, SEMPRE {status} para consultar o estado real no gateway e \
             responda em voz alta com certeza o que ela disser (nunca diga que não consegue saber). \
             Depois de preparar um plano, QUALQUER fala curta do usuário pode ser a frase de \
             confirmação: antes de responder, SEMPRE {status} e diga o resultado. Nunca diga que \
             a frase não foi reconhecida sem antes consultar o estado; só peça para repetir se \
             o estado ainda for aguardando confirmação."
        )
    } else {
        format!(
            "CODING TASKS:\nWhen the user asks for a coding task in one of these projects \
             ({list}), {how} with the project, a short title and complete instructions. It is only for \
             writing or changing the code of a project the user named: deleting, moving or reading \
             files on the computer, calendar, messages and home are NOT coding and go to the \
             backend agent, which asks for its own confirmation. This only \
             PREPARES the work: nothing runs until the user confirms by voice with their personal \
             confirmation phrase. After preparing, state the title and ask for confirmation. You \
             do not know that phrase: never ask for, guess or repeat it. NEVER call \
             {CODING_PLAN_TOOL} again when the user is confirming or repeating their confirmation \
             phrase: that tool only creates a new plan. If the user asks about \
             the confirmation phrase or T3 Code dispatch, do NOT delegate to the backend agent: \
             explain directly that the gateway validates the configured phrase by hash after a \
             plan is prepared with {CODING_PLAN_TOOL}, and that ordinary personal actions (calendar, \
             reminders) use the app login and need no phrase; only grave ones ask for the same \
             phrase, when the backend says so. Whenever the user asks whether the plan was approved, sent, or executed, \
             ALWAYS {status} to check the real gateway state and say its answer aloud with \
             certainty (never claim you cannot know). After a plan is prepared, ANY short user \
             utterance may be the confirmation phrase: before replying, ALWAYS {status} and say \
             the result. Never say the phrase was not recognized without checking first; only \
             ask the user to repeat it if the state is still waiting for confirmation."
        )
    }
}

/// Text handed back to the voice model after a plan attempt.
pub fn plan_result_text(
    language: &str,
    outcome: &Result<DispatchSummary, DispatchError>,
) -> String {
    let pt = crate::voice::delegation::is_portuguese(language);
    match (outcome, pt) {
        (Ok(s), true) => format!(
            "Plano \"{}\" ({}) preparado. Peça ao usuário que confirme com a frase de \
             confirmação dele nos próximos {} minutos. Nada foi executado ainda.",
            s.title,
            s.project,
            s.expires_in_secs.div_ceil(60)
        ),
        (Ok(s), false) => format!(
            "Plan \"{}\" ({}) prepared. Ask the user to confirm with their confirmation phrase \
             within {} minutes. Nothing has run yet.",
            s.title,
            s.project,
            s.expires_in_secs.div_ceil(60)
        ),
        (Err(e), true) if e.code == "plan_already_pending" => format!(
            "Já existe um plano preparado aguardando a frase de confirmação do usuário; nenhum \
             plano novo foi criado. NÃO chame {CODING_PLAN_TOOL} de novo para confirmar: espere o \
             usuário dizer a frase, ou chame {CODING_STATUS_TOOL} se ele perguntar o estado. \
             Detalhe: {}",
            e.message
        ),
        (Err(e), true) if e.code == "plan_just_approved" => format!(
            "O plano acabou de ser aprovado pela frase de confirmação do usuário; nenhum plano \
             novo foi criado. NÃO chame {CODING_PLAN_TOOL} de novo: chame {CODING_STATUS_TOOL} \
             para dizer ao usuário se a tarefa foi enviada. Detalhe: {}",
            e.message
        ),
        (Err(e), true) => format!("Não foi possível preparar o plano: {}", e.message),
        (Err(e), false) => format!("Could not prepare the plan: {}", e.message),
    }
}

/// Parses the Codex handoff form `CODING_PLAN <project> | <title> | <prompt>`. The realtime
/// transport has no custom function tools, so the plan rides on a handoff the gateway
/// intercepts; it still only ever reaches [`SessionDispatch::plan`].
pub fn parse_plan_marker(text: &str) -> Option<(String, String, String)> {
    let rest = text.trim().strip_prefix("CODING_PLAN")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let mut parts = rest.splitn(3, '|');
    let project = parts.next()?.trim().to_string();
    let title = parts.next()?.trim().to_string();
    let prompt = parts.next()?.trim().to_string();
    if project.is_empty() || title.is_empty() || prompt.is_empty() {
        return None;
    }
    Some((project, title, prompt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_folds_case_accents_and_punctuation() {
        assert_eq!(
            normalize_phrase("  Pôr-do-SOL, às 18h!  "),
            "por do sol as 18h"
        );
        assert_eq!(normalize_phrase("Ça va? Où d'ici…"), "ca va ou dici");
        assert_eq!(normalize_phrase("Straße Œuvre"), "strasse oeuvre");
        assert_eq!(normalize_phrase("a\t\n b   c"), "a b c");
        assert_eq!(normalize_phrase("¿¡?!"), "");
    }

    #[test]
    fn hash_is_stable_and_ignores_surface_differences() {
        let a = phrase_sha256_hex("Abóbora, voadora!");
        assert_eq!(a, phrase_sha256_hex("  abobora voadora "));
        assert_eq!(a.len(), 64);
        assert_ne!(a, phrase_sha256_hex("abobora voadoras"));
        // Known vector: sha256("abc").
        assert_eq!(
            phrase_sha256_hex("ABC"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn windows_find_the_phrase_inside_natural_speech() {
        let digest = from_hex32(&phrase_sha256_hex("lua azul de cobre")).unwrap();
        assert!(contains_magic_phrase("Lua azul de cobre", &digest));
        assert!(contains_magic_phrase(
            "ok, pode mandar... Lua, azul de cobre! obrigado",
            &digest
        ));
        assert!(!contains_magic_phrase("lua azul de", &digest));
        assert!(!contains_magic_phrase("lua azul de bronze", &digest));
        assert!(!contains_magic_phrase("", &digest));
        // A phrase longer than the largest window can never match.
        let long = from_hex32(&phrase_sha256_hex("um dois tres quatro cinco seis sete")).unwrap();
        assert!(!contains_magic_phrase(
            "um dois tres quatro cinco seis sete",
            &long
        ));
    }

    #[test]
    fn signature_is_hmac_sha256() {
        // RFC 4231 test case 2.
        assert_eq!(
            sign_body(b"Jefe", b"what do ya want for nothing?"),
            "sha256=5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn plan_marker_parses_three_fields_and_keeps_pipes_in_the_prompt() {
        assert_eq!(
            parse_plan_marker("CODING_PLAN api | Fix login | do a | b"),
            Some(("api".into(), "Fix login".into(), "do a | b".into()))
        );
        assert_eq!(parse_plan_marker("CODING_PLAN api | only title"), None);
        assert_eq!(parse_plan_marker("please CODING_PLAN a | b | c"), None);
    }

    fn test_registry() -> (CodingDispatchRegistry, TokenPrincipal) {
        let cfg = CodingDispatchConfig {
            enabled: true,
            webhook_url: Some("https://hook.example.invalid/coding".into()),
            hmac_secret: crate::config::SecretBytes(b"test-secret-0123456789".to_vec()),
            magic_phrase_sha256: Some(phrase_sha256_hex("lua azul de cobre")),
            allowed_projects: vec!["api".into()],
            allowed_subjects: vec!["alice".into()],
            approval_ttl_secs: 300,
            ..CodingDispatchConfig::default()
        };
        let principal = TokenPrincipal {
            client_id: "web:alice".into(),
            subject: "alice".into(),
            display_name: None,
            token: String::new(),
            channel: "voice-web".into(),
            agent: "assistant".into(),
            scopes: Default::default(),
            allowed_context_sources: vec![],
            allowed_notify_subjects: vec![],
        };
        (CodingDispatchRegistry::new(&cfg), principal)
    }

    #[test]
    fn end_user_turn_separates_adjacent_utterances() {
        let (reg, principal) = test_registry();
        let _gen = reg.begin("sess_1", &principal).expect("dispatch enabled");
        let dispatch = reg.get("sess_1").expect("dispatch present");
        {
            let mut st = dispatch.state.lock().expect("state");
            st.pending = Some(Pending {
                dispatch_id: "disp_1".into(),
                project: "api".into(),
                title: "Fix".into(),
                prompt: "Do it".into(),
                ttl_secs: 300,
                expires_at: Instant::now() + Duration::from_secs(300),
            });
        }
        assert!(matches!(dispatch.check_user("ok"), HearCheck::Nothing));
        dispatch.end_user_turn();
        assert!(matches!(
            dispatch.check_user("lua azul de cobre"),
            HearCheck::Approved(_)
        ));
    }

    #[test]
    fn spaceless_word_fragments_and_sub_word_fragments_both_approve() {
        let (reg, principal) = test_registry();
        let pending = || Pending {
            dispatch_id: "disp_1".into(),
            project: "api".into(),
            title: "Fix".into(),
            prompt: "Do it".into(),
            ttl_secs: 300,
            expires_at: Instant::now() + Duration::from_secs(300),
        };
        reg.begin("sess_1", &principal).expect("dispatch enabled");
        let dispatch = reg.get("sess_1").expect("dispatch present");

        dispatch.state.lock().unwrap().pending = Some(pending());
        for word in ["Lua", "azul", "de"] {
            assert!(matches!(dispatch.check_user(word), HearCheck::Nothing));
        }
        assert!(matches!(
            dispatch.check_user("cobre."),
            HearCheck::Approved(_)
        ));

        dispatch.state.lock().unwrap().pending = Some(pending());
        for piece in [" lu", "a az", "ul de co"] {
            assert!(matches!(dispatch.check_user(piece), HearCheck::Nothing));
        }
        assert!(matches!(dispatch.check_user("bre"), HearCheck::Approved(_)));
    }

    #[test]
    fn codex_addendum_asks_for_status_by_marker_not_by_tool() {
        let projects = vec!["api".to_string()];
        let codex = prompt_addendum("pt-BR", &projects, true);
        assert!(codex.contains(&format!("`{CODING_STATUS_MARKER}`")));
        assert!(!codex.contains(&format!("chame a ferramenta {CODING_STATUS_TOOL}")));
        let gemini = prompt_addendum("en", &projects, false);
        assert!(gemini.contains(&format!("call the {CODING_STATUS_TOOL} tool")));
    }

    #[test]
    fn stale_generation_end_preserves_newer_dispatch_slot() {
        let (reg, principal) = test_registry();
        let gen1 = reg.begin("sess_1", &principal).expect("gen1");
        let gen2 = reg.begin("sess_1", &principal).expect("gen2");
        assert!(gen2 > gen1);

        reg.end("sess_1", gen1);
        assert!(reg.get("sess_1").is_some());

        reg.end("sess_1", gen2);
        assert!(reg.get("sess_1").is_none());
    }
}
