//! Human confirmation registry for serious backend agent actions.
//!
//! When a backend adapter pauses on an approval request, the turn returns early with the question
//! while a background task keeps the backend stream alive, enforces the confirmation TTL, updates
//! session state when the run completes, and delivers live WebSocket events for the PWA.
//!
//! Decisions come strictly from the user's own words (voice transcript or text message) or an
//! explicit cookie-authenticated button tap — never from the voice model's tool arguments.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};
use tokio::time::Instant as TokioInstant;
use tokio_util::sync::CancellationToken;

use crate::adapters::{
    AdapterError, AgentAdapter, ConfirmRequest, TurnEvent, TurnRequest, TurnResult,
};
use crate::policy::Sensitivity;
use crate::server::{GatewayState, TurnGuard};
use crate::store::TurnInsert;
use crate::voice::LiveServerEvent;
use crate::voice::coding_dispatch::{
    contains_magic_phrase, normalize_phrase, words_around_magic_phrase,
};
use crate::voice::delegation::{
    DelegationOutcome, is_portuguese, plain_for_voice, strip_leading_address,
};
use crate::voice::documents::TurnDocuments;

pub const CONFIRM_TTL_SECS: u64 = 120;
pub const CONFIRM_TTL: Duration = Duration::from_secs(CONFIRM_TTL_SECS);
/// Partial user transcripts in voice calls only decide once unchanged for this long while a
/// follow-up delegation is waiting, because "pode" may still become "não pode".
pub const PARTIAL_STABLE_WAIT: Duration = Duration::from_millis(600);
/// How long a follow-up voice delegation waits for user speech if none has arrived yet.
pub const VOICE_SPEECH_WAIT: Duration = Duration::from_millis(2500);
/// Short grace window after a voice-resolved run finishes before emitting `confirm.done`, giving
/// an immediately following delegation a chance to collect the result for speech playback.
pub const VOICE_DONE_GRACE: Duration = Duration::from_millis(2000);

const MAX_RESOLVED_HISTORY: usize = 32;
const MAX_IDLE_SESSIONS: usize = 256;
const STRONG_HEARD_TAIL_CHARS: usize = 600;

/// Result of routing a voice utterance/fragment through `ConfirmRegistry` before coding dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechConfirmCheck {
    /// No strong confirmation is waiting & asked; caller may route speech to coding dispatch.
    NotStrong,
    /// A strong confirmation is waiting & asked; it owns the spoken phrase for this turn.
    StrongPending,
    /// The spoken phrase approved the strong confirmation; keep the utterance out of transcripts
    /// and coding dispatch.
    StrongApproved,
}

/// Injectable timing knobs so tests can verify expiry and waits without real sleeps.
#[derive(Debug, Clone, Copy)]
pub struct ConfirmTiming {
    pub ttl: Duration,
    pub partial_stable: Duration,
    pub speech_wait: Duration,
    pub voice_done_grace: Duration,
}

impl Default for ConfirmTiming {
    fn default() -> Self {
        Self {
            ttl: CONFIRM_TTL,
            partial_stable: PARTIAL_STABLE_WAIT,
            speech_wait: VOICE_SPEECH_WAIT,
            voice_done_grace: VOICE_DONE_GRACE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolveBy {
    Voice,
    Tap,
    Timeout,
    Superseded,
}

impl ResolveBy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Voice => "voice",
            Self::Tap => "tap",
            Self::Timeout => "timeout",
            Self::Superseded => "superseded",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapError {
    NotFound,
    AlreadyDecided,
}

/// Parses a user's natural-language reply to a confirmation question.
///
/// Refusal always wins over yes. A yes must consist exclusively of allowed words (lead-ins stripped
/// from the front only). After an explicit yes ("sim", "confirmo", ...), words occurring in the
/// pending `description` plus generic object words are also allowed so replies like
/// "sim, pode apagar o evento da Alice" work when `description` names Alice, while caveats,
/// delays, or unrelated continuations never approve.
pub fn parse_answer(text: &str, description: &str) -> Option<bool> {
    const REFUSAL_WORDS: &[&str] = &[
        "nao",
        "cancela",
        "cancelar",
        "negativo",
        "pare",
        "espera",
        "esperar",
        "nem",
        "nunca",
        "jamais",
        "esquece",
        "esqueca",
        "desisto",
        "desisti",
        "desiste",
        "aborta",
        "abortar",
        "pera",
        "perai",
        "calma",
        "segura",
        "aguarda",
        "aguarde",
        "recuso",
        "nego",
        "no",
        "cancel",
        "stop",
        "dont",
        "not",
        "wait",
        "never",
        "nevermind",
        "nope",
        "nah",
        "abort",
        "deny",
        "reject",
    ];
    const REFUSAL_PHRASES: &[&[&str]] = &[
        &["deixa", "pra", "la"],
        &["deixa", "quieto"],
        &["de", "jeito", "nenhum"],
        &["de", "forma", "alguma"],
        &["de", "maneira", "nenhuma"],
        &["para", "tudo"],
        &["para", "com", "isso"],
        &["para", "ai"],
        &["mudei", "de", "ideia"],
        &["hold", "on"],
        &["never", "mind"],
        &["do", "not"],
        &["changed", "my", "mind"],
    ];
    const AMBIGUOUS_WORDS: &[&str] = &[
        "que",
        "qual",
        "quem",
        "como",
        "quando",
        "onde",
        "mas",
        "se",
        "porem",
        "todavia",
        "contudo",
        "entretanto",
        "menos",
        "exceto",
        "but",
        "if",
        "what",
        "which",
        "who",
        "how",
        "when",
        "where",
        "why",
        "except",
        "unless",
    ];
    const EXPLICIT_YES: &[&str] = &[
        "sim",
        "confirmo",
        "confirmado",
        "autorizo",
        "autorizado",
        "yes",
    ];
    const GO_AHEAD: &[&str] = &[
        "pode", "claro", "manda", "confirm", "sure", "beleza", "fechou", "yeah", "yep", "approve",
    ];
    const GO_AHEAD_FILLERS: &[&str] = &[
        "isso",
        "mesmo",
        "go",
        "ahead",
        "it",
        "please",
        "por",
        "favor",
        "com",
        "certeza",
        "agora",
        "ir",
        "em",
        "frente",
        "seguir",
        "fazer",
        "apagar",
        "excluir",
        "deletar",
        "enviar",
        "mandar",
        "compartilhar",
        "abrir",
        "send",
        "delete",
        "open",
        "share",
        "do",
    ];
    const OBJECT_WORDS: &[&str] = &[
        "o",
        "a",
        "os",
        "as",
        "esse",
        "essa",
        "isso",
        "ele",
        "ela",
        "evento",
        "compromisso",
        "arquivo",
        "mensagem",
        "email",
        "da",
        "do",
        "de",
        "para",
        "pra",
        "na",
        "nos",
        "nas",
        "it",
        "the",
        "this",
        "that",
        "event",
        "file",
        "message",
        "to",
        "for",
        "him",
        "her",
        "them",
    ];
    const EXACT_YES_PHRASES: &[&[&str]] = &[
        &["isso", "mesmo"],
        &["isso", "ai"],
        &["com", "certeza"],
        &["pode", "ser"],
        &["manda", "ver"],
        &["vai", "la"],
        &["vai", "em", "frente"],
        &["go", "ahead"],
    ];
    const LEAD_INS: &[&str] = &["emily", "ah", "ok", "okay", "ta", "entao", "bom", "certo"];
    const SOFT_LEAD_INS: &[&str] = &["emily", "ah", "entao"];
    const TRAILING_POLITE: &[&[&str]] = &[
        &["por", "favor"],
        &["please"],
        &["agora"],
        &["sim"],
        &["yes"],
    ];

    let normalized = normalize_phrase(text);
    let words: Vec<&str> = normalized.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    if words.as_slice() == ["para"]
        || words.iter().any(|w| REFUSAL_WORDS.contains(w))
        || REFUSAL_PHRASES
            .iter()
            .any(|phrase| contains_phrase(&words, phrase))
    {
        return Some(false);
    }

    if text.contains('?')
        || words.len() > 8
        || words.iter().any(|w| AMBIGUOUS_WORDS.contains(w))
        || contains_phrase(&words, &["ta", "claro"])
    {
        return None;
    }

    // Check "tá bom" before LEAD_INS stripping removes "ta" and "bom".
    let soft = strip_leading(&words, SOFT_LEAD_INS);
    if matches_phrase_with_tail(soft, &["ta", "bom"], TRAILING_POLITE) {
        return Some(true);
    }
    if strip_leading(&words, &["emily"]) == ["isso"] {
        return Some(true);
    }

    let rest = strip_leading(&words, LEAD_INS);
    let first = *rest.first()?;
    if EXACT_YES_PHRASES
        .iter()
        .any(|phrase| matches_phrase_with_tail(rest, phrase, TRAILING_POLITE))
    {
        return Some(true);
    }

    if EXPLICIT_YES.contains(&first) {
        let desc_norm = normalize_phrase(description);
        let desc_words: Vec<&str> = desc_norm.split_whitespace().collect();
        let all_allowed = rest[1..].iter().all(|w| {
            EXPLICIT_YES.contains(w)
                || GO_AHEAD.contains(w)
                || GO_AHEAD_FILLERS.contains(w)
                || OBJECT_WORDS.contains(w)
                || desc_words.contains(w)
        });
        return all_allowed.then_some(true);
    }

    let only_go_ahead = rest
        .iter()
        .all(|w| GO_AHEAD.contains(w) || GO_AHEAD_FILLERS.contains(w) || EXPLICIT_YES.contains(w));
    let has_go_ahead = rest.iter().any(|w| GO_AHEAD.contains(w));
    (only_go_ahead && has_go_ahead).then_some(true)
}

/// Whether the answer to a strong confirmation refuses it, ignoring words that belong to the phrase.
fn refuses_strong(text: &str, description: &str, digest: Option<&[u8; 32]>) -> bool {
    let around = digest.and_then(|d| words_around_magic_phrase(text, d));
    parse_answer(around.as_deref().unwrap_or(text), description) == Some(false)
}

fn strip_leading<'a>(words: &'a [&'a str], lead_ins: &[&str]) -> &'a [&'a str] {
    let skip = words.iter().take_while(|w| lead_ins.contains(w)).count();
    &words[skip..]
}

fn matches_phrase_with_tail(words: &[&str], phrase: &[&str], tails: &[&[&str]]) -> bool {
    let Some(mut rest) = words.strip_prefix(phrase) else {
        return false;
    };
    while !rest.is_empty() {
        let Some(next) = tails.iter().find_map(|t| rest.strip_prefix(*t)) else {
            return false;
        };
        rest = next;
    }
    true
}

fn contains_phrase(words: &[&str], phrase: &[&str]) -> bool {
    !phrase.is_empty() && words.windows(phrase.len()).any(|w| w == phrase)
}

pub fn text_question(description: &str, language: &str) -> String {
    if is_portuguese(language) {
        format!("Preciso da sua confirmação: {description}. Responda sim ou não.")
    } else {
        format!("I need your confirmation: {description}. Reply yes or no.")
    }
}

pub fn cancelled_text(language: &str) -> String {
    if is_portuguese(language) {
        "Cancelado, nada foi feito.".into()
    } else {
        "Cancelled, nothing was done.".into()
    }
}

#[derive(Clone)]
pub struct VoiceReplyFormat {
    pub language: String,
    pub max_chars: usize,
    pub speaker_label: String,
}

pub struct TurnMeta {
    pub turn_id: String,
    pub session_id: String,
    pub subject: String,
    pub channel: String,
    pub user_text: String,
    pub sensitivity: Sensitivity,
    pub started: Instant,
    pub caller_is_web: bool,
    pub voice_documents: Option<TurnDocuments>,
    pub voice_format: Option<VoiceReplyFormat>,
}

#[derive(Debug, Clone)]
pub struct CompletedTurn {
    pub turn_id: String,
    pub sensitivity: Sensitivity,
    pub result: TurnResult,
    pub duration_ms: u64,
}

pub enum StartTurnOutcome {
    Finished(Result<CompletedTurn, AdapterError>),
    NeedsConfirmation {
        id: String,
        description: String,
        strong: bool,
    },
}

pub enum VoicePendingAction {
    ProceedNewTurn,
    Outcome(DelegationOutcome),
}

pub enum TextTurnResult {
    Completed(CompletedTurn),
    NeedsConfirmation {
        id: String,
        description: String,
        strong: bool,
    },
    Error(AdapterError),
}

pub enum TextPendingAction {
    ProceedNewTurn,
    Handled(TextTurnResult),
}

struct PendingApproval {
    id: String,
    description: String,
    strong: bool,
    reply: Option<tokio::sync::oneshot::Sender<bool>>,
    expires_at: TokioInstant,
    /// The voice model was handed the question; anything it said before is about something else.
    question_sent: bool,
    /// Only user speech heard after the assistant asked counts toward voice confirmation.
    asked: bool,
    /// Finalized user utterance spoken after `asked` that was neither yes nor no.
    undecided_final: Option<String>,
    /// Latest non-empty partial user transcript spoken after `asked`.
    partial_text: Option<String>,
    partial_updated_at: Option<TokioInstant>,
    /// Raw and space-joined tails for matching a split confirmation phrase on strong approvals.
    heard: String,
    heard_spaced: String,
    /// Set when the user answered a strong confirmation with a plain yes ("sim") so the next
    /// voice delegation explains that the phrase or a tap is required.
    plain_yes_seen: bool,
}

impl PendingApproval {
    fn new(req: ConfirmRequest, ttl: Duration) -> Self {
        Self {
            id: req.id,
            description: req.description,
            strong: req.strong,
            reply: Some(req.reply),
            expires_at: TokioInstant::now() + ttl,
            question_sent: false,
            asked: false,
            undecided_final: None,
            partial_text: None,
            partial_updated_at: None,
            heard: String::new(),
            heard_spaced: String::new(),
            plain_yes_seen: false,
        }
    }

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

    fn end_user_turn(&mut self) {
        if !self.heard.is_empty() && !self.heard.ends_with(' ') {
            self.heard.push(' ');
        }
    }

    fn send_decision(&mut self, approved: bool) {
        if let Some(tx) = self.reply.take() {
            let _ = tx.send(approved);
        }
    }
}

fn keep_tail(text: &mut String) {
    let excess = text.chars().count().saturating_sub(STRONG_HEARD_TAIL_CHARS);
    if excess > 0 {
        *text = text.chars().skip(excess).collect();
    }
}

enum RunPhase {
    WaitingForUser(PendingApproval),
    Running {
        last_id: String,
        approved: bool,
        by: ResolveBy,
    },
    Finished {
        last_id: String,
        approved: bool,
        by: ResolveBy,
        outcome: Result<CompletedTurn, String>,
        collected: bool,
    },
}

struct RunState {
    phase: RunPhase,
    queued: VecDeque<ConfirmRequest>,
    collector_waiting: bool,
}

impl RunState {
    /// Transitions an expired pending approval to denied/timeout so late decisions cannot approve it.
    fn expire_if_due(&mut self) -> Option<String> {
        if let RunPhase::WaitingForUser(ref p) = self.phase
            && TokioInstant::now() >= p.expires_at
        {
            let prev = std::mem::replace(
                &mut self.phase,
                RunPhase::Running {
                    last_id: String::new(),
                    approved: false,
                    by: ResolveBy::Timeout,
                },
            );
            let id = if let RunPhase::WaitingForUser(mut pending) = prev {
                let id = pending.id.clone();
                pending.send_decision(false);
                self.phase = RunPhase::Running {
                    last_id: id.clone(),
                    approved: false,
                    by: ResolveBy::Timeout,
                };
                Some(id)
            } else {
                None
            };
            while let Some(queued) = self.queued.pop_front() {
                let _ = queued.reply.send(false);
            }
            id
        } else {
            None
        }
    }
}

struct ActiveRun {
    turn_id: String,
    sensitivity: Sensitivity,
    origin_is_web: bool,
    run_cancel: CancellationToken,
    state: Mutex<RunState>,
    notify: Notify,
}

impl ActiveRun {
    fn new(
        turn_id: String,
        sensitivity: Sensitivity,
        origin_is_web: bool,
        run_cancel: CancellationToken,
        first: PendingApproval,
    ) -> Self {
        Self {
            turn_id,
            sensitivity,
            origin_is_web,
            run_cancel,
            state: Mutex::new(RunState {
                phase: RunPhase::WaitingForUser(first),
                queued: VecDeque::new(),
                collector_waiting: false,
            }),
            notify: Notify::new(),
        }
    }
}

/// Resets `collector_waiting` even if the waiting future is cancelled or dropped.
struct CollectorGuard<'a>(&'a ActiveRun);

impl<'a> CollectorGuard<'a> {
    fn acquire(run: &'a ActiveRun) -> Self {
        run.state.lock().expect("run state").collector_waiting = true;
        Self(run)
    }
}

impl Drop for CollectorGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut rs) = self.0.state.lock() {
            rs.collector_waiting = false;
        }
        self.0.notify.notify_waiters();
    }
}

#[derive(Default)]
struct SessionSlot {
    live: Option<(u64, mpsc::Sender<LiveServerEvent>)>,
    active: Option<Arc<ActiveRun>>,
    resolved_ids: VecDeque<String>,
}

impl SessionSlot {
    fn record_resolved(&mut self, id: String) {
        if self.resolved_ids.iter().any(|existing| existing == &id) {
            return;
        }
        if self.resolved_ids.len() >= MAX_RESOLVED_HISTORY {
            self.resolved_ids.pop_front();
        }
        self.resolved_ids.push_back(id);
    }

    fn is_empty(&self) -> bool {
        self.live.is_none() && self.active.is_none() && self.resolved_ids.is_empty()
    }
}

pub struct ConfirmRegistry {
    sessions: Mutex<HashMap<String, SessionSlot>>,
    timing: Mutex<ConfirmTiming>,
    phrase_digest: Mutex<Option<[u8; 32]>>,
    live_generation: AtomicU64,
}

impl Default for ConfirmRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfirmRegistry {
    pub fn new() -> Self {
        Self::with_phrase_digest(None)
    }

    pub fn with_phrase_digest(phrase_digest: Option<[u8; 32]>) -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            timing: Mutex::new(ConfirmTiming::default()),
            phrase_digest: Mutex::new(phrase_digest),
            live_generation: AtomicU64::new(0),
        }
    }

    pub fn phrase_digest(&self) -> Option<[u8; 32]> {
        *self.phrase_digest.lock().expect("confirm phrase")
    }

    pub fn has_phrase_configured(&self) -> bool {
        self.phrase_digest().is_some()
    }

    pub fn set_phrase_digest(&self, digest: Option<[u8; 32]>) {
        *self.phrase_digest.lock().expect("confirm phrase") = digest;
    }

    pub fn timing(&self) -> ConfirmTiming {
        *self.timing.lock().expect("confirm timing")
    }

    pub fn set_timing(&self, timing: ConfirmTiming) {
        *self.timing.lock().expect("confirm timing") = timing;
    }

    /// Attaches the live WebSocket event sink for a voice bridge. Returns a generation token so
    /// an older bridge's drop cannot tear down a newer reconnected bridge.
    pub fn begin_live(&self, session_id: &str, server_tx: mpsc::Sender<LiveServerEvent>) -> u64 {
        let generation = self.live_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let mut sessions = self.sessions.lock().expect("confirm sessions");
        let slot = sessions.entry(session_id.to_string()).or_default();
        slot.live = Some((generation, server_tx));
        generation
    }

    /// Detaches the voice bridge and denies and cancels any confirmation still waiting for user input.
    pub fn end_live(&self, session_id: &str, generation: u64) {
        let mut to_cancel: Option<Arc<ActiveRun>> = None;
        {
            let mut sessions = self.sessions.lock().expect("confirm sessions");
            let Some(slot) = sessions.get_mut(session_id) else {
                return;
            };
            if slot.live.as_ref().is_none_or(|(g, _)| *g != generation) {
                return;
            }
            slot.live = None;
            if let Some(run) = slot.active.clone() {
                let mut rs = run.state.lock().expect("run state");
                if matches!(rs.phase, RunPhase::WaitingForUser(_)) {
                    let prev = std::mem::replace(
                        &mut rs.phase,
                        RunPhase::Running {
                            last_id: String::new(),
                            approved: false,
                            by: ResolveBy::Timeout,
                        },
                    );
                    if let RunPhase::WaitingForUser(mut p) = prev {
                        let id = p.id.clone();
                        p.send_decision(false);
                        slot.record_resolved(id.clone());
                        rs.phase = RunPhase::Running {
                            last_id: id,
                            approved: false,
                            by: ResolveBy::Timeout,
                        };
                    }
                    while let Some(queued) = rs.queued.pop_front() {
                        let _ = queued.reply.send(false);
                    }
                    slot.active = None;
                    drop(rs);
                    to_cancel = Some(run);
                }
            }
            if slot.is_empty() {
                sessions.remove(session_id);
            }
        }
        if let Some(run) = to_cancel {
            // Cancel the backend stream so Hermes cannot emit follow-up approvals into a detached run.
            run.run_cancel.cancel();
            run.notify.notify_waiters();
        }
    }

    /// Cancels and denies any active confirmation run on `session_id` (an explicit interrupt) and
    /// returns its turn id, keeping the session's live channel and resolved-id history intact.
    pub fn cancel_session(&self, session_id: &str) -> Option<String> {
        let run = {
            let mut sessions = self.sessions.lock().expect("confirm sessions");
            sessions
                .get_mut(session_id)
                .and_then(|slot| slot.active.take())
        };
        let run = run?;
        self.deny_and_cancel_run(session_id, &run, ResolveBy::Superseded, true);
        Some(run.turn_id.clone())
    }

    /// Cancels any active confirmation and removes the closed session's slot so memory stays bounded.
    pub fn close_session(&self, session_id: &str) {
        let run = {
            let mut sessions = self.sessions.lock().expect("confirm sessions");
            sessions
                .remove(session_id)
                .and_then(|mut slot| slot.active.take())
        };
        if let Some(run) = run {
            self.deny_and_cancel_run(session_id, &run, ResolveBy::Superseded, false);
            let mut sessions = self.sessions.lock().expect("confirm sessions");
            sessions.remove(session_id);
        }
    }

    /// Turn id of the confirmation run still open on `session_id`.
    pub fn active_turn_id(&self, session_id: &str) -> Option<String> {
        self.get_active(session_id).map(|run| run.turn_id.clone())
    }

    pub fn cancel_all(&self) {
        let runs: Vec<(String, Arc<ActiveRun>)> = {
            let mut sessions = self.sessions.lock().expect("confirm sessions");
            sessions
                .iter_mut()
                .filter_map(|(sid, slot)| slot.active.take().map(|r| (sid.clone(), r)))
                .collect()
        };
        for (sid, run) in runs {
            self.deny_and_cancel_run(&sid, &run, ResolveBy::Superseded, false);
        }
    }

    /// True while a confirmation is waiting for the user or an approved/denied confirmation run
    /// is still active on `session_id` (used to protect it from barge-in and junk-filter skips).
    pub fn has_active(&self, session_id: &str) -> bool {
        let active = {
            let sessions = self.sessions.lock().expect("confirm sessions");
            sessions.get(session_id).and_then(|s| s.active.clone())
        };
        let Some(run) = active else {
            return false;
        };
        let rs = run.state.lock().expect("run state");
        match rs.phase {
            RunPhase::WaitingForUser(_) => true,
            RunPhase::Running { approved, by, .. } => approved || by == ResolveBy::Voice,
            RunPhase::Finished { collected, by, .. } => !collected && by == ResolveBy::Voice,
        }
    }

    /// Call once the voice model has been handed the question, before it can speak it.
    pub fn on_question_sent(&self, session_id: &str) {
        let Some(run) = self.get_active(session_id) else {
            return;
        };
        let mut rs = run.state.lock().expect("run state");
        if let RunPhase::WaitingForUser(ref mut p) = rs.phase {
            p.question_sent = true;
            p.asked = false;
            p.undecided_final = None;
            p.partial_text = None;
            p.partial_updated_at = None;
            p.clear_heard();
            p.plain_yes_seen = false;
        }
    }

    /// Opens the pending confirmation to the user's answer once the assistant speaks the question.
    /// If the user answered with something else and the assistant spoke again, the talk moved on:
    /// a later "sim" belongs to whatever it said last, so the question must be asked anew.
    pub fn on_assistant_transcript(&self, session_id: &str) {
        let Some(run) = self.get_active(session_id) else {
            return;
        };
        let mut rs = run.state.lock().expect("run state");
        if let RunPhase::WaitingForUser(ref mut p) = rs.phase
            && p.question_sent
        {
            let moved_on = p.undecided_final.is_some();
            p.question_sent = !moved_on;
            if p.asked == moved_on {
                p.asked = !moved_on;
                drop(rs);
                run.notify.notify_waiters();
            }
        }
    }

    /// Stores the latest partial user transcript; ordinary partials never decide on their own,
    /// while a strong confirmation may approve immediately once the full magic phrase is heard.
    pub fn on_user_partial(&self, session_id: &str, text: &str) -> SpeechConfirmCheck {
        self.on_user_partial_fragment(session_id, text, text)
    }

    /// Streams one raw user transcription fragment plus the accumulated partial utterance.
    /// Returns [`SpeechConfirmCheck::StrongPending`] or [`SpeechConfirmCheck::StrongApproved`]
    /// while a strong confirmation is waiting & asked so the phrase is never also handed to
    /// coding dispatch or stored in transcript buffers.
    pub fn on_user_partial_fragment(
        &self,
        session_id: &str,
        fragment: &str,
        full_partial: &str,
    ) -> SpeechConfirmCheck {
        let trimmed = full_partial.trim();
        if trimmed.is_empty() && fragment.is_empty() {
            return SpeechConfirmCheck::NotStrong;
        }
        let Some(run) = self.get_active(session_id) else {
            return SpeechConfirmCheck::NotStrong;
        };
        let digest = self.phrase_digest();
        let mut expired_id = None;
        let mut updated = false;
        let mut approved_id = None;
        let mut check = SpeechConfirmCheck::NotStrong;
        {
            let mut rs = run.state.lock().expect("run state");
            if let Some(id) = rs.expire_if_due() {
                expired_id = Some(id);
            } else if let RunPhase::WaitingForUser(ref mut p) = rs.phase
                && p.asked
            {
                if p.strong {
                    check = SpeechConfirmCheck::StrongPending;
                    let is_refusal = refuses_strong(trimmed, &p.description, digest.as_ref());
                    if !is_refusal && let Some(expected) = digest {
                        p.hear(fragment);
                        // Hash both buffers without short-circuiting to keep comparison time flat.
                        let raw = contains_magic_phrase(&p.heard, &expected);
                        let spaced = contains_magic_phrase(&p.heard_spaced, &expected);
                        if raw | spaced {
                            let prev = std::mem::replace(
                                &mut rs.phase,
                                RunPhase::Running {
                                    last_id: String::new(),
                                    approved: true,
                                    by: ResolveBy::Voice,
                                },
                            );
                            if let RunPhase::WaitingForUser(mut pending) = prev {
                                pending.clear_heard();
                                let id = pending.id.clone();
                                pending.send_decision(true);
                                rs.phase = RunPhase::Running {
                                    last_id: id.clone(),
                                    approved: true,
                                    by: ResolveBy::Voice,
                                };
                                approved_id = Some(id);
                                check = SpeechConfirmCheck::StrongApproved;
                            }
                        }
                    }
                }
                if approved_id.is_none()
                    && !trimmed.is_empty()
                    && let RunPhase::WaitingForUser(ref mut p) = rs.phase
                    && p.partial_text.as_deref() != Some(trimmed)
                {
                    p.partial_text = Some(trimmed.to_string());
                    p.partial_updated_at = Some(TokioInstant::now());
                    updated = true;
                }
            }
        }
        if let Some(id) = expired_id {
            self.finish_expired(session_id, &run, id);
            return SpeechConfirmCheck::NotStrong;
        }
        if let Some(id) = approved_id {
            self.record_resolved_id(session_id, id.clone());
            self.emit_resolved(session_id, &id, true, ResolveBy::Voice);
            run.notify.notify_waiters();
            return SpeechConfirmCheck::StrongApproved;
        }
        if updated {
            run.notify.notify_waiters();
        }
        check
    }

    /// Marks the end of a user turn so separate utterances cannot fuse in the strong phrase buffer.
    pub fn end_user_turn(&self, session_id: &str) {
        let Some(run) = self.get_active(session_id) else {
            return;
        };
        let mut rs = run.state.lock().expect("run state");
        if let RunPhase::WaitingForUser(ref mut p) = rs.phase
            && p.strong
        {
            p.end_user_turn();
        }
    }

    /// Whether a strong confirmation is currently waiting and asked (after checking expiry).
    pub fn is_strong_waiting(&self, session_id: &str) -> bool {
        let Some(run) = self.get_active(session_id) else {
            return false;
        };
        let rs = run.state.lock().expect("run state");
        matches!(
            rs.phase,
            RunPhase::WaitingForUser(ref p)
                if p.asked && p.strong && TokioInstant::now() < p.expires_at
        )
    }

    /// Checks a finalized user utterance against a waiting & asked strong confirmation's phrase
    /// before coding dispatch sees it. Does not mutate refusal/undecided state (handled in
    /// [`Self::on_user_final`]).
    pub fn check_strong_phrase(&self, session_id: &str, text: &str) -> SpeechConfirmCheck {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return SpeechConfirmCheck::NotStrong;
        }
        let Some(run) = self.get_active(session_id) else {
            return SpeechConfirmCheck::NotStrong;
        };
        let digest = self.phrase_digest();
        let mut expired_id = None;
        let mut approved_id = None;
        let mut check = SpeechConfirmCheck::NotStrong;
        {
            let mut rs = run.state.lock().expect("run state");
            if let Some(id) = rs.expire_if_due() {
                expired_id = Some(id);
            } else if let RunPhase::WaitingForUser(ref mut p) = rs.phase
                && p.asked
                && p.strong
            {
                check = SpeechConfirmCheck::StrongPending;
                let is_refusal = refuses_strong(trimmed, &p.description, digest.as_ref());
                if !is_refusal && let Some(expected) = digest {
                    p.end_user_turn();
                    p.hear(trimmed);
                    p.end_user_turn();
                    let raw = contains_magic_phrase(&p.heard, &expected);
                    let spaced = contains_magic_phrase(&p.heard_spaced, &expected);
                    if raw | spaced {
                        let prev = std::mem::replace(
                            &mut rs.phase,
                            RunPhase::Running {
                                last_id: String::new(),
                                approved: true,
                                by: ResolveBy::Voice,
                            },
                        );
                        if let RunPhase::WaitingForUser(mut pending) = prev {
                            pending.clear_heard();
                            let id = pending.id.clone();
                            pending.send_decision(true);
                            rs.phase = RunPhase::Running {
                                last_id: id.clone(),
                                approved: true,
                                by: ResolveBy::Voice,
                            };
                            approved_id = Some(id);
                            check = SpeechConfirmCheck::StrongApproved;
                        }
                    }
                }
            }
        }
        if let Some(id) = expired_id {
            self.finish_expired(session_id, &run, id);
            return SpeechConfirmCheck::NotStrong;
        }
        if let Some(id) = approved_id {
            self.record_resolved_id(session_id, id.clone());
            self.emit_resolved(session_id, &id, true, ResolveBy::Voice);
            run.notify.notify_waiters();
            return SpeechConfirmCheck::StrongApproved;
        }
        check
    }

    /// Handles a finalized user utterance in a voice call. Decides immediately on yes/no for
    /// ordinary confirmations, or on refusal / confirmation phrase for strong ones (a plain yes on
    /// a strong confirmation leaves it pending).
    pub fn on_user_final(&self, session_id: &str, text: &str) -> SpeechConfirmCheck {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return SpeechConfirmCheck::NotStrong;
        }
        let Some(run) = self.get_active(session_id) else {
            return SpeechConfirmCheck::NotStrong;
        };

        let digest = self.phrase_digest();
        let mut expired_id = None;
        let mut check = SpeechConfirmCheck::NotStrong;
        let resolved = {
            let mut rs = run.state.lock().expect("run state");
            if let Some(id) = rs.expire_if_due() {
                expired_id = Some(id);
                None
            } else {
                let RunPhase::WaitingForUser(ref mut p) = rs.phase else {
                    return SpeechConfirmCheck::NotStrong;
                };
                if !p.asked {
                    return SpeechConfirmCheck::NotStrong;
                }
                p.partial_text = None;
                p.partial_updated_at = None;
                let parsed = parse_answer(trimmed, &p.description);
                if p.strong {
                    check = SpeechConfirmCheck::StrongPending;
                    let refused = refuses_strong(trimmed, &p.description, digest.as_ref());
                    let phrase_hit = if refused {
                        false
                    } else if let Some(expected) = digest {
                        // Do not append to `p.heard` here: partials and `check_strong_phrase`
                        // already feed it, and appending the same utterance twice could create
                        // a false cross-boundary match (e.g. "b a" + "b a" matching "a b").
                        contains_magic_phrase(trimmed, &expected)
                    } else {
                        false
                    };

                    if phrase_hit {
                        check = SpeechConfirmCheck::StrongApproved;
                        let prev = std::mem::replace(
                            &mut rs.phase,
                            RunPhase::Running {
                                last_id: String::new(),
                                approved: true,
                                by: ResolveBy::Voice,
                            },
                        );
                        if let RunPhase::WaitingForUser(mut pending) = prev {
                            pending.clear_heard();
                            let id = pending.id.clone();
                            pending.send_decision(true);
                            rs.phase = RunPhase::Running {
                                last_id: id.clone(),
                                approved: true,
                                by: ResolveBy::Voice,
                            };
                            Some((id, true))
                        } else {
                            None
                        }
                    } else if refused {
                        let prev = std::mem::replace(
                            &mut rs.phase,
                            RunPhase::Running {
                                last_id: String::new(),
                                approved: false,
                                by: ResolveBy::Voice,
                            },
                        );
                        if let RunPhase::WaitingForUser(mut pending) = prev {
                            pending.clear_heard();
                            let id = pending.id.clone();
                            pending.send_decision(false);
                            rs.phase = RunPhase::Running {
                                last_id: id.clone(),
                                approved: false,
                                by: ResolveBy::Voice,
                            };
                            Some((id, false))
                        } else {
                            None
                        }
                    } else if parsed == Some(true) {
                        // Plain yes is not enough for a strong action: keep waiting without
                        // marking `undecided_final` so the next delegation re-asks instead of
                        // superseding.
                        p.undecided_final = None;
                        p.plain_yes_seen = true;
                        None
                    } else {
                        p.plain_yes_seen = false;
                        p.undecided_final = Some(trimmed.to_string());
                        None
                    }
                } else {
                    match parsed {
                        Some(approved) => {
                            let prev = std::mem::replace(
                                &mut rs.phase,
                                RunPhase::Running {
                                    last_id: String::new(),
                                    approved,
                                    by: ResolveBy::Voice,
                                },
                            );
                            if let RunPhase::WaitingForUser(mut pending) = prev {
                                let id = pending.id.clone();
                                pending.send_decision(approved);
                                rs.phase = RunPhase::Running {
                                    last_id: id.clone(),
                                    approved,
                                    by: ResolveBy::Voice,
                                };
                                Some((id, approved))
                            } else {
                                None
                            }
                        }
                        None => {
                            p.undecided_final = Some(trimmed.to_string());
                            None
                        }
                    }
                }
            }
        };

        if let Some(id) = expired_id {
            self.finish_expired(session_id, &run, id);
            return SpeechConfirmCheck::NotStrong;
        }
        if let Some((id, approved)) = resolved {
            self.record_resolved_id(session_id, id.clone());
            self.emit_resolved(session_id, &id, approved, ResolveBy::Voice);
        }
        run.notify.notify_waiters();
        check
    }

    /// Resolves a pending confirmation from `POST /v1/sessions/{session_id}/confirmations/{id}`.
    pub fn resolve_by_tap(
        &self,
        session_id: &str,
        id: &str,
        approve: bool,
    ) -> Result<(), TapError> {
        let (run, already_decided) = {
            let sessions = self.sessions.lock().expect("confirm sessions");
            let Some(slot) = sessions.get(session_id) else {
                return Err(TapError::NotFound);
            };
            let seen = slot.resolved_ids.iter().any(|r| r == id);
            (slot.active.clone(), seen)
        };

        if let Some(ref run) = run {
            let mut expired_id = None;
            let matched = {
                let mut rs = run.state.lock().expect("run state");
                if let Some(exp) = rs.expire_if_due() {
                    expired_id = Some(exp);
                    false
                } else if let RunPhase::WaitingForUser(ref p) = rs.phase
                    && p.id == id
                {
                    let prev = std::mem::replace(
                        &mut rs.phase,
                        RunPhase::Running {
                            last_id: id.to_string(),
                            approved: approve,
                            by: ResolveBy::Tap,
                        },
                    );
                    if let RunPhase::WaitingForUser(mut pending) = prev {
                        pending.send_decision(approve);
                    }
                    true
                } else {
                    false
                }
            };
            if let Some(exp) = expired_id {
                self.finish_expired(session_id, run, exp.clone());
                if exp == id {
                    return Err(TapError::AlreadyDecided);
                }
            }
            if matched {
                self.record_resolved_id(session_id, id.to_string());
                self.emit_resolved(session_id, id, approve, ResolveBy::Tap);
                run.notify.notify_waiters();
                return Ok(());
            }
        }

        if already_decided {
            Err(TapError::AlreadyDecided)
        } else {
            Err(TapError::NotFound)
        }
    }

    fn has_live(&self, session_id: &str) -> bool {
        let sessions = self.sessions.lock().expect("confirm sessions");
        sessions.get(session_id).is_some_and(|s| s.live.is_some())
    }

    fn finish_expired(&self, session_id: &str, run: &Arc<ActiveRun>, id: String) {
        self.record_resolved_id(session_id, id.clone());
        self.emit_resolved(session_id, &id, false, ResolveBy::Timeout);
        self.clear_active_if_same(session_id, run);
        run.notify.notify_waiters();
    }

    fn get_active(&self, session_id: &str) -> Option<Arc<ActiveRun>> {
        let sessions = self.sessions.lock().expect("confirm sessions");
        sessions.get(session_id).and_then(|s| s.active.clone())
    }

    fn set_active(&self, session_id: &str, run: Arc<ActiveRun>) {
        let mut sessions = self.sessions.lock().expect("confirm sessions");
        prune_idle_sessions(&mut sessions);
        let slot = sessions.entry(session_id.to_string()).or_default();
        slot.active = Some(run);
    }

    fn clear_active_if_same(&self, session_id: &str, run: &Arc<ActiveRun>) {
        let mut sessions = self.sessions.lock().expect("confirm sessions");
        if let Some(slot) = sessions.get_mut(session_id) {
            if slot.active.as_ref().is_some_and(|a| Arc::ptr_eq(a, run)) {
                slot.active = None;
            }
            if slot.is_empty() {
                sessions.remove(session_id);
            }
        }
    }

    fn record_resolved_id(&self, session_id: &str, id: String) {
        let mut sessions = self.sessions.lock().expect("confirm sessions");
        prune_idle_sessions(&mut sessions);
        sessions
            .entry(session_id.to_string())
            .or_default()
            .record_resolved(id);
    }

    fn emit_live(&self, session_id: &str, payload: Value) {
        let tx = {
            let sessions = self.sessions.lock().expect("confirm sessions");
            sessions
                .get(session_id)
                .and_then(|s| s.live.as_ref().map(|(_, tx)| tx.clone()))
        };
        let Some(tx) = tx else {
            return;
        };
        if let Err(mpsc::error::TrySendError::Full(ev)) =
            tx.try_send(LiveServerEvent::Meta(payload))
        {
            tokio::spawn(async move {
                let _ = tx.send(ev).await;
            });
        }
    }

    fn emit_request(
        &self,
        session_id: &str,
        id: &str,
        description: &str,
        strong: bool,
        ttl: Duration,
    ) {
        self.emit_live(
            session_id,
            json!({
                "type": "confirm.request",
                "id": id,
                "text": description,
                "strong": strong,
                "expires_in_secs": ttl.as_secs().max(1),
            }),
        );
    }

    fn emit_resolved(&self, session_id: &str, id: &str, approved: bool, by: ResolveBy) {
        self.emit_live(
            session_id,
            json!({
                "type": "confirm.resolved",
                "id": id,
                "approved": approved,
                "by": by.as_str(),
            }),
        );
    }

    fn emit_done(&self, session_id: &str, id: &str, text: &str) {
        self.emit_live(
            session_id,
            json!({
                "type": "confirm.done",
                "id": id,
                "text": text,
            }),
        );
    }

    fn deny_and_cancel_run(
        &self,
        session_id: &str,
        run: &Arc<ActiveRun>,
        by: ResolveBy,
        emit_event: bool,
    ) {
        let denied_id = {
            let mut rs = run.state.lock().expect("run state");
            let id = if matches!(rs.phase, RunPhase::WaitingForUser(_)) {
                let prev = std::mem::replace(
                    &mut rs.phase,
                    RunPhase::Running {
                        last_id: String::new(),
                        approved: false,
                        by,
                    },
                );
                if let RunPhase::WaitingForUser(mut p) = prev {
                    let id = p.id.clone();
                    p.send_decision(false);
                    rs.phase = RunPhase::Running {
                        last_id: id.clone(),
                        approved: false,
                        by,
                    };
                    Some(id)
                } else {
                    None
                }
            } else {
                None
            };
            while let Some(queued) = rs.queued.pop_front() {
                let _ = queued.reply.send(false);
            }
            id
        };
        if let Some(id) = denied_id {
            self.record_resolved_id(session_id, id.clone());
            if emit_event {
                self.emit_resolved(session_id, &id, false, by);
            }
        }
        run.run_cancel.cancel();
        self.clear_active_if_same(session_id, run);
        run.notify.notify_waiters();
    }

    /// Runs an adapter turn; if it raises a confirmation, detaches the stream into a background
    /// coordinator, releases the session's turn lock, and returns early with `NeedsConfirmation`.
    #[allow(clippy::too_many_arguments)]
    pub async fn start_turn(
        &self,
        state: Arc<GatewayState>,
        adapter: Arc<dyn AgentAdapter>,
        mut request: TurnRequest,
        run_cancel: CancellationToken,
        caller_cancel: CancellationToken,
        events_tx: Option<mpsc::Sender<TurnEvent>>,
        meta: TurnMeta,
    ) -> StartTurnOutcome {
        // Release `active_turns` even if the caller's future is dropped mid-select.
        let mut turn_guard = TurnGuard::new(
            Arc::clone(&state),
            meta.session_id.clone(),
            meta.turn_id.clone(),
        );
        // Before any confirmation arrives, barge-in / client disconnect cancels the run as usual.
        if caller_cancel.is_cancelled() {
            run_cancel.cancel();
        }
        let link_caller = caller_cancel.clone();
        let link_run = run_cancel.clone();
        let cancel_link = tokio::spawn(async move {
            link_caller.cancelled().await;
            link_run.cancel();
        });

        let (confirm_tx, mut confirm_rx) = mpsc::channel::<ConfirmRequest>(16);
        request.confirm = Some(confirm_tx);
        let run_cancel_inner = run_cancel.clone();
        let mut run_handle =
            tokio::spawn(
                async move { adapter.run_turn(request, run_cancel_inner, events_tx).await },
            );

        let first_req = tokio::select! {
            join_res = &mut run_handle => {
                cancel_link.abort();
                turn_guard.release();
                let res = flatten_join(join_res);
                return StartTurnOutcome::Finished(finalize_turn(&state, &meta, res));
            }
            maybe_req = confirm_rx.recv() => {
                match maybe_req {
                    Some(req) => req,
                    None => {
                        // Adapter dropped confirm_tx without asking for confirmation.
                        let join_res = run_handle.await;
                        cancel_link.abort();
                        turn_guard.release();
                        let res = flatten_join(join_res);
                        return StartTurnOutcome::Finished(finalize_turn(&state, &meta, res));
                    }
                }
            }
        };

        // Once confirmation is active, barge-in / toolCallCancellation must not cancel this run,
        // and the turn lock must be released so follow-up answers do not fail with Busy.
        // Register the active confirmation before releasing `active_turns` so no concurrent turn
        // can sneak into the gap and overwrite `slot.active`.
        cancel_link.abort();

        let ttl = self.timing().ttl;
        let id = first_req.id.clone();
        let description = first_req.description.clone();
        let strong = first_req.strong;
        let origin_is_web = meta.caller_is_web || self.has_live(&meta.session_id);
        let run = Arc::new(ActiveRun::new(
            meta.turn_id.clone(),
            meta.sensitivity,
            origin_is_web,
            run_cancel,
            PendingApproval::new(first_req, ttl),
        ));
        self.set_active(&meta.session_id, Arc::clone(&run));
        turn_guard.release();
        self.emit_request(&meta.session_id, &id, &description, strong, ttl);

        tokio::spawn(run_coordinator(state, run, run_handle, confirm_rx, meta));

        StartTurnOutcome::NeedsConfirmation {
            id,
            description,
            strong,
        }
    }

    /// Checks whether `session_id` has an active confirmation before a voice delegation runs.
    pub async fn handle_voice_pending(
        &self,
        state: &Arc<GatewayState>,
        session_id: &str,
        language: &str,
        speaker_label: &str,
        cancel: CancellationToken,
    ) -> VoicePendingAction {
        let Some(run) = self.get_active(session_id) else {
            return VoicePendingAction::ProceedNewTurn;
        };
        let timing = self.timing();
        let speech_wait_deadline = TokioInstant::now() + timing.speech_wait;

        loop {
            let notified = run.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            enum Step {
                Supersede,
                ProceedNewTurn,
                WaitForTapFinish,
                WaitUntil(TokioInstant),
                WaitingPrompt {
                    description: String,
                    strong: bool,
                    plain_yes_rejected: bool,
                },
                Collect,
                Continue,
            }

            let mut resolved_event: Option<(String, bool)> = None;
            let mut expired_id: Option<String> = None;
            let step = {
                let mut rs = run.state.lock().expect("run state");
                if let Some(id) = rs.expire_if_due() {
                    expired_id = Some(id);
                    Step::Continue
                } else {
                    match &mut rs.phase {
                        RunPhase::WaitingForUser(p) => {
                            if !p.question_sent {
                                // Never handed to the model yet (e.g. a newly promoted queued
                                // approval): ask right away without burning `speech_wait`.
                                Step::WaitingPrompt {
                                    description: p.description.clone(),
                                    strong: p.strong,
                                    plain_yes_rejected: false,
                                }
                            } else if p.strong && p.plain_yes_seen {
                                p.plain_yes_seen = false;
                                Step::WaitingPrompt {
                                    description: p.description.clone(),
                                    strong: true,
                                    plain_yes_rejected: true,
                                }
                            } else if p.undecided_final.is_some() {
                                Step::Supersede
                            } else if let (Some(partial), Some(updated_at)) =
                                (p.partial_text.clone(), p.partial_updated_at)
                            {
                                let stable_at = updated_at + timing.partial_stable;
                                if TokioInstant::now() >= stable_at {
                                    match parse_answer(&partial, &p.description) {
                                        Some(true) if p.strong => {
                                            p.partial_text = None;
                                            p.partial_updated_at = None;
                                            p.plain_yes_seen = false;
                                            Step::WaitingPrompt {
                                                description: p.description.clone(),
                                                strong: true,
                                                plain_yes_rejected: true,
                                            }
                                        }
                                        Some(approved) => {
                                            let prev = std::mem::replace(
                                                &mut rs.phase,
                                                RunPhase::Running {
                                                    last_id: String::new(),
                                                    approved,
                                                    by: ResolveBy::Voice,
                                                },
                                            );
                                            if let RunPhase::WaitingForUser(mut pending) = prev {
                                                pending.clear_heard();
                                                let id = pending.id.clone();
                                                pending.send_decision(approved);
                                                rs.phase = RunPhase::Running {
                                                    last_id: id.clone(),
                                                    approved,
                                                    by: ResolveBy::Voice,
                                                };
                                                resolved_event = Some((id, approved));
                                            }
                                            Step::Continue
                                        }
                                        None => Step::Supersede,
                                    }
                                } else {
                                    Step::WaitUntil(stable_at.min(p.expires_at))
                                }
                            } else if TokioInstant::now() >= speech_wait_deadline {
                                Step::WaitingPrompt {
                                    description: p.description.clone(),
                                    strong: p.strong,
                                    plain_yes_rejected: false,
                                }
                            } else {
                                Step::WaitUntil(speech_wait_deadline.min(p.expires_at))
                            }
                        }
                        // A tapped run reports its outcome to the card via `confirm.done`; a new
                        // spoken turn waits for it to finish so they do not run concurrently, then
                        // proceeds as a fresh turn rather than swallowing the new request.
                        RunPhase::Running {
                            by: ResolveBy::Tap, ..
                        } => Step::WaitForTapFinish,
                        RunPhase::Finished {
                            by: ResolveBy::Tap, ..
                        } => Step::ProceedNewTurn,
                        RunPhase::Running { .. } | RunPhase::Finished { .. } => Step::Collect,
                    }
                }
            };

            if let Some(id) = expired_id {
                self.finish_expired(session_id, &run, id);
            }
            if let Some((id, approved)) = resolved_event {
                self.record_resolved_id(session_id, id.clone());
                self.emit_resolved(session_id, &id, approved, ResolveBy::Voice);
                run.notify.notify_waiters();
            }

            match step {
                Step::Continue => continue,
                Step::ProceedNewTurn => {
                    self.clear_active_if_same(session_id, &run);
                    return VoicePendingAction::ProceedNewTurn;
                }
                Step::WaitForTapFinish => {
                    tokio::select! {
                        _ = notified => {}
                        _ = cancel.cancelled() => {
                            return VoicePendingAction::Outcome(DelegationOutcome::Interrupted {
                                turn_id: run.turn_id.clone(),
                            });
                        }
                    }
                }
                Step::Supersede => {
                    self.deny_and_cancel_run(session_id, &run, ResolveBy::Superseded, true);
                    return VoicePendingAction::ProceedNewTurn;
                }
                Step::WaitingPrompt {
                    description,
                    strong,
                    plain_yes_rejected,
                } => {
                    return VoicePendingAction::Outcome(DelegationOutcome::NeedsConfirmation {
                        description,
                        strong,
                        plain_yes_rejected,
                        phrase_configured: self.has_phrase_configured(),
                    });
                }
                Step::WaitUntil(deadline) => {
                    tokio::select! {
                        _ = notified => {}
                        _ = tokio::time::sleep_until(deadline) => {}
                        _ = cancel.cancelled() => {
                            return VoicePendingAction::Outcome(DelegationOutcome::Interrupted {
                                turn_id: run.turn_id.clone(),
                            });
                        }
                    }
                }
                Step::Collect => {
                    return VoicePendingAction::Outcome(
                        self.collect_for_voice(
                            state,
                            session_id,
                            &run,
                            language,
                            speaker_label,
                            cancel,
                        )
                        .await,
                    );
                }
            }
        }
    }

    async fn collect_for_voice(
        &self,
        state: &Arc<GatewayState>,
        session_id: &str,
        run: &Arc<ActiveRun>,
        language: &str,
        speaker_label: &str,
        cancel: CancellationToken,
    ) -> DelegationOutcome {
        let _guard = CollectorGuard::acquire(run);
        loop {
            let notified = run.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let ready = {
                let mut rs = run.state.lock().expect("run state");
                match &mut rs.phase {
                    RunPhase::WaitingForUser(p) => Some(Err((p.description.clone(), p.strong))),
                    RunPhase::Finished {
                        approved,
                        outcome,
                        collected,
                        ..
                    } => {
                        *collected = true;
                        Some(Ok((*approved, outcome.clone())))
                    }
                    RunPhase::Running { .. } => None,
                }
            };

            match ready {
                Some(Err((description, strong))) => {
                    return DelegationOutcome::NeedsConfirmation {
                        description,
                        strong,
                        plain_yes_rejected: false,
                        phrase_configured: self.has_phrase_configured(),
                    };
                }
                Some(Ok((approved, outcome))) => {
                    self.clear_active_if_same(session_id, run);
                    run.notify.notify_waiters();
                    return format_voice_outcome(
                        approved,
                        outcome,
                        run,
                        state.config.voice.max_delegation_reply_chars,
                        language,
                        speaker_label,
                    );
                }
                None => {
                    tokio::select! {
                        _ = notified => {}
                        _ = cancel.cancelled() => {
                            // Never cancel `run.run_cancel`; if the run finishes without another
                            // collector, the coordinator will emit `confirm.done`.
                            return DelegationOutcome::Interrupted {
                                turn_id: run.turn_id.clone(),
                            };
                        }
                    }
                }
            }
        }
    }

    /// Checks whether `session_id` has an active confirmation before a text turn runs.
    pub async fn handle_text_pending(
        &self,
        session_id: &str,
        raw_user_text: &str,
        caller_is_web: bool,
        language: &str,
        cancel: CancellationToken,
    ) -> TextPendingAction {
        let Some(run) = self.get_active(session_id) else {
            return TextPendingAction::ProceedNewTurn;
        };

        // If the active run was settled by a button tap, wait for it to finish so the new text
        // turn neither swallows its result nor runs concurrently on the same backend session.
        let mut waited_on_tap = false;
        loop {
            let notified = run.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            enum TapWait {
                Wait,
                ProceedNewTurn,
                NewApproval(String, String, bool),
                NotTap,
            }

            let action = {
                let rs = run.state.lock().expect("run state");
                match &rs.phase {
                    RunPhase::Running {
                        by: ResolveBy::Tap, ..
                    } => TapWait::Wait,
                    RunPhase::Finished {
                        by: ResolveBy::Tap, ..
                    } => TapWait::ProceedNewTurn,
                    RunPhase::WaitingForUser(p) if waited_on_tap => {
                        TapWait::NewApproval(p.id.clone(), p.description.clone(), p.strong)
                    }
                    _ => TapWait::NotTap,
                }
            };

            match action {
                TapWait::NotTap => break,
                TapWait::ProceedNewTurn => {
                    self.clear_active_if_same(session_id, &run);
                    return TextPendingAction::ProceedNewTurn;
                }
                TapWait::NewApproval(id, description, strong) => {
                    return TextPendingAction::Handled(TextTurnResult::NeedsConfirmation {
                        id,
                        description,
                        strong,
                    });
                }
                TapWait::Wait => {
                    waited_on_tap = true;
                    tokio::select! {
                        _ = notified => {}
                        _ = cancel.cancelled() => {
                            return TextPendingAction::Handled(TextTurnResult::Completed(
                                CompletedTurn {
                                    turn_id: run.turn_id.clone(),
                                    sensitivity: run.sensitivity,
                                    result: TurnResult {
                                        text: String::new(),
                                        backend_session_id: None,
                                        interrupted: true,
                                        status: "interrupted",
                                    },
                                    duration_ms: 0,
                                },
                            ));
                        }
                    }
                }
            }
        }

        let _guard = CollectorGuard::acquire(&run);
        enum TextDecision {
            Expired(String, Option<bool>),
            Resolved(String, bool),
            ReAsk(String, String, bool),
            Supersede,
            None,
        }

        let has_live = self.has_live(session_id);
        let decision = {
            let mut rs = run.state.lock().expect("run state");
            let parsed_if_waiting = match &rs.phase {
                RunPhase::WaitingForUser(p) => Some(parse_answer(raw_user_text, &p.description)),
                _ => None,
            };
            if let Some(exp_id) = rs.expire_if_due() {
                TextDecision::Expired(exp_id, parsed_if_waiting.flatten())
            } else if let RunPhase::WaitingForUser(ref p) = rs.phase {
                match parse_answer(raw_user_text, &p.description) {
                    Some(true) if !caller_is_web && (p.strong || run.origin_is_web || has_live) => {
                        // Strong confirmations require a logged-in web session in text chat; a
                        // bearer caller may deny them (or web/live confirmations) but never approve.
                        TextDecision::ReAsk(p.id.clone(), p.description.clone(), p.strong)
                    }
                    Some(approved) => {
                        let prev = std::mem::replace(
                            &mut rs.phase,
                            RunPhase::Running {
                                last_id: String::new(),
                                approved,
                                by: ResolveBy::Voice,
                            },
                        );
                        if let RunPhase::WaitingForUser(mut pending) = prev {
                            let id = pending.id.clone();
                            pending.send_decision(approved);
                            rs.phase = RunPhase::Running {
                                last_id: id.clone(),
                                approved,
                                by: ResolveBy::Voice,
                            };
                            TextDecision::Resolved(id, approved)
                        } else {
                            TextDecision::None
                        }
                    }
                    None => TextDecision::Supersede,
                }
            } else {
                TextDecision::None
            }
        };

        match decision {
            TextDecision::Expired(exp_id, parsed) => {
                self.finish_expired(session_id, &run, exp_id);
                if parsed.is_none() {
                    drop(_guard);
                    return TextPendingAction::ProceedNewTurn;
                }
            }
            TextDecision::ReAsk(id, description, strong) => {
                drop(_guard);
                return TextPendingAction::Handled(TextTurnResult::NeedsConfirmation {
                    id,
                    description,
                    strong,
                });
            }
            TextDecision::Supersede => {
                drop(_guard);
                self.deny_and_cancel_run(session_id, &run, ResolveBy::Superseded, true);
                return TextPendingAction::ProceedNewTurn;
            }
            TextDecision::Resolved(id, approved) => {
                self.record_resolved_id(session_id, id.clone());
                self.emit_resolved(session_id, &id, approved, ResolveBy::Voice);
                run.notify.notify_waiters();
            }
            TextDecision::None => {}
        }

        loop {
            let notified = run.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let ready = {
                let mut rs = run.state.lock().expect("run state");
                match &mut rs.phase {
                    RunPhase::WaitingForUser(p) => {
                        Some(Err((p.id.clone(), p.description.clone(), p.strong)))
                    }
                    RunPhase::Finished {
                        approved,
                        outcome,
                        collected,
                        ..
                    } => {
                        *collected = true;
                        Some(Ok((*approved, outcome.clone())))
                    }
                    RunPhase::Running { .. } => None,
                }
            };

            match ready {
                Some(Err((id, description, strong))) => {
                    return TextPendingAction::Handled(TextTurnResult::NeedsConfirmation {
                        id,
                        description,
                        strong,
                    });
                }
                Some(Ok((approved, outcome))) => {
                    self.clear_active_if_same(session_id, &run);
                    run.notify.notify_waiters();
                    return TextPendingAction::Handled(format_text_outcome(
                        approved, outcome, &run, language,
                    ));
                }
                None => {
                    tokio::select! {
                        _ = notified => {}
                        _ = cancel.cancelled() => {
                            return TextPendingAction::Handled(TextTurnResult::Completed(
                                CompletedTurn {
                                    turn_id: run.turn_id.clone(),
                                    sensitivity: run.sensitivity,
                                    result: TurnResult {
                                        text: String::new(),
                                        backend_session_id: None,
                                        interrupted: true,
                                        status: "interrupted",
                                    },
                                    duration_ms: 0,
                                },
                            ));
                        }
                    }
                }
            }
        }
    }
}

fn flatten_join(
    join_res: Result<Result<TurnResult, AdapterError>, tokio::task::JoinError>,
) -> Result<TurnResult, AdapterError> {
    match join_res {
        Ok(res) => res,
        Err(err) => Err(AdapterError(format!("Backend turn task failed: {err}"))),
    }
}

fn finalize_turn(
    state: &GatewayState,
    meta: &TurnMeta,
    res: Result<TurnResult, AdapterError>,
) -> Result<CompletedTurn, AdapterError> {
    let res = res?;
    let duration_ms = meta.started.elapsed().as_millis() as u64;
    if let Some(ref bsid) = res.backend_session_id {
        let _ = state
            .store
            .update_backend_session_id(&meta.session_id, bsid);
    }
    let _ = state.store.record_turn(TurnInsert {
        turn_id: &meta.turn_id,
        session_id: &meta.session_id,
        subject: &meta.subject,
        channel: &meta.channel,
        user_text: &meta.user_text,
        reply_text: &res.text,
        sensitivity: meta.sensitivity.as_str(),
        status: res.status,
        interrupted: res.interrupted,
        duration_ms,
    });
    if !res.interrupted
        && let Some(ref docs) = meta.voice_documents
    {
        state
            .session_documents
            .mark_delivered(&meta.session_id, docs);
    }
    Ok(CompletedTurn {
        turn_id: meta.turn_id.clone(),
        sensitivity: meta.sensitivity,
        result: res,
        duration_ms,
    })
}

fn format_voice_outcome(
    approved: bool,
    outcome: Result<CompletedTurn, String>,
    run: &ActiveRun,
    max_chars: usize,
    language: &str,
    speaker_label: &str,
) -> DelegationOutcome {
    match outcome {
        Ok(done) => {
            if done.result.interrupted {
                if !approved {
                    return DelegationOutcome::Completed {
                        turn_id: done.turn_id,
                        text: cancelled_text(language),
                        sensitivity: done.sensitivity,
                        duration_ms: done.duration_ms,
                    };
                }
                return DelegationOutcome::Interrupted {
                    turn_id: done.turn_id,
                };
            }
            let raw = done.result.text.trim();
            if !approved && raw.is_empty() {
                return DelegationOutcome::Completed {
                    turn_id: done.turn_id,
                    text: cancelled_text(language),
                    sensitivity: done.sensitivity,
                    duration_ms: done.duration_ms,
                };
            }
            let clean = plain_for_voice(raw, max_chars, language);
            let clean = strip_leading_address(&clean, speaker_label);
            DelegationOutcome::Completed {
                turn_id: done.turn_id,
                text: clean,
                sensitivity: done.sensitivity,
                duration_ms: done.duration_ms,
            }
        }
        Err(msg) => {
            if !approved {
                return DelegationOutcome::Completed {
                    turn_id: run.turn_id.clone(),
                    text: cancelled_text(language),
                    sensitivity: run.sensitivity,
                    duration_ms: 0,
                };
            }
            if msg.starts_with("Hermes turn timed out after") {
                DelegationOutcome::Failed {
                    message: if is_portuguese(language) {
                        "Demorou demais, então cancelei esse pedido. Diga se quer que eu tente de novo.".into()
                    } else {
                        "That took too long, so I cancelled it. Say if you want me to try again."
                            .into()
                    },
                }
            } else {
                DelegationOutcome::Failed {
                    message: if is_portuguese(language) {
                        format!("Falha ao consultar o agente: {msg}")
                    } else {
                        format!("Failed to query backend agent: {msg}")
                    },
                }
            }
        }
    }
}

fn format_text_outcome(
    approved: bool,
    outcome: Result<CompletedTurn, String>,
    run: &ActiveRun,
    language: &str,
) -> TextTurnResult {
    match outcome {
        Ok(mut done) => {
            if !approved && (done.result.text.trim().is_empty() || done.result.interrupted) {
                done.result.text = cancelled_text(language);
                done.result.interrupted = false;
                done.result.status = "completed";
            }
            TextTurnResult::Completed(done)
        }
        Err(msg) => {
            if !approved {
                TextTurnResult::Completed(CompletedTurn {
                    turn_id: run.turn_id.clone(),
                    sensitivity: run.sensitivity,
                    result: TurnResult {
                        text: cancelled_text(language),
                        backend_session_id: None,
                        interrupted: false,
                        status: "completed",
                    },
                    duration_ms: 0,
                })
            } else {
                TextTurnResult::Error(AdapterError(msg))
            }
        }
    }
}

fn done_display_text(
    approved: bool,
    outcome: &Result<CompletedTurn, String>,
    meta: &TurnMeta,
    default_language: &str,
) -> String {
    let language = meta
        .voice_format
        .as_ref()
        .map(|f| f.language.as_str())
        .unwrap_or(default_language);
    match outcome {
        Ok(done) => {
            let raw = done.result.text.trim();
            if raw.is_empty() {
                if !approved {
                    return cancelled_text(language);
                }
                return String::new();
            }
            if let Some(ref fmt) = meta.voice_format {
                let clean = plain_for_voice(raw, fmt.max_chars, &fmt.language);
                strip_leading_address(&clean, &fmt.speaker_label)
            } else {
                raw.to_string()
            }
        }
        Err(msg) => {
            if !approved {
                cancelled_text(language)
            } else {
                msg.clone()
            }
        }
    }
}

async fn sleep_until_opt(deadline: Option<TokioInstant>) {
    match deadline {
        Some(d) => tokio::time::sleep_until(d).await,
        None => std::future::pending().await,
    }
}

/// Owns the detached backend stream after a turn raises its first confirmation. Handles TTL
/// expiry, queued subsequent approvals in the same turn, DB finalization, and `confirm.done`.
async fn run_coordinator(
    state: Arc<GatewayState>,
    run: Arc<ActiveRun>,
    mut run_handle: tokio::task::JoinHandle<Result<TurnResult, AdapterError>>,
    mut confirm_rx: mpsc::Receiver<ConfirmRequest>,
    meta: TurnMeta,
) {
    let mut confirm_closed = false;

    let raw_outcome = loop {
        let notified = run.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let ttl = state.confirmations.timing().ttl;
        let (promoted, ttl_deadline) = {
            let mut rs = run.state.lock().expect("run state");
            match &rs.phase {
                RunPhase::Running { .. } => {
                    if let Some(next_req) = rs.queued.pop_front() {
                        let id = next_req.id.clone();
                        let desc = next_req.description.clone();
                        let strong = next_req.strong;
                        let pending = PendingApproval::new(next_req, ttl);
                        let deadline = pending.expires_at;
                        rs.phase = RunPhase::WaitingForUser(pending);
                        (Some((id, desc, strong)), Some(deadline))
                    } else {
                        (None, None)
                    }
                }
                RunPhase::WaitingForUser(p) => (None, Some(p.expires_at)),
                RunPhase::Finished { .. } => (None, None),
            }
        };

        if let Some((id, desc, strong)) = promoted {
            state
                .confirmations
                .emit_request(&meta.session_id, &id, &desc, strong, ttl);
            run.notify.notify_waiters();
        }

        tokio::select! {
            join_res = &mut run_handle => {
                break flatten_join(join_res);
            }
            maybe_req = confirm_rx.recv(), if !confirm_closed => {
                match maybe_req {
                    Some(req) => {
                        let promoted_now = {
                            let mut rs = run.state.lock().expect("run state");
                            if matches!(rs.phase, RunPhase::Running { .. }) {
                                let id = req.id.clone();
                                let desc = req.description.clone();
                                let strong = req.strong;
                                rs.phase = RunPhase::WaitingForUser(PendingApproval::new(req, ttl));
                                Some((id, desc, strong))
                            } else {
                                rs.queued.push_back(req);
                                None
                            }
                        };
                        if let Some((id, desc, strong)) = promoted_now {
                            state.confirmations.emit_request(&meta.session_id, &id, &desc, strong, ttl);
                            run.notify.notify_waiters();
                        }
                    }
                    None => confirm_closed = true,
                }
            }
            _ = sleep_until_opt(ttl_deadline), if ttl_deadline.is_some() => {
                let expired_id = run.state.lock().expect("run state").expire_if_due();
                if let Some(id) = expired_id {
                    state.confirmations.finish_expired(&meta.session_id, &run, id);
                }
            }
            _ = notified => {}
        }
    };

    let finalized = finalize_turn(&state, &meta, raw_outcome).map_err(|e| e.0);
    let (last_id, by, done_text) = {
        let mut rs = run.state.lock().expect("run state");
        let (last_id, approved, by) = match &mut rs.phase {
            RunPhase::WaitingForUser(p) => {
                let id = p.id.clone();
                p.send_decision(false);
                (id, false, ResolveBy::Timeout)
            }
            RunPhase::Running {
                last_id,
                approved,
                by,
            } => (last_id.clone(), *approved, *by),
            RunPhase::Finished {
                last_id,
                approved,
                by,
                ..
            } => (last_id.clone(), *approved, *by),
        };
        while let Some(queued) = rs.queued.pop_front() {
            let _ = queued.reply.send(false);
        }
        let done_text = done_display_text(
            approved,
            &finalized,
            &meta,
            &state.config.voice.default_language,
        );
        rs.phase = RunPhase::Finished {
            last_id: last_id.clone(),
            approved,
            by,
            outcome: finalized,
            collected: false,
        };
        (last_id, by, done_text)
    };

    match by {
        ResolveBy::Superseded | ResolveBy::Timeout => {
            state
                .confirmations
                .clear_active_if_same(&meta.session_id, &run);
            run.notify.notify_waiters();
        }
        ResolveBy::Tap => {
            // Tapped runs deliver their result directly to the card; clearing the slot before
            // waking waiters lets a queued new turn proceed immediately without racing `active`.
            if !done_text.is_empty() {
                state
                    .confirmations
                    .emit_done(&meta.session_id, &last_id, &done_text);
            }
            state
                .confirmations
                .clear_active_if_same(&meta.session_id, &run);
            run.notify.notify_waiters();
        }
        ResolveBy::Voice => {
            run.notify.notify_waiters();
            // Give an immediately following delegation a brief window to collect the result for
            // speech playback; stay alive while a collector is waiting so cancelling it still
            // falls back to `confirm.done` and clears `slot.active`.
            let grace = state.confirmations.timing().voice_done_grace;
            let mut deadline = TokioInstant::now() + grace;
            loop {
                let notified = run.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();

                let (collected, waiting) = {
                    let rs = run.state.lock().expect("run state");
                    let c = matches!(
                        rs.phase,
                        RunPhase::Finished {
                            collected: true,
                            ..
                        }
                    );
                    (c, rs.collector_waiting)
                };
                if collected {
                    break;
                }
                if waiting {
                    notified.await;
                    deadline = TokioInstant::now() + grace;
                    continue;
                }
                if TokioInstant::now() >= deadline {
                    if !done_text.is_empty() {
                        state
                            .confirmations
                            .emit_done(&meta.session_id, &last_id, &done_text);
                    }
                    state
                        .confirmations
                        .clear_active_if_same(&meta.session_id, &run);
                    break;
                }
                tokio::select! {
                    _ = notified => {}
                    _ = tokio::time::sleep_until(deadline) => {}
                }
            }
        }
    }
}

fn prune_idle_sessions(sessions: &mut HashMap<String, SessionSlot>) {
    if sessions.len() <= MAX_IDLE_SESSIONS {
        return;
    }
    sessions.retain(|_, slot| slot.live.is_some() || slot.active.is_some());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_answer_handles_pt_and_en_approvals_refusals_and_ambiguities() {
        let d = "";
        // Required cases
        assert_eq!(parse_answer("não pode", d), Some(false));
        assert_eq!(parse_answer("pode sim", d), Some(true));
        assert_eq!(parse_answer("o que você pode fazer?", d), None);
        assert_eq!(parse_answer("sim, mas muda o horário", d), None);
        assert_eq!(parse_answer("sim, manda para ela", d), Some(true));
        assert_eq!(
            parse_answer(
                "sim pode mandar isso agora mesmo depois do almoço amanhã",
                d
            ),
            None
        );

        // Refusals win over approvals
        for text in [
            "sim, não faz isso",
            "cancela",
            "cancelar por favor",
            "negativo",
            "pare",
            "para",
            "para tudo",
            "para com isso",
            "espera aí",
            "melhor esperar",
            "melhor não",
            "deixa pra lá",
            "deixa quieto",
            "nem pensar",
            "de jeito nenhum",
            "de forma alguma",
            "esquece",
            "desisto",
            "desisti",
            "nunca",
            "jamais",
            "aborta",
            "abortar",
            "peraí",
            "calma",
            "aguarda",
            "sim, peraí",
            "sim, calma aí",
            "sim, esquece",
            "sim, desisti",
            "sim, eu mudei de ideia",
            "no, stop",
            "cancel",
            "don't do it",
            "yes, do not send it",
            "yes, wait a second",
            "yes, hold on",
            "yes, never mind",
            "yes, I changed my mind",
            "nope",
            "nah",
            "wait",
            "hold on",
            "abort",
            "deny",
        ] {
            assert_eq!(parse_answer(text, d), Some(false), "{text}");
        }

        // Ambiguous / questions / caveats / non-leading lead-ins
        for text in [
            "sim?",
            "qual horário?",
            "quem vai receber",
            "como funciona isso",
            "quando você manda",
            "onde está salvo",
            "yes, but later",
            "yes, why",
            "yes, which one",
            "yes, what event",
            "sim, menos o de amanhã",
            "sim, exceto o primeiro",
            "sim, só muda o horário",
            "sim, porém mais tarde",
            "sim, na verdade era outro",
            "tá claro",
            "isso tá bom",
            "ah, isso",
            "ok, isso",
            "pode ver",
            "ok",
            "tá",
            "certo",
            "",
        ] {
            assert_eq!(parse_answer(text, d), None, "{text}");
        }

        // Approvals (explicit yes, go-ahead, natural PT/EN phrases)
        for text in [
            "sim",
            "confirmo",
            "confirmado",
            "autorizo",
            "autorizado",
            "claro",
            "isso mesmo",
            "isso aí",
            "isso",
            "tá bom",
            "beleza",
            "com certeza",
            "pode",
            "pode ser",
            "manda ver",
            "vai lá",
            "vai em frente",
            "fechou",
            "yes",
            "yeah",
            "yep",
            "confirm",
            "approve",
            "sure",
            "go ahead",
            "pode apagar",
            "Emily, pode mandar sim",
            "claro, com certeza",
        ] {
            assert_eq!(parse_answer(text, d), Some(true), "{text}");
        }

        // Explicit yes may reference words from the pending description, but not unrelated words.
        assert_eq!(
            parse_answer(
                "sim, pode apagar o evento da Alice",
                "apagar um compromisso da agenda: Evento da Alice"
            ),
            Some(true)
        );
        assert_eq!(
            parse_answer(
                "sim, pode apagar o evento da Alice",
                "enviar um e-mail para Bob"
            ),
            None
        );
    }

    #[test]
    fn unrelated_requests_and_an_echoed_question_never_approve() {
        for text in [
            "manda uma mensagem pra Alice",
            "pode ver a previsão do tempo",
            "hoje o céu está claro",
            "ela disse sim",
            "confirma",
            "você confirma apagar o evento pilates",
            "confirma apagar o evento",
            "pode confirmar",
            "sim, se der tempo",
        ] {
            assert_eq!(parse_answer(text, "apagar evento pilates"), None, "{text}");
        }
    }

    #[test]
    fn sessions_map_evicts_empty_and_closed_slots() {
        let reg = ConfirmRegistry::new();
        for i in 0..50 {
            let sid = format!("sess-{i}");
            let (tx, _rx) = mpsc::channel(4);
            let g = reg.begin_live(&sid, tx);
            reg.end_live(&sid, g);
        }
        assert_eq!(reg.sessions.lock().unwrap().len(), 0);

        for i in 0..50 {
            let sid = format!("closed-{i}");
            reg.record_resolved_id(&sid, format!("req-{i}"));
            reg.close_session(&sid);
        }
        assert_eq!(reg.sessions.lock().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn expired_pending_cannot_be_approved_by_voice_or_tap() {
        let reg = ConfirmRegistry::new();
        for by_tap in [false, true] {
            let sid = if by_tap { "s_exp_tap" } else { "s_exp_voice" };
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            let req = ConfirmRequest {
                id: "req_exp".into(),
                description: "delete file".into(),
                strong: false,
                reply: reply_tx,
            };
            let mut p = PendingApproval::new(req, Duration::from_millis(15));
            p.question_sent = true;
            p.asked = true;
            let run = Arc::new(ActiveRun::new(
                "t1".into(),
                Sensitivity::General,
                true,
                CancellationToken::new(),
                p,
            ));
            reg.set_active(sid, Arc::clone(&run));
            tokio::time::sleep(Duration::from_millis(35)).await;

            if by_tap {
                assert_eq!(
                    reg.resolve_by_tap(sid, "req_exp", true),
                    Err(TapError::AlreadyDecided)
                );
            } else {
                reg.on_user_final(sid, "sim");
            }
            assert!(!reply_rx.await.unwrap());
        }
    }
}
