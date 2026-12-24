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
use crate::server::GatewayState;
use crate::store::TurnInsert;
use crate::voice::LiveServerEvent;
use crate::voice::coding_dispatch::normalize_phrase;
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
/// Refusal always wins over yes. Everything else must be recognisably an answer: it opens with an
/// explicit yes, or it is made up only of go-ahead words. A looser match would let an unrelated
/// request ("manda uma mensagem...") or the question echoed back by a loudspeaker ("confirma
/// apagar...") approve an irreversible action, while a missed yes only costs one more question.
pub fn parse_answer(text: &str) -> Option<bool> {
    const REFUSAL_WORDS: &[&str] = &[
        "nao", "cancela", "cancelar", "negativo", "pare", "espera", "esperar", "no", "cancel",
        "stop", "dont",
    ];
    const REFUSAL_PHRASES: &[&[&str]] = &[&["deixa", "pra", "la"], &["deixa", "quieto"]];
    const AMBIGUOUS_WORDS: &[&str] = &[
        "que", "qual", "quem", "como", "quando", "onde", "mas", "se", "but", "if",
    ];
    /// May open a longer sentence.
    const EXPLICIT_YES: &[&str] = &[
        "sim",
        "confirmo",
        "confirmado",
        "autorizo",
        "autorizado",
        "yes",
    ];
    /// Count only when nothing outside `GO_AHEAD_FILLERS` is said with them.
    const GO_AHEAD: &[&str] = &["pode", "claro", "manda", "confirm", "sure"];
    const GO_AHEAD_PHRASES: &[&[&str]] = &[&["isso", "mesmo"], &["go", "ahead"]];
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
    ];
    const LEAD_INS: &[&str] = &["emily", "ah", "ok", "okay", "ta", "entao", "bom", "certo"];

    let normalized = normalize_phrase(text);
    let mut words: Vec<&str> = normalized.split_whitespace().collect();
    if words.iter().any(|w| REFUSAL_WORDS.contains(w))
        || REFUSAL_PHRASES
            .iter()
            .any(|phrase| contains_phrase(&words, phrase))
    {
        return Some(false);
    }

    if text.contains('?') || words.len() > 8 || words.iter().any(|w| AMBIGUOUS_WORDS.contains(w)) {
        return None;
    }

    words.retain(|w| !LEAD_INS.contains(w));
    let first = words.first()?;
    if EXPLICIT_YES.contains(first) || words.as_slice() == ["isso"] {
        return Some(true);
    }

    let only_go_ahead = words
        .iter()
        .all(|w| GO_AHEAD.contains(w) || GO_AHEAD_FILLERS.contains(w) || EXPLICIT_YES.contains(w));
    let has_go_ahead = words.iter().any(|w| GO_AHEAD.contains(w))
        || GO_AHEAD_PHRASES
            .iter()
            .any(|phrase| contains_phrase(&words, phrase));
    (only_go_ahead && has_go_ahead).then_some(true)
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
    NeedsConfirmation { id: String, description: String },
}

pub enum VoicePendingAction {
    ProceedNewTurn,
    Outcome(DelegationOutcome),
}

pub enum TextTurnResult {
    Completed(CompletedTurn),
    NeedsConfirmation { id: String, description: String },
    Error(AdapterError),
}

pub enum TextPendingAction {
    ProceedNewTurn,
    Handled(TextTurnResult),
}

struct PendingApproval {
    id: String,
    description: String,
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
}

impl PendingApproval {
    fn new(req: ConfirmRequest, ttl: Duration) -> Self {
        Self {
            id: req.id,
            description: req.description,
            reply: Some(req.reply),
            expires_at: TokioInstant::now() + ttl,
            question_sent: false,
            asked: false,
            undecided_final: None,
            partial_text: None,
            partial_updated_at: None,
        }
    }

    fn send_decision(&mut self, approved: bool) {
        if let Some(tx) = self.reply.take() {
            let _ = tx.send(approved);
        }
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

struct ActiveRun {
    turn_id: String,
    sensitivity: Sensitivity,
    run_cancel: CancellationToken,
    state: Mutex<RunState>,
    notify: Notify,
}

impl ActiveRun {
    fn new(
        turn_id: String,
        sensitivity: Sensitivity,
        run_cancel: CancellationToken,
        first: PendingApproval,
    ) -> Self {
        Self {
            turn_id,
            sensitivity,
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
    live_generation: AtomicU64,
}

impl Default for ConfirmRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfirmRegistry {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            timing: Mutex::new(ConfirmTiming::default()),
            live_generation: AtomicU64::new(0),
        }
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

    /// Detaches the voice bridge and denies any confirmation still waiting for user input.
    pub fn end_live(&self, session_id: &str, generation: u64) {
        let mut sessions = self.sessions.lock().expect("confirm sessions");
        let Some(slot) = sessions.get_mut(session_id) else {
            return;
        };
        if slot.live.as_ref().is_none_or(|(g, _)| *g != generation) {
            return;
        }
        slot.live = None;
        let active = slot.active.clone();
        if let Some(ref run) = active {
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
                run.notify.notify_waiters();
            }
        }
    }

    /// Cancels and denies any active confirmation run on `session_id` (session closed or an explicit
    /// interrupt) and returns its turn id.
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

    /// Stores the latest partial user transcript; partials never decide on their own.
    pub fn on_user_partial(&self, session_id: &str, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let active = {
            let sessions = self.sessions.lock().expect("confirm sessions");
            sessions.get(session_id).and_then(|s| s.active.clone())
        };
        let Some(run) = active else {
            return;
        };
        let mut rs = run.state.lock().expect("run state");
        if let RunPhase::WaitingForUser(ref mut p) = rs.phase {
            if !p.asked {
                return;
            }
            if p.partial_text.as_deref() != Some(trimmed) {
                p.partial_text = Some(trimmed.to_string());
                p.partial_updated_at = Some(TokioInstant::now());
                drop(rs);
                run.notify.notify_waiters();
            }
        }
    }

    /// Handles a finalized user utterance in a voice call. Decides immediately on yes/no; stores
    /// undecided speech so a follow-up delegation can supersede the pending confirmation.
    pub fn on_user_final(&self, session_id: &str, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let active = {
            let sessions = self.sessions.lock().expect("confirm sessions");
            sessions.get(session_id).and_then(|s| s.active.clone())
        };
        let Some(run) = active else {
            return;
        };

        let resolved = {
            let mut rs = run.state.lock().expect("run state");
            let RunPhase::WaitingForUser(ref mut p) = rs.phase else {
                return;
            };
            if !p.asked {
                return;
            }
            p.partial_text = None;
            p.partial_updated_at = None;
            match parse_answer(trimmed) {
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
        };

        if let Some((id, approved)) = resolved {
            self.record_resolved_id(session_id, id.clone());
            self.emit_resolved(session_id, &id, approved, ResolveBy::Voice);
        }
        run.notify.notify_waiters();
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
            let matched = {
                let mut rs = run.state.lock().expect("run state");
                if let RunPhase::WaitingForUser(ref p) = rs.phase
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

    fn get_active(&self, session_id: &str) -> Option<Arc<ActiveRun>> {
        let sessions = self.sessions.lock().expect("confirm sessions");
        sessions.get(session_id).and_then(|s| s.active.clone())
    }

    fn set_active(&self, session_id: &str, run: Arc<ActiveRun>) {
        let mut sessions = self.sessions.lock().expect("confirm sessions");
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

    fn emit_request(&self, session_id: &str, id: &str, description: &str, ttl: Duration) {
        self.emit_live(
            session_id,
            json!({
                "type": "confirm.request",
                "id": id,
                "text": description,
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
                state.release_turn(&meta.session_id, &meta.turn_id);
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
                        state.release_turn(&meta.session_id, &meta.turn_id);
                        let res = flatten_join(join_res);
                        return StartTurnOutcome::Finished(finalize_turn(&state, &meta, res));
                    }
                }
            }
        };

        // Once confirmation is active, barge-in / toolCallCancellation must not cancel this run,
        // and the turn lock must be released so follow-up answers do not fail with Busy.
        cancel_link.abort();
        state.release_turn(&meta.session_id, &meta.turn_id);

        let ttl = self.timing().ttl;
        let id = first_req.id.clone();
        let description = first_req.description.clone();
        let run = Arc::new(ActiveRun::new(
            meta.turn_id.clone(),
            meta.sensitivity,
            run_cancel,
            PendingApproval::new(first_req, ttl),
        ));
        self.set_active(&meta.session_id, Arc::clone(&run));
        self.emit_request(&meta.session_id, &id, &description, ttl);

        tokio::spawn(run_coordinator(state, run, run_handle, confirm_rx, meta));

        StartTurnOutcome::NeedsConfirmation { id, description }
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
                WaitUntil(TokioInstant),
                WaitingPrompt(String),
                Collect,
                Continue,
            }

            let mut resolved_event: Option<(String, bool)> = None;
            let step = {
                let mut rs = run.state.lock().expect("run state");
                match &mut rs.phase {
                    RunPhase::WaitingForUser(p) => {
                        if p.undecided_final.is_some() {
                            Step::Supersede
                        } else if let (Some(partial), Some(updated_at)) =
                            (p.partial_text.clone(), p.partial_updated_at)
                        {
                            let stable_at = updated_at + timing.partial_stable;
                            if TokioInstant::now() >= stable_at {
                                match parse_answer(&partial) {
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
                            Step::WaitingPrompt(p.description.clone())
                        } else {
                            Step::WaitUntil(speech_wait_deadline.min(p.expires_at))
                        }
                    }
                    RunPhase::Running { .. } | RunPhase::Finished { .. } => Step::Collect,
                }
            };

            if let Some((id, approved)) = resolved_event {
                self.record_resolved_id(session_id, id.clone());
                self.emit_resolved(session_id, &id, approved, ResolveBy::Voice);
                run.notify.notify_waiters();
            }

            match step {
                Step::Continue => continue,
                Step::Supersede => {
                    self.deny_and_cancel_run(session_id, &run, ResolveBy::Superseded, true);
                    return VoicePendingAction::ProceedNewTurn;
                }
                Step::WaitingPrompt(desc) => {
                    return VoicePendingAction::Outcome(DelegationOutcome::NeedsConfirmation {
                        description: desc,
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
                    RunPhase::WaitingForUser(p) => Some(Err(p.description.clone())),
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
                Some(Err(description)) => {
                    return DelegationOutcome::NeedsConfirmation { description };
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
        language: &str,
        cancel: CancellationToken,
    ) -> TextPendingAction {
        let Some(run) = self.get_active(session_id) else {
            return TextPendingAction::ProceedNewTurn;
        };

        let _guard = CollectorGuard::acquire(&run);
        let decision = {
            let mut rs = run.state.lock().expect("run state");
            if matches!(rs.phase, RunPhase::WaitingForUser(_)) {
                match parse_answer(raw_user_text) {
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
                            Some(Ok((id, approved)))
                        } else {
                            None
                        }
                    }
                    None => Some(Err(())),
                }
            } else {
                None
            }
        };

        match decision {
            Some(Err(())) => {
                drop(_guard);
                self.deny_and_cancel_run(session_id, &run, ResolveBy::Superseded, true);
                return TextPendingAction::ProceedNewTurn;
            }
            Some(Ok((id, approved))) => {
                self.record_resolved_id(session_id, id.clone());
                self.emit_resolved(session_id, &id, approved, ResolveBy::Voice);
                run.notify.notify_waiters();
            }
            None => {}
        }

        loop {
            let notified = run.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let ready = {
                let mut rs = run.state.lock().expect("run state");
                match &mut rs.phase {
                    RunPhase::WaitingForUser(p) => Some(Err((p.id.clone(), p.description.clone()))),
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
                Some(Err((id, description))) => {
                    return TextPendingAction::Handled(TextTurnResult::NeedsConfirmation {
                        id,
                        description,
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
                        let pending = PendingApproval::new(next_req, ttl);
                        let deadline = pending.expires_at;
                        rs.phase = RunPhase::WaitingForUser(pending);
                        (Some((id, desc)), Some(deadline))
                    } else {
                        (None, None)
                    }
                }
                RunPhase::WaitingForUser(p) => (None, Some(p.expires_at)),
                RunPhase::Finished { .. } => (None, None),
            }
        };

        if let Some((id, desc)) = promoted {
            state
                .confirmations
                .emit_request(&meta.session_id, &id, &desc, ttl);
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
                                rs.phase = RunPhase::WaitingForUser(PendingApproval::new(req, ttl));
                                Some((id, desc))
                            } else {
                                rs.queued.push_back(req);
                                None
                            }
                        };
                        if let Some((id, desc)) = promoted_now {
                            state.confirmations.emit_request(&meta.session_id, &id, &desc, ttl);
                            run.notify.notify_waiters();
                        }
                    }
                    None => confirm_closed = true,
                }
            }
            _ = sleep_until_opt(ttl_deadline), if ttl_deadline.is_some() => {
                let expired_id = {
                    let mut rs = run.state.lock().expect("run state");
                    if let RunPhase::WaitingForUser(ref p) = rs.phase
                        && TokioInstant::now() >= p.expires_at
                    {
                        let prev = std::mem::replace(
                            &mut rs.phase,
                            RunPhase::Running {
                                last_id: String::new(),
                                approved: false,
                                by: ResolveBy::Timeout,
                            },
                        );
                        let id = if let RunPhase::WaitingForUser(mut pending) = prev {
                            let id = pending.id.clone();
                            pending.send_decision(false);
                            rs.phase = RunPhase::Running {
                                last_id: id.clone(),
                                approved: false,
                                by: ResolveBy::Timeout,
                            };
                            Some(id)
                        } else {
                            None
                        };
                        while let Some(queued) = rs.queued.pop_front() {
                            let _ = queued.reply.send(false);
                        }
                        id
                    } else {
                        None
                    }
                };
                if let Some(id) = expired_id {
                    state.confirmations.record_resolved_id(&meta.session_id, id.clone());
                    state
                        .confirmations
                        .emit_resolved(&meta.session_id, &id, false, ResolveBy::Timeout);
                    // Release the session slot on expiry so later requests are not hijacked.
                    state.confirmations.clear_active_if_same(&meta.session_id, &run);
                    run.notify.notify_waiters();
                }
            }
            _ = notified => {}
        }
    };

    let finalized = finalize_turn(&state, &meta, raw_outcome).map_err(|e| e.0);
    let (last_id, by, done_text, collector_waiting) = {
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
        (last_id, by, done_text, rs.collector_waiting)
    };
    run.notify.notify_waiters();

    match by {
        ResolveBy::Superseded | ResolveBy::Timeout => {
            state
                .confirmations
                .clear_active_if_same(&meta.session_id, &run);
        }
        ResolveBy::Tap => {
            if !collector_waiting {
                let already_collected = {
                    let rs = run.state.lock().expect("run state");
                    matches!(
                        rs.phase,
                        RunPhase::Finished {
                            collected: true,
                            ..
                        }
                    )
                };
                if !already_collected {
                    if !done_text.is_empty() {
                        state
                            .confirmations
                            .emit_done(&meta.session_id, &last_id, &done_text);
                    }
                    state
                        .confirmations
                        .clear_active_if_same(&meta.session_id, &run);
                }
            }
        }
        ResolveBy::Voice => {
            // Give an immediately following delegation a brief window to collect the result for
            // speech playback; if none arrives (e.g. toolCallCancellation), emit `confirm.done`.
            let grace = state.confirmations.timing().voice_done_grace;
            let deadline = TokioInstant::now() + grace;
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
                if collected || waiting {
                    break;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_answer_handles_pt_and_en_approvals_refusals_and_ambiguities() {
        // Required cases
        assert_eq!(parse_answer("não pode"), Some(false));
        assert_eq!(parse_answer("pode sim"), Some(true));
        assert_eq!(parse_answer("o que você pode fazer?"), None);
        assert_eq!(parse_answer("sim, mas muda o horário"), None);
        assert_eq!(parse_answer("sim, manda para ela"), Some(true));
        assert_eq!(
            parse_answer("sim pode mandar isso agora mesmo depois do almoço amanhã"),
            None
        );

        // Refusals win over approvals
        assert_eq!(parse_answer("sim, não faz isso"), Some(false));
        assert_eq!(parse_answer("cancela"), Some(false));
        assert_eq!(parse_answer("cancelar por favor"), Some(false));
        assert_eq!(parse_answer("negativo"), Some(false));
        assert_eq!(parse_answer("pare"), Some(false));
        assert_eq!(parse_answer("espera aí"), Some(false));
        assert_eq!(parse_answer("melhor esperar"), Some(false));
        assert_eq!(parse_answer("deixa pra lá"), Some(false));
        assert_eq!(parse_answer("deixa quieto"), Some(false));
        assert_eq!(parse_answer("no, stop"), Some(false));
        assert_eq!(parse_answer("cancel"), Some(false));
        assert_eq!(parse_answer("don't do it"), Some(false));

        // Ambiguous / questions / caveats
        assert_eq!(parse_answer("sim?"), None);
        assert_eq!(parse_answer("qual horário?"), None);
        assert_eq!(parse_answer("quem vai receber"), None);
        assert_eq!(parse_answer("como funciona isso"), None);
        assert_eq!(parse_answer("quando você manda"), None);
        assert_eq!(parse_answer("onde está salvo"), None);
        assert_eq!(parse_answer("yes, but later"), None);
        assert_eq!(parse_answer("isso aí"), None);
        assert_eq!(parse_answer(""), None);

        // Approvals
        assert_eq!(parse_answer("sim"), Some(true));
        assert_eq!(parse_answer("confirmo"), Some(true));
        assert_eq!(parse_answer("confirmado"), Some(true));
        assert_eq!(parse_answer("autorizo"), Some(true));
        assert_eq!(parse_answer("autorizado"), Some(true));
        assert_eq!(parse_answer("claro"), Some(true));
        assert_eq!(parse_answer("isso mesmo"), Some(true));
        assert_eq!(parse_answer("isso"), Some(true));
        assert_eq!(parse_answer("yes"), Some(true));
        assert_eq!(parse_answer("confirm"), Some(true));
        assert_eq!(parse_answer("sure"), Some(true));
        assert_eq!(parse_answer("go ahead"), Some(true));
        assert_eq!(parse_answer("pode apagar"), Some(true));
        assert_eq!(parse_answer("Emily, pode mandar sim"), Some(true));
        assert_eq!(parse_answer("claro, com certeza"), Some(true));
        assert_eq!(
            parse_answer("sim, pode apagar o evento da Júlia"),
            Some(true)
        );
    }

    #[test]
    fn unrelated_requests_and_an_echoed_question_never_approve() {
        for text in [
            "manda uma mensagem pra Júlia",
            "pode ver a previsão do tempo",
            "hoje o céu está claro",
            "ela disse sim",
            "confirma",
            "você confirma apagar o evento pilates",
            "confirma apagar o evento",
            "pode confirmar",
            "sim, se der tempo",
        ] {
            assert_eq!(parse_answer(text), None, "{text}");
        }
    }
}
