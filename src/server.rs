//! Axum HTTP/SSE v1 server for AgentTalk Gateway.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;

use crate::VERSION;
use crate::adapters::{AgentAdapter, TurnEvent, TurnRequest, build_adapter};
use crate::auth::{
    ApiError, Authenticator, LoginRateLimiter, build_clear_session_cookie, build_session_cookie,
    extract_session_cookie, generate_session_token, hash_session_token, require_channel_access,
    require_same_origin, require_scope, require_session_ownership,
    validate_shared_context_channels, verify_password, verify_password_dummy,
};
use crate::config::{DelegationDepth, GatewayConfig, GeminiBackendKind, TokenPrincipal};
use crate::confirm::{
    ConfirmRegistry, StartTurnOutcome, TapError, TextPendingAction, TextTurnResult, TurnMeta,
    text_question,
};
use crate::policy::{authorize_turn_intent, build_adapter_prompt};
use crate::push::{VapidKeyPair, WebPushSender};
use crate::store::{SessionRecord, SessionStore, WebSessionInsert, WebSessionRecord, random_id};
use crate::voice::coding_dispatch::{CodingDispatchRegistry, parse_phrase_digest};
use crate::voice::documents::{
    DocumentKind, SessionDocuments, unsupported_type_error, upload_too_large_error,
};
use crate::voice::meter::VoiceMeter;
use crate::voice::orchestrator::EngineOrchestrator;

/// Ensures `active_turns` is released even if the turn task panics or its future is dropped.
pub(crate) struct TurnGuard {
    state: Arc<GatewayState>,
    session_id: String,
    turn_id: String,
    active: bool,
}

impl TurnGuard {
    pub(crate) fn new(state: Arc<GatewayState>, session_id: String, turn_id: String) -> Self {
        Self {
            state,
            session_id,
            turn_id,
            active: true,
        }
    }

    pub(crate) fn release(&mut self) {
        if self.active {
            self.active = false;
            self.state.release_turn(&self.session_id, &self.turn_id);
        }
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Clone)]
struct ActiveTurn {
    turn_id: String,
    cancel: CancellationToken,
}

/// Upper bound on concurrent Argon2id password verifications so login floods cannot exhaust
/// the blocking thread pool or RAM.
const MAX_CONCURRENT_ARGON2: usize = 8;

pub struct GatewayState {
    pub config: GatewayConfig,
    pub authenticator: Authenticator,
    pub login_limiter: LoginRateLimiter,
    argon2_semaphore: Arc<Semaphore>,
    pub store: SessionStore,
    pub voice_meter: VoiceMeter,
    pub voice_orchestrator: EngineOrchestrator,
    pub session_documents: SessionDocuments,
    pub coding_dispatch: CodingDispatchRegistry,
    pub confirmations: ConfirmRegistry,
    pub adapters: BTreeMap<String, Arc<dyn AgentAdapter>>,
    /// `None` unless `[web.push]` is enabled and its key loads.
    pub push: Option<WebPushSender>,
    active_turns: Mutex<HashMap<String, ActiveTurn>>,
}

/// The config loader already validated the key, so a failure here (a hand-built test config, a
/// key deleted since) only disables push instead of keeping the gateway from starting.
fn build_push_sender(config: &GatewayConfig) -> Option<WebPushSender> {
    let push = &config.web.push;
    if !push.enabled {
        return None;
    }
    let key_file = push.vapid_private_key_file.as_ref()?;
    let built = VapidKeyPair::load_from_file(key_file).and_then(|pair| {
        WebPushSender::new(pair, push.subject.clone(), push.allow_private_endpoints)
    });
    match built {
        Ok(sender) => Some(sender),
        Err(err) => {
            eprintln!("Web Push disabled: {err}");
            None
        }
    }
}

impl GatewayState {
    pub fn new(config: GatewayConfig) -> rusqlite::Result<Arc<Self>> {
        let store = SessionStore::open(&config.server.state_db)?;
        let voice_meter = VoiceMeter::open(&config.server.state_db)?;
        let voice_orchestrator = EngineOrchestrator::new();
        let session_documents = SessionDocuments::new(config.voice.documents.clone());
        let coding_dispatch = CodingDispatchRegistry::new(&config.voice.coding_dispatch);
        let confirmations = ConfirmRegistry::with_phrase_digest(parse_phrase_digest(
            config.voice.coding_dispatch.magic_phrase_sha256.as_deref(),
        ));
        let authenticator = Authenticator::new(config.tokens.clone());
        let login_limiter = LoginRateLimiter::default();
        let adapters = config
            .agents
            .iter()
            .map(|(name, cfg)| (name.clone(), build_adapter(cfg)))
            .collect();
        let push = build_push_sender(&config);
        Ok(Arc::new(Self {
            config,
            authenticator,
            login_limiter,
            argon2_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_ARGON2)),
            store,
            voice_meter,
            voice_orchestrator,
            session_documents,
            coding_dispatch,
            confirmations,
            adapters,
            push,
            active_turns: Mutex::new(HashMap::new()),
        }))
    }

    pub fn authenticate_cookie_session(
        &self,
        headers: &HeaderMap,
    ) -> Result<(WebSessionRecord, TokenPrincipal), ApiError> {
        let raw_token = extract_session_cookie(headers).ok_or_else(|| {
            ApiError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Missing session cookie.",
            )
        })?;
        let token_hash = hash_session_token(&raw_token);
        let session = self
            .store
            .get_valid_web_session(&token_hash)
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "store_error",
                    e.to_string(),
                )
            })?
            .ok_or_else(|| {
                ApiError::new(
                    StatusCode::UNAUTHORIZED,
                    "unauthorized",
                    "Invalid or expired session.",
                )
            })?;

        let user_cfg = self
            .config
            .web_users
            .iter()
            .find(|u| u.username.eq_ignore_ascii_case(&session.username))
            .ok_or_else(|| {
                ApiError::new(
                    StatusCode::UNAUTHORIZED,
                    "unauthorized",
                    "Web user is no longer configured.",
                )
            })?;
        if session.subject != user_cfg.subject {
            let _ = self
                .store
                .delete_push_subscriptions_for_session(&token_hash);
            let _ = self.store.delete_web_session(&token_hash);
            return Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Session subject no longer matches configured web user.",
            ));
        }
        if !self.config.agents.contains_key(&user_cfg.agent) {
            return Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Session agent is no longer configured.",
            ));
        }

        let principal = TokenPrincipal {
            client_id: format!("web:{}", user_cfg.username),
            subject: user_cfg.subject.clone(),
            display_name: Some(user_cfg.display_name.clone()),
            token: String::new(),
            channel: user_cfg.channel.clone(),
            agent: user_cfg.agent.clone(),
            scopes: user_cfg.scopes.clone(),
            allowed_context_sources: user_cfg.allowed_context_sources.clone(),
            allowed_notify_subjects: vec![],
        };
        Ok((session, principal))
    }

    /// Authenticates either a Bearer token (`Authorization` header) or a valid `agenttalk_session`
    /// web session cookie.
    pub fn authenticate_request(&self, headers: &HeaderMap) -> Result<TokenPrincipal, ApiError> {
        if let Some(auth) = auth_header(headers) {
            return self.authenticator.authenticate(Some(auth));
        }
        if extract_session_cookie(headers).is_some() {
            return self
                .authenticate_cookie_session(headers)
                .map(|(_, principal)| principal);
        }
        self.authenticator.authenticate(None)
    }

    /// Authenticates a state-mutating request (`POST`/`DELETE`) and enforces same-origin headers
    /// when authenticated via session cookie.
    pub fn authenticate_mutating_request(
        &self,
        headers: &HeaderMap,
    ) -> Result<TokenPrincipal, ApiError> {
        let principal = self.authenticate_request(headers)?;
        if auth_header(headers).is_none() {
            require_same_origin(headers, false)?;
        }
        Ok(principal)
    }

    pub fn cancel_all(&self) {
        let active: Vec<ActiveTurn> = {
            let mut guard = self.active_turns.lock().expect("active turns lock");
            guard.drain().map(|(_, v)| v).collect()
        };
        for turn in active {
            turn.cancel.cancel();
        }
        self.confirmations.cancel_all();
    }

    fn get_active_turn(&self, session_id: &str) -> Option<ActiveTurn> {
        let guard = self.active_turns.lock().expect("active turns lock");
        guard.get(session_id).cloned()
    }

    pub(crate) fn acquire_turn_with_token(
        &self,
        session_id: &str,
        turn_id: String,
        cancel: CancellationToken,
    ) -> Result<CancellationToken, ApiError> {
        let mut guard = self.active_turns.lock().expect("active turns lock");
        if guard.contains_key(session_id) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "turn_in_progress",
                "Another turn is already active on this session.",
            ));
        }
        guard.insert(
            session_id.to_string(),
            ActiveTurn {
                turn_id,
                cancel: cancel.clone(),
            },
        );
        Ok(cancel)
    }

    pub(crate) fn acquire_turn(
        &self,
        session_id: &str,
        turn_id: String,
    ) -> Result<CancellationToken, ApiError> {
        self.acquire_turn_with_token(session_id, turn_id, CancellationToken::new())
    }

    pub(crate) fn release_turn(&self, session_id: &str, turn_id: &str) {
        let mut guard = self.active_turns.lock().expect("active turns lock");
        if guard
            .get(session_id)
            .is_some_and(|active| active.turn_id == turn_id)
        {
            guard.remove(session_id);
        }
    }

    fn format_session(
        &self,
        record: &SessionRecord,
        principal: &TokenPrincipal,
        resumed: Option<bool>,
    ) -> Value {
        let adapter = &self.adapters[&record.agent];
        let active_turn_id = self.get_active_turn(&record.session_id).map(|t| t.turn_id);
        let scopes: Vec<&String> = principal.scopes.iter().collect();
        let mut obj = json!({
            "session_id": record.session_id,
            "channel": record.channel,
            "agent": record.agent,
            "status": record.status,
            "title": record.title,
            "supports_interrupt": adapter.supports_interrupt(),
            "scopes": scopes,
            "shared_context_channels": record.shared_context_channels,
            "turn_count": record.turn_count,
            "active_turn_id": active_turn_id,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
        });
        if let Some(r) = resumed {
            obj["resumed"] = json!(r);
        }
        obj
    }
}

pub fn build_router(state: Arc<GatewayState>) -> Router {
    let mut router = Router::new();
    if state.config.web.enabled {
        router = crate::web::add_routes(router);
    }
    router
        .route("/healthz", get(handle_healthz))
        .route("/v1/web/login", post(handle_web_login))
        .route("/v1/web/me", get(handle_web_me))
        .route("/v1/web/logout", post(handle_web_logout))
        .route(
            "/v1/web/messages",
            get(crate::web_api::handle_messages_list).post(crate::web_api::handle_messages_send),
        )
        .route("/v1/notify", post(crate::web_api::handle_notify))
        .route(
            "/v1/web/push/vapid-public-key",
            get(crate::web_api::handle_vapid_public_key),
        )
        .route(
            "/v1/web/push/subscriptions",
            post(crate::web_api::handle_push_subscribe),
        )
        .route(
            "/v1/web/push/subscriptions/{id}",
            delete(crate::web_api::handle_push_unsubscribe),
        )
        .route("/v1/capabilities", get(handle_capabilities))
        .route("/v1/voice/status", get(handle_voice_status))
        .route("/v1/sessions", post(handle_create_or_resume_session))
        .route(
            "/v1/sessions/{session_id}",
            get(handle_get_session).delete(handle_delete_session),
        )
        .route("/v1/sessions/{session_id}/turns", post(handle_turn))
        .route(
            "/v1/sessions/{session_id}/documents",
            post(handle_upload_document),
        )
        .route(
            "/v1/sessions/{session_id}/interrupt",
            post(handle_interrupt),
        )
        .route(
            "/v1/sessions/{session_id}/confirmations/{id}",
            post(handle_confirm_decision),
        )
        .route(
            "/v1/sessions/{session_id}/live",
            get(crate::voice::bridge::handle_live_ws),
        )
        .fallback(handle_not_found)
        .with_state(state)
}

async fn handle_not_found() -> ApiError {
    ApiError::new(StatusCode::NOT_FOUND, "not_found", "Unknown endpoint.")
}

fn auth_header(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
}

fn load_owned_session(
    state: &GatewayState,
    principal: &TokenPrincipal,
    session_id: &str,
) -> Result<SessionRecord, ApiError> {
    let record = state
        .store
        .get_session(session_id)
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found", "Session not found."))?;
    require_session_ownership(principal, &record.subject, &record.channel)?;
    Ok(record)
}

async fn handle_healthz(State(state): State<Arc<GatewayState>>) -> Json<Value> {
    let adapters: Vec<&str> = state
        .config
        .agents
        .values()
        .map(|a| a.adapter.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Json(json!({
        "status": "ok",
        "service": "agenttalk-gateway",
        "version": VERSION,
        "adapters": adapters,
    }))
}

#[derive(Debug, Deserialize)]
struct WebLoginBody {
    username: String,
    password: String,
}

async fn handle_web_login(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<WebLoginBody>,
) -> Result<Response, ApiError> {
    require_same_origin(&headers, false)?;
    let username = body.username.trim().to_string();
    if username.is_empty() || body.password.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "invalid_credentials",
            "Invalid username or password.",
        ));
    }

    if !state.login_limiter.check_and_record(&username) {
        return Err(ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limited",
            "Too many login attempts. Try again in a minute.",
        ));
    }

    let matched_user = state
        .config
        .web_users
        .iter()
        .find(|u| u.username.eq_ignore_ascii_case(&username))
        .cloned();

    let password = body.password;
    let permit = state.argon2_semaphore.acquire().await.map_err(|_| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
            "Authentication service unavailable.",
        )
    })?;
    let verified = match matched_user.as_ref() {
        Some(user) => {
            let hash = user.password_hash.clone();
            tokio::task::spawn_blocking(move || verify_password(&password, &hash))
                .await
                .unwrap_or(false)
        }
        None => {
            let _ = tokio::task::spawn_blocking(move || verify_password_dummy(&password)).await;
            false
        }
    };
    drop(permit);

    let Some(user) = matched_user.filter(|_| verified) else {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "invalid_credentials",
            "Invalid username or password.",
        ));
    };

    let raw_token = generate_session_token();
    let token_hash = hash_session_token(&raw_token);
    let user_agent = headers
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let ttl_days = state.config.web.session_ttl_days;

    let _ = state.store.purge_expired_web_sessions();
    state
        .store
        .create_web_session(WebSessionInsert {
            token_hash: &token_hash,
            username: &user.username,
            display_name: &user.display_name,
            subject: &user.subject,
            agent: &user.agent,
            channel: &user.channel,
            scopes: &user.scopes,
            ttl_days,
            user_agent,
        })
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?;

    let max_age_secs = ttl_days.saturating_mul(86_400);
    let cookie = build_session_cookie(&raw_token, max_age_secs, state.config.web.cookie_secure);

    let mut resp = Json(json!({
        "username": user.username,
        "display_name": user.display_name,
        "subject": user.subject,
        "agent": user.agent,
        "channel": user.channel,
    }))
    .into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().append(header::SET_COOKIE, val);
    }
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(resp)
}

async fn handle_web_me(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let (session, principal) = state.authenticate_cookie_session(&headers)?;
    let username = principal
        .client_id
        .strip_prefix("web:")
        .unwrap_or(&session.username);
    let display_name = principal
        .display_name
        .as_deref()
        .unwrap_or(&session.display_name);
    let mut resp = Json(json!({
        "username": username,
        "display_name": display_name,
        "subject": principal.subject,
        "agent": principal.agent,
        "channel": principal.channel,
        "app_title": state.config.web.app_title,
        "documents": state.session_documents.limits_json(),
        "push_enabled": state.push.is_some(),
    }))
    .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(resp)
}

async fn handle_web_logout(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    require_same_origin(&headers, false)?;
    if let Some(raw_token) = extract_session_cookie(&headers) {
        let token_hash = hash_session_token(&raw_token);
        // A logged-out browser must stop receiving this user's notifications.
        let _ = state
            .store
            .delete_push_subscriptions_for_session(&token_hash);
        state.store.delete_web_session(&token_hash).map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?;
    }
    let clear_cookie = build_clear_session_cookie(state.config.web.cookie_secure);
    let mut resp = Json(json!({ "ok": true })).into_response();
    if let Ok(val) = HeaderValue::from_str(&clear_cookie) {
        resp.headers_mut().append(header::SET_COOKIE, val);
    }
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(resp)
}

async fn handle_capabilities(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = state.authenticate_request(&headers)?;
    let adapter = &state.adapters[&principal.agent];
    let scopes: Vec<&String> = principal.scopes.iter().collect();
    Ok(Json(json!({
        "version": "v1",
        "channel": principal.channel,
        "agent": principal.agent,
        "scopes": scopes,
        "features": {
            "streaming_sse": true,
            "live_ws": true,
            "interrupt": adapter.supports_interrupt(),
            "resume": true,
            "personal_read": principal.has_scope("personal:read"),
            "shared_context": principal.has_scope("context:share") && !principal.allowed_context_sources.is_empty(),
        },
    })))
}

async fn handle_voice_status(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = state.authenticate_request(&headers)?;
    require_scope(&principal, "session:chat", None)?;

    let agent_cfg = &state.config.agents[&principal.agent];
    let voice_cfg = &state.config.voice;
    let effective_order: Vec<&str> = agent_cfg
        .voice
        .engine_order
        .as_ref()
        .unwrap_or(&voice_cfg.engine_order)
        .iter()
        .map(|e| e.as_str())
        .collect();

    let now = chrono::Utc::now();
    let vertex_spend = state
        .voice_meter
        .gemini_backend_spend_at(
            GeminiBackendKind::Vertex,
            &voice_cfg.gemini.vertex.budget,
            now,
        )
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?;
    let ai_studio_spend = state
        .voice_meter
        .gemini_backend_spend_at(
            GeminiBackendKind::AiStudio,
            &voice_cfg.gemini.ai_studio.budget,
            now,
        )
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?;
    let selected_gemini = state
        .voice_meter
        .select_gemini_backend_at(&voice_cfg.gemini, now)
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?;

    let gemini_monthly_spent_usd =
        state
            .voice_meter
            .gemini_monthly_spent_usd_at(now)
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "store_error",
                    e.to_string(),
                )
            })?;
    let gemini_monthly_period_key = crate::voice::meter::month_utc_key(now);
    let mut gemini_total_remaining_usd = 0.0;
    if voice_cfg.gemini.vertex.enabled && voice_cfg.gemini.vertex.is_configured() {
        gemini_total_remaining_usd += vertex_spend.remaining_usd;
    }
    if voice_cfg.gemini.ai_studio.enabled && voice_cfg.gemini.ai_studio.is_configured() {
        gemini_total_remaining_usd += ai_studio_spend.remaining_usd;
    }
    let gemini_total_remaining_usd = (gemini_total_remaining_usd * 10_000.0).round() / 10_000.0;

    let codex_usage = state.voice_meter.codex_voice_usage_at(now).map_err(|e| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "store_error",
            e.to_string(),
        )
    })?;
    let codex_configured =
        voice_cfg.codex_live.enabled && !voice_cfg.codex_live.codex_bin.is_empty();
    let mut codex_rate_limits = state.voice_meter.cached_codex_rate_limits();
    let stale_limits = match &codex_rate_limits {
        None => true,
        Some(snap) => snap
            .fetched_at_epoch_secs
            .map(|ts| now.timestamp() - ts > 120)
            .unwrap_or(true),
    };
    if codex_configured
        && stale_limits
        && let Some(fresh) =
            crate::voice::codex_live::probe_codex_rate_limits(&voice_cfg.codex_live).await
    {
        state.voice_meter.update_codex_rate_limits(fresh.clone());
        codex_rate_limits = Some(fresh);
    }
    let cooldowns = state.voice_orchestrator.active_cooldowns_secs();

    Ok(Json(json!({
        "agent": principal.agent,
        "default_language": voice_cfg.default_language,
        "engine_order": effective_order,
        "allow_cloud_personal": agent_cfg.voice.allow_cloud_personal,
        "cooldowns_secs": cooldowns,
        "engines": {
            "gemini-live": {
                "enabled": voice_cfg.gemini.enabled,
                "backend_order": voice_cfg.gemini.backend_order.iter().map(|b| b.as_str()).collect::<Vec<_>>(),
                "selected_backend": selected_gemini.as_ref().map(|(b, _)| b.as_str()),
                "monthly_period_key": gemini_monthly_period_key,
                "monthly_spent_usd": gemini_monthly_spent_usd,
                "total_remaining_usd": gemini_total_remaining_usd,
                "backends": {
                    "vertex": {
                        "enabled": voice_cfg.gemini.vertex.enabled,
                        "configured": voice_cfg.gemini.vertex.is_configured(),
                        "location": voice_cfg.gemini.vertex.location,
                        "model": voice_cfg.gemini.vertex.model,
                        "spend": vertex_spend,
                    },
                    "ai-studio": {
                        "enabled": voice_cfg.gemini.ai_studio.enabled,
                        "configured": voice_cfg.gemini.ai_studio.is_configured(),
                        "model": voice_cfg.gemini.ai_studio.model,
                        "spend": ai_studio_spend,
                    }
                }
            },
            "gpt-live-subscription": {
                "enabled": voice_cfg.codex_live.enabled,
                "configured": codex_configured,
                "transport": voice_cfg.codex_live.transport.as_str(),
                "codex_home_isolated": voice_cfg.codex_live.codex_home.is_some(),
                "max_weekly_quota_pct": voice_cfg.codex_live.max_weekly_quota_pct,
                "max_5h_voice_minutes": voice_cfg.codex_live.max_5h_voice_minutes,
                "usage": codex_usage,
                "rate_limits": codex_rate_limits,
            },
            "local-cascade": {
                "enabled": true,
                "available": true,
            }
        }
    })))
}

#[derive(Debug, Default, Deserialize)]
struct SharedContextBody {
    #[serde(default)]
    from_channels: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct SessionRequestBody {
    channel: Option<String>,
    session_id: Option<String>,
    #[serde(default)]
    resume: bool,
    title: Option<String>,
    #[serde(default)]
    shared_context: SharedContextBody,
}

async fn handle_create_or_resume_session(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Option<Json<SessionRequestBody>>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let principal = state.authenticate_mutating_request(&headers)?;
    require_scope(&principal, "session:chat", None)?;
    let req = body.map(|Json(v)| v).unwrap_or_default();

    let channel = require_channel_access(&principal, req.channel.as_deref())?;
    let shared_channels =
        validate_shared_context_channels(&principal, &req.shared_context.from_channels)?;

    let wants_resume = req.resume
        || req
            .session_id
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());

    if wants_resume {
        let sid = req
            .session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "bad_request",
                    "'session_id' is required when resume is true.",
                )
            })?;
        let mut existing = load_owned_session(&state, &principal, sid)?;
        if existing.status != "active" {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "session_closed",
                "Cannot resume a closed session.",
            ));
        }
        if !shared_channels.is_empty() {
            existing = state
                .store
                .update_shared_context_channels(&existing.session_id, &shared_channels)
                .map_err(|e| {
                    ApiError::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "store_error",
                        e.to_string(),
                    )
                })?;
        }
        return Ok((
            StatusCode::OK,
            Json(state.format_session(&existing, &principal, Some(true))),
        ));
    }

    let title: String = req
        .title
        .unwrap_or_default()
        .trim()
        .chars()
        .take(120)
        .collect();
    let record = state
        .store
        .create_session(
            &principal.subject,
            &channel,
            &principal.agent,
            &title,
            &shared_channels,
        )
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "store_error",
                e.to_string(),
            )
        })?;

    Ok((
        StatusCode::CREATED,
        Json(state.format_session(&record, &principal, Some(false))),
    ))
}

async fn handle_get_session(
    State(state): State<Arc<GatewayState>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = state.authenticate_request(&headers)?;
    require_scope(&principal, "session:chat", None)?;
    let record = load_owned_session(&state, &principal, &session_id)?;
    Ok(Json(state.format_session(&record, &principal, None)))
}

async fn handle_delete_session(
    State(state): State<Arc<GatewayState>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = state.authenticate_mutating_request(&headers)?;
    require_scope(&principal, "session:chat", None)?;
    let record = load_owned_session(&state, &principal, &session_id)?;
    if let Some(active) = state.get_active_turn(&record.session_id) {
        active.cancel.cancel();
    }
    state.confirmations.close_session(&record.session_id);
    state.store.close_session(&record.session_id).map_err(|e| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "store_error",
            e.to_string(),
        )
    })?;
    Ok(Json(json!({
        "session_id": record.session_id,
        "status": "closed",
    })))
}

#[derive(Debug, Default, Deserialize)]
struct InterruptBody {
    turn_id: Option<String>,
    #[allow(dead_code)]
    reason: Option<String>,
}

async fn handle_interrupt(
    State(state): State<Arc<GatewayState>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
    body: Option<Json<InterruptBody>>,
) -> Result<Json<Value>, ApiError> {
    let principal = state.authenticate_mutating_request(&headers)?;
    require_scope(&principal, "session:interrupt", None)?;
    let record = load_owned_session(&state, &principal, &session_id)?;
    let adapter = &state.adapters[&record.agent];

    if !adapter.supports_interrupt() {
        return Err(ApiError::new(
            StatusCode::NOT_IMPLEMENTED,
            "interrupt_not_supported",
            "Active adapter does not support turn interruption.",
        )
        .with_supported(false));
    }

    let req = body.map(|Json(v)| v).unwrap_or_default();
    let wanted = req.turn_id.as_deref().filter(|s| !s.is_empty());
    // A turn waiting for a confirmation, or running after one, no longer holds the turn lock.
    let confirming = state.confirmations.active_turn_id(&record.session_id);
    let active = state.get_active_turn(&record.session_id);
    if let Some(turn_id) = confirming
        && wanted.is_none_or(|w| w == turn_id || active.as_ref().is_some_and(|a| a.turn_id == w))
    {
        state.confirmations.cancel_session(&record.session_id);
        return Ok(Json(json!({
            "session_id": record.session_id,
            "turn_id": turn_id,
            "interrupted": true,
            "supported": true,
            "status": "interrupted",
        })));
    }
    let Some(active) = active else {
        return Ok(Json(json!({
            "session_id": record.session_id,
            "turn_id": Value::Null,
            "interrupted": false,
            "supported": true,
            "status": "idle",
        })));
    };

    if let Some(requested_id) = wanted
        && requested_id != active.turn_id
    {
        return Ok(Json(json!({
            "session_id": record.session_id,
            "turn_id": active.turn_id,
            "interrupted": false,
            "supported": true,
            "status": "idle",
        })));
    }

    active.cancel.cancel();
    Ok(Json(json!({
        "session_id": record.session_id,
        "turn_id": active.turn_id,
        "interrupted": true,
        "supported": true,
        "status": "interrupted",
    })))
}

#[derive(Debug, Deserialize)]
struct ConfirmDecisionBody {
    approve: bool,
}

/// `POST /v1/sessions/{session_id}/confirmations/{id}`: explicit human approval from the web
/// app. Restricted to cookie sessions with same-origin headers and session ownership; bearer
/// tokens are always rejected so an automation client cannot self-approve.
async fn handle_confirm_decision(
    State(state): State<Arc<GatewayState>>,
    Path((session_id, id)): Path<(String, String)>,
    headers: HeaderMap,
    Json(body): Json<ConfirmDecisionBody>,
) -> Result<Response, ApiError> {
    if auth_header(&headers).is_some() {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "forbidden",
            "Confirmation endpoint requires a web session cookie, not a bearer token.",
        ));
    }
    let (_session, principal) = state.authenticate_cookie_session(&headers)?;
    require_same_origin(&headers, false)?;
    require_scope(&principal, "session:chat", None)?;
    let record = load_owned_session(&state, &principal, &session_id)?;

    match state
        .confirmations
        .resolve_by_tap(&record.session_id, &id, body.approve)
    {
        Ok(()) => {
            let mut resp = Json(json!({
                "id": id,
                "approved": body.approve,
                "by": "tap",
            }))
            .into_response();
            resp.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            Ok(resp)
        }
        Err(TapError::NotFound) => Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "Confirmation not found.",
        )),
        Err(TapError::AlreadyDecided) => Err(ApiError::new(
            StatusCode::CONFLICT,
            "already_decided",
            "Confirmation was already decided.",
        )),
    }
}

/// Decodes percent-escapes as `encodeURIComponent` produces them. An invalid escape or non-UTF-8
/// byte makes the whole name unusable rather than being silently repaired.
fn percent_decode_utf8(encoded: &str) -> Option<String> {
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes.get(i + 1..i + 3)?;
            let hi = (hex[0] as char).to_digit(16)?;
            let lo = (hex[1] as char).to_digit(16)?;
            out.push((hi * 16 + lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// The name the client gave a file, read from `Content-Disposition`. `filename*=` (RFC 5987,
/// UTF-8 percent-encoded) carries any Unicode name; a plain `filename=` is accepted as fallback.
/// It is a label only: `documents::display_name` reduces it further and it never touches the
/// filesystem.
fn upload_filename(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(header::CONTENT_DISPOSITION)?.to_str().ok()?;
    for param in value.split(';').skip(1) {
        let Some((key, raw)) = param.trim().split_once('=') else {
            continue;
        };
        let raw = raw.trim().trim_matches('"');
        let decoded = match key.trim() {
            k if k.eq_ignore_ascii_case("filename*") => {
                // charset'language'percent-encoded
                let mut parts = raw.splitn(3, '\'');
                let charset = parts.next()?;
                let _language = parts.next();
                let encoded = parts.next()?;
                if !charset.eq_ignore_ascii_case("utf-8") && !charset.eq_ignore_ascii_case("utf8") {
                    return None;
                }
                percent_decode_utf8(encoded)?
            }
            k if k.eq_ignore_ascii_case("filename") => raw.to_string(),
            _ => continue,
        };
        if !decoded.trim().is_empty() {
            return Some(decoded);
        }
    }
    None
}

/// Reads a request body up to `limit` bytes. Anything beyond is refused without being buffered,
/// so a missing or lying `Content-Length` cannot turn into unbounded memory.
async fn read_bounded_body(body: Body, limit: usize) -> Result<Vec<u8>, ApiError> {
    let mut stream = body.into_data_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "bad_request",
                "Could not read the request body.",
            )
        })?;
        if buf.len() + chunk.len() > limit {
            return Err(upload_too_large_error(limit));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// `POST /v1/sessions/{session_id}/documents`: attaches one TXT/MD/PDF document to the session's
/// active live voice call. The body is the raw file; its name travels in `Content-Disposition`.
///
/// The caller must own the session, a live bridge must be running on it, and a cookie-authenticated
/// browser must be same-origin. Size, type and per-call file-count limits are enforced before any
/// text is kept, and nothing is written to disk.
async fn handle_upload_document(
    State(state): State<Arc<GatewayState>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ApiError> {
    let principal = state.authenticate_mutating_request(&headers)?;
    require_scope(&principal, "session:chat", None)?;
    let record = load_owned_session(&state, &principal, &session_id)?;
    if record.status != "active" {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "session_closed",
            "Session is closed.",
        ));
    }

    let max_upload_bytes = state.session_documents.limits().max_upload_bytes;
    if let Some(len) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        && len > max_upload_bytes as u64
    {
        return Err(upload_too_large_error(max_upload_bytes));
    }

    // Refused before the body is read: without a live call there is no reason to accept bytes.
    state
        .session_documents
        .require_active(&record.session_id, &principal)?;
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    let filename = upload_filename(&headers).unwrap_or_default();
    let kind = DocumentKind::detect(&filename, content_type).ok_or_else(unsupported_type_error)?;
    let reservation = state
        .session_documents
        .reserve(&record.session_id, &principal)?;
    let bytes = read_bounded_body(body, max_upload_bytes).await?;
    let attached = reservation.attach(kind, &filename, bytes).await?;

    let mut resp = (StatusCode::CREATED, Json(attached.to_json())).into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(resp)
}

#[derive(Debug, Deserialize)]
struct TurnBody {
    text: String,
    #[serde(default = "default_intent")]
    intent: String,
    #[serde(default)]
    stream: bool,
    #[allow(dead_code)]
    client_turn_id: Option<String>,
}

fn default_intent() -> String {
    "auto".into()
}

async fn handle_turn(
    State(state): State<Arc<GatewayState>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<TurnBody>,
) -> Result<Response, ApiError> {
    let principal = state.authenticate_mutating_request(&headers)?;
    require_scope(&principal, "session:chat", None)?;
    let record = load_owned_session(&state, &principal, &session_id)?;
    if record.status != "active" {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "session_closed",
            "Session is closed.",
        ));
    }

    let user_text = body.text.trim().to_string();
    if user_text.is_empty() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "'text' must be a non-empty string.",
        ));
    }

    let sensitivity = authorize_turn_intent(&principal, &user_text, &body.intent)?;
    let accept_sse = headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains("text/event-stream"));
    let wants_stream = body.stream || accept_sse;

    let shared_excerpts = if record.shared_context_channels.is_empty() {
        Vec::new()
    } else {
        let allowed =
            validate_shared_context_channels(&principal, &record.shared_context_channels)?;
        state
            .store
            .get_authorized_context_excerpts(
                &principal.subject,
                &allowed,
                principal.has_scope("personal:read"),
                3,
            )
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "store_error",
                    e.to_string(),
                )
            })?
    };

    let agent_cfg = &state.config.agents[&record.agent];
    let effective_text = if principal.token.is_empty() && principal.client_id.starts_with("web:") {
        let display = principal
            .display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let label = match display {
            Some(name) if !name.eq_ignore_ascii_case(&principal.subject) => {
                format!("{name} (subject: {})", principal.subject)
            }
            Some(name) => name.to_string(),
            None => principal.subject.clone(),
        };
        format!(
            "[Falante autenticado: {label}. Sessão PWA autenticada por login pessoal.]\n\n{user_text}"
        )
    } else {
        user_text.clone()
    };
    let prompt = build_adapter_prompt(
        &effective_text,
        sensitivity,
        agent_cfg.read_only_guardrail,
        &shared_excerpts,
    );

    let turn_id = random_id("turn");
    let cancel = state.acquire_turn(&record.session_id, turn_id.clone())?;
    let adapter = Arc::clone(&state.adapters[&record.agent]);

    let request = TurnRequest {
        turn_id: turn_id.clone(),
        session_id: record.session_id.clone(),
        channel: record.channel.clone(),
        prompt,
        raw_user_text: user_text,
        sensitivity,
        backend_session_id: record.backend_session_id.clone(),
        timeout_seconds: state.config.server.turn_timeout_seconds,
        depth: DelegationDepth::Quick,
        confirm: None,
    };

    if wants_stream {
        Ok(
            execute_streaming_turn(state, principal, record, adapter, request, cancel)
                .into_response(),
        )
    } else {
        // Spawn so a dropped HTTP connection cannot wedge `active_turns` or drop turn recording.
        let json_resp = tokio::spawn(execute_json_turn(
            state, principal, record, adapter, request, cancel,
        ))
        .await
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "turn_task_failed",
                format!("Turn task failed: {e}"),
            )
        })??;
        Ok(json_resp.into_response())
    }
}

enum TextTurnOutcome {
    Finished {
        turn_id: String,
        status: &'static str,
        text: String,
        sensitivity: &'static str,
        interrupted: bool,
        duration_ms: u64,
        /// True when the response text came from the confirmation flow (no prior `text.delta`).
        needs_delta: bool,
    },
    Error(crate::adapters::AdapterError),
}

/// Shared execution path for text turns: `handle_messages_send`, JSON `/turns`, and SSE `/turns`.
#[allow(clippy::too_many_arguments)]
async fn execute_text_turn(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    record: SessionRecord,
    adapter: Arc<dyn AgentAdapter>,
    mut request: TurnRequest,
    run_cancel: CancellationToken,
    caller_cancel: CancellationToken,
    events_tx: Option<mpsc::Sender<TurnEvent>>,
) -> TextTurnOutcome {
    let mut turn_guard = TurnGuard::new(
        Arc::clone(&state),
        record.session_id.clone(),
        request.turn_id.clone(),
    );
    let started = Instant::now();
    let language = state.config.voice.default_language.clone();
    let caller_is_web = CodingDispatchRegistry::is_web_session(&principal);

    match state
        .confirmations
        .handle_text_pending(
            &record.session_id,
            &request.raw_user_text,
            caller_is_web,
            &language,
            caller_cancel.clone(),
        )
        .await
    {
        TextPendingAction::ProceedNewTurn => {
            // A tapped confirmation may have just finalized a brand-new Hermes session id.
            if let Ok(Some(fresh)) = state.store.get_session(&record.session_id)
                && fresh.backend_session_id.is_some()
            {
                request.backend_session_id = fresh.backend_session_id;
            }
        }
        TextPendingAction::Handled(res) => {
            turn_guard.release();
            return match res {
                TextTurnResult::Completed(done) => TextTurnOutcome::Finished {
                    turn_id: request.turn_id,
                    status: done.result.status,
                    text: done.result.text,
                    sensitivity: request.sensitivity.as_str(),
                    interrupted: done.result.interrupted,
                    duration_ms: started.elapsed().as_millis() as u64,
                    needs_delta: true,
                },
                TextTurnResult::NeedsConfirmation { description, .. } => {
                    TextTurnOutcome::Finished {
                        turn_id: request.turn_id,
                        status: "needs_confirmation",
                        text: text_question(&description, &language),
                        sensitivity: request.sensitivity.as_str(),
                        interrupted: false,
                        duration_ms: started.elapsed().as_millis() as u64,
                        needs_delta: true,
                    }
                }
                TextTurnResult::Error(err) => TextTurnOutcome::Error(err),
            };
        }
    }

    let meta = TurnMeta {
        turn_id: request.turn_id.clone(),
        session_id: record.session_id.clone(),
        subject: principal.subject.clone(),
        channel: record.channel.clone(),
        user_text: request.raw_user_text.clone(),
        sensitivity: request.sensitivity,
        started,
        caller_is_web,
        voice_documents: None,
        voice_format: None,
    };

    let outcome = state
        .confirmations
        .start_turn(
            Arc::clone(&state),
            adapter,
            request.clone(),
            run_cancel,
            caller_cancel,
            events_tx,
            meta,
        )
        .await;
    turn_guard.release();

    match outcome {
        StartTurnOutcome::Finished(Ok(done)) => TextTurnOutcome::Finished {
            turn_id: done.turn_id,
            status: done.result.status,
            text: done.result.text,
            sensitivity: done.sensitivity.as_str(),
            interrupted: done.result.interrupted,
            duration_ms: done.duration_ms,
            needs_delta: false,
        },
        StartTurnOutcome::Finished(Err(err)) => TextTurnOutcome::Error(err),
        StartTurnOutcome::NeedsConfirmation { description, .. } => TextTurnOutcome::Finished {
            turn_id: request.turn_id,
            status: "needs_confirmation",
            text: text_question(&description, &language),
            sensitivity: request.sensitivity.as_str(),
            interrupted: false,
            duration_ms: started.elapsed().as_millis() as u64,
            needs_delta: true,
        },
    }
}

pub(crate) async fn execute_json_turn(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    record: SessionRecord,
    adapter: Arc<dyn AgentAdapter>,
    request: TurnRequest,
    cancel: CancellationToken,
) -> Result<Json<Value>, ApiError> {
    let caller_cancel = cancel.clone();
    match execute_text_turn(
        state,
        principal,
        record.clone(),
        adapter,
        request,
        cancel,
        caller_cancel,
        None,
    )
    .await
    {
        TextTurnOutcome::Finished {
            turn_id,
            status,
            text,
            sensitivity,
            interrupted,
            duration_ms,
            ..
        } => Ok(Json(json!({
            "turn_id": turn_id,
            "session_id": record.session_id,
            "status": status,
            "text": text,
            "sensitivity": sensitivity,
            "interrupted": interrupted,
            "duration_ms": duration_ms,
        }))),
        TextTurnOutcome::Error(err) => Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "adapter_error",
            err.0,
        )),
    }
}

fn sse_event(name: &str, payload: &Value) -> Result<Event, Infallible> {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".into());
    Ok(Event::default().event(name).data(data))
}

fn execute_streaming_turn(
    state: Arc<GatewayState>,
    principal: TokenPrincipal,
    record: SessionRecord,
    adapter: Arc<dyn AgentAdapter>,
    request: TurnRequest,
    cancel: CancellationToken,
) -> impl IntoResponse {
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let _ = sse_tx
            .send(sse_event(
                "turn.started",
                &json!({
                    "turn_id": request.turn_id,
                    "session_id": record.session_id,
                    "sensitivity": request.sensitivity.as_str(),
                }),
            ))
            .await;

        let (ev_tx, mut ev_rx) = mpsc::channel::<TurnEvent>(64);
        let caller_cancel = CancellationToken::new();
        // Also cancel if the SSE client disconnects before any event arrives.
        let closed_tx = sse_tx.clone();
        let closed_cancel = caller_cancel.clone();
        let close_watch = tokio::spawn(async move {
            closed_tx.closed().await;
            closed_cancel.cancel();
        });
        let forward_tx = sse_tx.clone();
        let forward_turn_id = request.turn_id.clone();
        let forward_cancel = caller_cancel.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(ev) = ev_rx.recv().await {
                let mut payload = ev.payload;
                if let Value::Object(ref mut map) = payload {
                    map.insert("turn_id".into(), json!(forward_turn_id));
                }
                if forward_tx
                    .send(sse_event(ev.event_type, &payload))
                    .await
                    .is_err()
                {
                    forward_cancel.cancel();
                    break;
                }
            }
        });

        let turn_id_for_err = request.turn_id.clone();
        let outcome = execute_text_turn(
            state,
            principal,
            record.clone(),
            adapter,
            request,
            cancel,
            caller_cancel,
            Some(ev_tx),
        )
        .await;
        close_watch.abort();

        match outcome {
            TextTurnOutcome::Finished {
                turn_id,
                status,
                text,
                sensitivity,
                interrupted,
                duration_ms,
                needs_delta,
            } => {
                if status == "needs_confirmation" {
                    // The background run still owns `ev_tx`; do not wait for it before returning.
                    forwarder.abort();
                } else {
                    let _ = forwarder.await;
                }
                if needs_delta && !text.is_empty() {
                    let _ = sse_tx
                        .send(sse_event(
                            "text.delta",
                            &json!({ "turn_id": turn_id, "text": text }),
                        ))
                        .await;
                }
                let terminal = if interrupted {
                    "turn.interrupted"
                } else {
                    "turn.completed"
                };
                let _ = sse_tx
                    .send(sse_event(
                        terminal,
                        &json!({
                            "turn_id": turn_id,
                            "session_id": record.session_id,
                            "status": status,
                            "text": text,
                            "sensitivity": sensitivity,
                            "interrupted": interrupted,
                            "duration_ms": duration_ms,
                        }),
                    ))
                    .await;
            }
            TextTurnOutcome::Error(err) => {
                let _ = forwarder.await;
                let _ = sse_tx
                    .send(sse_event(
                        "turn.error",
                        &json!({
                            "turn_id": turn_id_for_err,
                            "code": "adapter_error",
                            "message": err.0,
                        }),
                    ))
                    .await;
            }
        }
    });

    Sse::new(ReceiverStream::new(sse_rx)).keep_alive(KeepAlive::default())
}
