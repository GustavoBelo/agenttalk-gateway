//! Endpoints behind the PWA: Web Push subscriptions, the persistent text inbox and the
//! bearer-token `/v1/notify` that lets an agent drop a message (with cards) into it.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::future::join_all;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::adapters::TurnRequest;
use crate::auth::{
    ApiError, extract_session_cookie, hash_session_token, require_notify_subject,
    require_same_origin, require_scope,
};
use crate::cards::{LinkCard, validate_cards};
use crate::config::DelegationDepth;
use crate::policy::{authorize_turn_intent, build_adapter_prompt};
use crate::push::{PushSendOutcome, validate_push_endpoint_resolved, validate_subscription_keys};
use crate::server::{GatewayState, execute_json_turn};
use crate::store::{PushSubscriptionInsert, WebMessageRecord, random_id};

const MAX_ENDPOINT_LEN: usize = 2048;

pub(crate) fn store_error(err: rusqlite::Error) -> ApiError {
    ApiError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "store_error",
        err.to_string(),
    )
}

fn no_store(mut resp: Response) -> Response {
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

fn require_push(state: &GatewayState) -> Result<&crate::push::WebPushSender, ApiError> {
    state.push.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "push_disabled",
            "Web Push is not enabled on this gateway.",
        )
    })
}

pub async fn handle_vapid_public_key(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    state.authenticate_cookie_session(&headers)?;
    let sender = require_push(&state)?;
    Ok(no_store(
        Json(json!({ "public_key": sender.public_key_b64() })).into_response(),
    ))
}

#[derive(Debug, Deserialize)]
pub struct SubscriptionKeys {
    p256dh: String,
    auth: String,
}

/// The shape of the browser's `PushSubscription.toJSON()`.
#[derive(Debug, Deserialize)]
pub struct SubscribeBody {
    endpoint: String,
    keys: SubscriptionKeys,
}

pub async fn handle_push_subscribe(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<SubscribeBody>,
) -> Result<Response, ApiError> {
    let (session, _principal) = state.authenticate_cookie_session(&headers)?;
    require_same_origin(&headers, false)?;
    require_push(&state)?;

    let endpoint = body.endpoint.trim();
    let bad = |msg: String| ApiError::new(StatusCode::BAD_REQUEST, "invalid_subscription", msg);
    if endpoint.len() > MAX_ENDPOINT_LEN {
        return Err(bad("push subscription endpoint is too long".into()));
    }
    // Public HTTPS push services only, with DNS resolved up front so internal targets cannot be
    // stored or probed.
    validate_push_endpoint_resolved(endpoint, state.config.web.push.allow_private_endpoints)
        .await
        .map_err(|e| bad(e.to_string()))?;
    validate_subscription_keys(&body.keys.p256dh, &body.keys.auth)
        .map_err(|e| bad(e.to_string()))?;

    let token_hash = extract_session_cookie(&headers)
        .map(|t| hash_session_token(&t))
        .unwrap_or_default();
    let user_agent = headers
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .chars()
        .take(200)
        .collect::<String>();
    let record = state
        .store
        .upsert_push_subscription(PushSubscriptionInsert {
            subject: &session.subject,
            endpoint,
            p256dh: body.keys.p256dh.trim(),
            auth: body.keys.auth.trim(),
            session_token_hash: &token_hash,
            user_agent: &user_agent,
        })
        .map_err(store_error)?;

    let mut resp =
        Json(json!({ "id": record.id, "created_at": record.created_at })).into_response();
    *resp.status_mut() = StatusCode::CREATED;
    Ok(no_store(resp))
}

pub async fn handle_push_unsubscribe(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let (session, _principal) = state.authenticate_cookie_session(&headers)?;
    require_same_origin(&headers, false)?;
    // Scoped by subject: another user's subscription id looks exactly like an unknown one.
    let deleted = state
        .store
        .delete_push_subscription(&session.subject, &id)
        .map_err(store_error)?;
    if !deleted {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "Subscription not found.",
        ));
    }
    Ok(no_store(Json(json!({ "ok": true })).into_response()))
}

// ---- text inbox ---------------------------------------------------------------------------

/// Title of the session that backs the text inbox, so the agent keeps one running thread.
const TEXT_SESSION_TITLE: &str = "web-text";
const MAX_MESSAGE_CHARS: usize = 8000;
const DEFAULT_LIST_LIMIT: usize = 50;
const MAX_LIST_LIMIT: usize = 200;
const PUSH_BODY_CHARS: usize = 140;

pub fn message_json(m: &WebMessageRecord) -> Value {
    let cards: Value = serde_json::from_str(&m.cards_json).unwrap_or_else(|_| json!([]));
    json!({
        "id": m.id,
        "agent": m.agent,
        "role": m.role,
        "body": m.body,
        "cards": cards,
        "created_at": m.created_at,
    })
}

#[derive(Debug, Deserialize)]
pub struct ListQuery {
    limit: Option<usize>,
    after: Option<String>,
}

pub async fn handle_messages_list(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Query(q): Query<ListQuery>,
) -> Result<Response, ApiError> {
    let (session, _principal) = state.authenticate_cookie_session(&headers)?;
    let limit = q
        .limit
        .unwrap_or(DEFAULT_LIST_LIMIT)
        .clamp(1, MAX_LIST_LIMIT);
    let messages = state
        .store
        .list_web_messages(&session.subject, limit, q.after.as_deref())
        .map_err(store_error)?;
    let list: Vec<Value> = messages.iter().map(message_json).collect();
    Ok(no_store(Json(json!({ "messages": list })).into_response()))
}

#[derive(Debug, Deserialize)]
pub struct SendMessageBody {
    text: String,
}

fn bad_request(msg: impl Into<String>) -> ApiError {
    ApiError::new(StatusCode::BAD_REQUEST, "bad_request", msg)
}

/// Sends a text message to the logged-in user's agent and stores both sides in the inbox, so
/// the PWA works with the keyboard as well as with the microphone.
pub async fn handle_messages_send(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<SendMessageBody>,
) -> Result<Response, ApiError> {
    let (session, principal) = state.authenticate_cookie_session(&headers)?;
    require_same_origin(&headers, false)?;
    require_scope(&principal, "session:chat", None)?;
    let text = body.text.trim().to_string();
    if text.is_empty() || text.chars().count() > MAX_MESSAGE_CHARS {
        return Err(bad_request(format!(
            "'text' must be 1-{MAX_MESSAGE_CHARS} characters."
        )));
    }
    let sensitivity = authorize_turn_intent(&principal, &text, "auto")?;

    let record = match state
        .store
        .find_active_session_by_title(
            &principal.subject,
            &principal.channel,
            &principal.agent,
            TEXT_SESSION_TITLE,
        )
        .map_err(store_error)?
    {
        Some(r) => r,
        None => state
            .store
            .create_session(
                &principal.subject,
                &principal.channel,
                &principal.agent,
                TEXT_SESSION_TITLE,
                &[],
            )
            .map_err(store_error)?,
    };

    let agent_cfg = &state.config.agents[&record.agent];
    let prompt = build_adapter_prompt(&text, sensitivity, agent_cfg.read_only_guardrail, &[]);
    let turn_id = random_id("turn");
    let cancel = state.acquire_turn(&record.session_id, turn_id.clone())?;
    let adapter = Arc::clone(&state.adapters[&record.agent]);
    let request = TurnRequest {
        turn_id,
        session_id: record.session_id.clone(),
        channel: record.channel.clone(),
        prompt,
        raw_user_text: text.clone(),
        sensitivity,
        backend_session_id: record.backend_session_id.clone(),
        timeout_seconds: state.config.server.turn_timeout_seconds,
        depth: DelegationDepth::Quick,
        confirm: None,
    };

    let user_msg = state
        .store
        .insert_web_message(&session.subject, &record.agent, "user", &text, "[]")
        .map_err(store_error)?;
    // Run the turn and inbox persistence in a spawned task so a dropped phone connection neither
    // wedges `active_turns` nor drops the assistant's reply from the inbox.
    let subject = session.subject.clone();
    let agent_name = record.agent.clone();
    let state_for_task = state.clone();
    let reply = tokio::spawn(async move {
        let Json(turn) = execute_json_turn(
            state_for_task.clone(),
            principal,
            record,
            adapter,
            request,
            cancel,
        )
        .await?;
        let reply_text = turn["text"].as_str().unwrap_or_default().trim().to_string();
        let reply_text = if reply_text.is_empty() {
            "(sem resposta)".to_string()
        } else {
            reply_text
        };
        state_for_task
            .store
            .insert_web_message(&subject, &agent_name, "assistant", &reply_text, "[]")
            .map_err(store_error)
    })
    .await
    .map_err(|e| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "turn_task_failed",
            format!("Message turn task failed: {e}"),
        )
    })??;
    Ok(no_store(
        Json(json!({ "user": message_json(&user_msg), "reply": message_json(&reply) }))
            .into_response(),
    ))
}

// ---- /v1/notify ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct NotifyBody {
    text: String,
    /// Notification title; defaults to the web app title.
    title: Option<String>,
    #[serde(default)]
    cards: Vec<LinkCard>,
    /// Another web user's subject. Only subjects configured as web users are accepted.
    subject: Option<String>,
}

fn push_payload(title: &str, text: &str, msg_id: &str) -> Vec<u8> {
    let mut preview: String = text.chars().take(PUSH_BODY_CHARS).collect();
    if text.chars().count() > PUSH_BODY_CHARS {
        preview.push('…');
    }
    serde_json::to_vec(&json!({
        "title": title,
        "body": preview,
        "message_id": msg_id,
        "url": "/?tab=messages",
    }))
    .unwrap_or_default()
}

/// Pushes to every subscription of `subject`; subscriptions the push service dropped are removed.
async fn deliver_push(state: &Arc<GatewayState>, subject: &str, payload: &[u8]) -> Value {
    let Some(sender) = state.push.as_ref() else {
        return json!({ "enabled": false, "attempted": 0, "delivered": 0, "expired": 0, "failed": 0 });
    };
    let subs = state
        .store
        .list_push_subscriptions(subject)
        .unwrap_or_default();
    let outcomes = join_all(
        subs.iter()
            .map(|s| sender.send(&s.endpoint, &s.p256dh, &s.auth, payload)),
    )
    .await;
    let (mut delivered, mut expired, mut failed) = (0, 0, 0);
    for (sub, outcome) in subs.iter().zip(outcomes) {
        match outcome {
            PushSendOutcome::Delivered(_) => delivered += 1,
            PushSendOutcome::Expired(_) => {
                expired += 1;
                let _ = state
                    .store
                    .delete_push_subscription_by_endpoint(&sub.endpoint);
            }
            PushSendOutcome::RetryableFailure(_) | PushSendOutcome::PermanentFailure(_) => {
                failed += 1
            }
        }
    }
    json!({
        "enabled": true,
        "attempted": subs.len(),
        "delivered": delivered,
        "expired": expired,
        "failed": failed,
    })
}

/// Lets an automation (a Hermes agent) drop an assistant message, with optional deep-link cards,
/// into a user's inbox and ping their devices. Bearer tokens only: a browser session cannot
/// impersonate the agent.
pub async fn handle_notify(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<NotifyBody>,
) -> Result<Response, ApiError> {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    let principal = state.authenticator.authenticate(auth)?;
    require_scope(&principal, "notify:send", None)?;

    let text = body.text.trim().to_string();
    if text.is_empty() || text.chars().count() > MAX_MESSAGE_CHARS {
        return Err(bad_request(format!(
            "'text' must be 1-{MAX_MESSAGE_CHARS} characters."
        )));
    }
    let subject = match body
        .subject
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => principal.subject.clone(),
        Some(s) if s == principal.subject => principal.subject.clone(),
        Some(s) => {
            require_notify_subject(&principal, s)?;
            state
                .config
                .web_users
                .iter()
                .find(|u| u.subject == s)
                .map(|u| u.subject.clone())
                .ok_or_else(|| {
                    ApiError::new(
                        StatusCode::FORBIDDEN,
                        "permission_denied",
                        "Unknown notification subject.",
                    )
                })?
        }
    };
    let cards = validate_cards(body.cards, state.config.web.push.allow_private_endpoints)
        .map_err(bad_request)?;
    let cards_json = serde_json::to_string(&cards).unwrap_or_else(|_| "[]".into());

    let msg = state
        .store
        .insert_web_message(&subject, &principal.agent, "assistant", &text, &cards_json)
        .map_err(store_error)?;
    let title = body
        .title
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| t.chars().take(80).collect::<String>())
        .unwrap_or_else(|| state.config.web.app_title.clone());
    let payload = push_payload(&title, &text, &msg.id);
    let push = deliver_push(&state, &subject, &payload).await;
    Ok(Json(json!({ "message": message_json(&msg), "push": push })).into_response())
}
