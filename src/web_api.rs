//! Cookie-authenticated endpoints that only the PWA uses: Web Push subscriptions.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::json;

use crate::auth::{ApiError, extract_session_cookie, hash_session_token};
use crate::push::{validate_push_endpoint, validate_subscription_keys};
use crate::server::GatewayState;
use crate::store::PushSubscriptionInsert;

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
    require_push(&state)?;

    let endpoint = body.endpoint.trim();
    let bad = |msg: String| ApiError::new(StatusCode::BAD_REQUEST, "invalid_subscription", msg);
    if endpoint.len() > MAX_ENDPOINT_LEN {
        return Err(bad("push subscription endpoint is too long".into()));
    }
    // Public HTTPS push services only, so a subscription cannot aim the gateway at internal hosts.
    validate_push_endpoint(endpoint, state.config.web.push.allow_private_endpoints)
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
