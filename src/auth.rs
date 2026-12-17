//! Constant-time bearer authentication and channel/scope authorization.

use std::collections::BTreeSet;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

use crate::config::TokenPrincipal;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
    pub required_scope: Option<&'static str>,
    pub supported: Option<bool>,
}

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            required_scope: None,
            supported: None,
        }
    }

    pub fn with_required_scope(mut self, scope: &'static str) -> Self {
        self.required_scope = Some(scope);
        self
    }

    pub fn with_supported(mut self, supported: bool) -> Self {
        self.supported = Some(supported);
        self
    }

    pub fn to_json(&self) -> Value {
        let mut err = serde_json::Map::new();
        err.insert("code".into(), json!(self.code));
        err.insert("message".into(), json!(self.message));
        if let Some(scope) = self.required_scope {
            err.insert("required_scope".into(), json!(scope));
        }
        let mut root = serde_json::Map::new();
        root.insert("error".into(), Value::Object(err));
        if let Some(supported) = self.supported {
            root.insert("supported".into(), json!(supported));
        }
        Value::Object(root)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.to_json())).into_response()
    }
}

#[derive(Debug, Clone)]
pub struct Authenticator {
    principals: Vec<TokenPrincipal>,
}

impl Authenticator {
    pub fn new(principals: Vec<TokenPrincipal>) -> Self {
        Self { principals }
    }

    pub fn authenticate(
        &self,
        authorization_header: Option<&str>,
    ) -> Result<TokenPrincipal, ApiError> {
        let header = authorization_header.ok_or_else(|| {
            ApiError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Missing Authorization header.",
            )
        })?;
        let mut parts = header.splitn(2, ' ');
        let scheme = parts.next().unwrap_or_default();
        let token = parts.next().unwrap_or_default().trim();
        if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
            return Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Expected 'Authorization: Bearer <token>'.",
            ));
        }

        let candidate = token.as_bytes();
        let mut matched: Option<&TokenPrincipal> = None;
        // Scan every principal to avoid early-exit timing differences.
        for principal in &self.principals {
            let expected = principal.token.as_bytes();
            if expected.len() == candidate.len() && bool::from(expected.ct_eq(candidate)) {
                matched = Some(principal);
            }
        }

        matched.cloned().ok_or_else(|| {
            ApiError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Invalid bearer token.",
            )
        })
    }
}

pub fn require_scope(
    principal: &TokenPrincipal,
    scope: &'static str,
    message: Option<&str>,
) -> Result<(), ApiError> {
    if !principal.has_scope(scope) {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "permission_denied",
            message
                .map(str::to_string)
                .unwrap_or_else(|| format!("Missing required scope '{scope}'.")),
        )
        .with_required_scope(scope));
    }
    Ok(())
}

pub fn require_channel_access(
    principal: &TokenPrincipal,
    requested_channel: Option<&str>,
) -> Result<String, ApiError> {
    match requested_channel.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(principal.channel.clone()),
        Some(ch) if ch == principal.channel => Ok(principal.channel.clone()),
        Some(ch) => Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "permission_denied",
            format!(
                "Token is bound to channel '{}', not '{ch}'.",
                principal.channel
            ),
        )),
    }
}

pub fn require_session_ownership(
    principal: &TokenPrincipal,
    session_subject: &str,
    session_channel: &str,
) -> Result<(), ApiError> {
    if session_subject != principal.subject || session_channel != principal.channel {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "permission_denied",
            "Session belongs to another principal or channel.",
        ));
    }
    Ok(())
}

pub fn validate_shared_context_channels(
    principal: &TokenPrincipal,
    requested_channels: &[String],
) -> Result<Vec<String>, ApiError> {
    let mut deduped = Vec::new();
    let mut seen = BTreeSet::new();
    for ch in requested_channels {
        let trimmed = ch.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            deduped.push(trimmed.to_string());
        }
    }
    if deduped.is_empty() {
        return Ok(deduped);
    }

    require_scope(
        principal,
        "context:share",
        Some("Cross-channel context sharing requires the 'context:share' scope."),
    )?;

    let allowed: BTreeSet<&str> = principal
        .allowed_context_sources
        .iter()
        .map(String::as_str)
        .collect();
    let denied: Vec<&str> = deduped
        .iter()
        .map(String::as_str)
        .filter(|ch| !allowed.contains(ch))
        .collect();
    if !denied.is_empty() {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "permission_denied",
            format!(
                "Shared context from channel(s) {} is not authorized.",
                denied.join(", ")
            ),
        )
        .with_required_scope("context:share"));
    }
    Ok(deduped)
}
