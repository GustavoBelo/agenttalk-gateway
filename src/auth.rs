//! Constant-time bearer authentication, web session cookies, Argon2id password verification,
//! login rate limiting, and channel/scope authorization.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use argon2::password_hash::rand_core::OsRng;
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::{Algorithm, Argon2, Params, Version};
use axum::Json;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use rand::RngCore;
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

use crate::config::TokenPrincipal;

pub const SESSION_COOKIE_NAME: &str = "agenttalk_session";
pub const LOGIN_RATE_LIMIT_MAX_ATTEMPTS: usize = 10;
pub const LOGIN_RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);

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

fn argon2id_instance() -> Argon2<'static> {
    Argon2::new(Algorithm::Argon2id, Version::V0x13, Params::DEFAULT)
}

pub fn hash_password(password: &str) -> Result<String, String> {
    let salt = SaltString::generate(&mut OsRng);
    argon2id_instance()
        .hash_password(password.as_bytes(), &salt)
        .map(|h| h.to_string())
        .map_err(|e| format!("failed to hash password: {e}"))
}

pub fn verify_password(password: &str, phc_hash: &str) -> bool {
    let Ok(parsed) = PasswordHash::new(phc_hash) else {
        return false;
    };
    if parsed.algorithm.as_str() != "argon2id" {
        return false;
    }
    argon2id_instance()
        .verify_password(password.as_bytes(), &parsed)
        .is_ok()
}

/// Performs an Argon2id verification against a dummy hash so login requests for
/// non-existent usernames spend comparable CPU time to valid usernames.
pub fn verify_password_dummy(password: &str) {
    static DUMMY_HASH: OnceLock<String> = OnceLock::new();
    let hash = DUMMY_HASH.get_or_init(|| {
        hash_password("agenttalk-dummy-timing-guard").expect("dummy argon2id hash")
    });
    let _ = verify_password(password, hash);
}

pub fn generate_session_token() -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn hash_session_token(token: &str) -> String {
    let sum = digest(&SHA256, token.as_bytes());
    let mut out = String::with_capacity(sum.as_ref().len() * 2);
    for b in sum.as_ref() {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn extract_session_cookie(headers: &HeaderMap) -> Option<String> {
    for val in headers.get_all(header::COOKIE) {
        let Ok(raw) = val.to_str() else {
            continue;
        };
        for pair in raw.split(';') {
            let trimmed = pair.trim();
            let Some((name, value)) = trimmed.split_once('=') else {
                continue;
            };
            if name.trim() == SESSION_COOKIE_NAME {
                let tok = value.trim();
                if !tok.is_empty() {
                    return Some(tok.to_string());
                }
            }
        }
    }
    None
}

pub fn build_session_cookie(token: &str, max_age_secs: u64, secure: bool) -> String {
    let mut cookie = format!(
        "{SESSION_COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={max_age_secs}"
    );
    if secure {
        cookie.push_str("; Secure");
    }
    cookie
}

pub fn build_clear_session_cookie(secure: bool) -> String {
    let mut cookie = format!("{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0");
    if secure {
        cookie.push_str("; Secure");
    }
    cookie
}

/// Per-username sliding-window login rate limiter (max 10 attempts per 60 seconds).
pub struct LoginRateLimiter {
    max_attempts: usize,
    window: Duration,
    buckets: Mutex<HashMap<String, VecDeque<Instant>>>,
}

impl Default for LoginRateLimiter {
    fn default() -> Self {
        Self::new(LOGIN_RATE_LIMIT_MAX_ATTEMPTS, LOGIN_RATE_LIMIT_WINDOW)
    }
}

impl LoginRateLimiter {
    pub fn new(max_attempts: usize, window: Duration) -> Self {
        Self {
            max_attempts: max_attempts.max(1),
            window,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Returns `true` if the attempt is allowed (and records it), or `false` if rate-limited.
    pub fn check_and_record(&self, username: &str) -> bool {
        let key = username.trim().to_ascii_lowercase();
        let now = Instant::now();
        let mut guard = self.buckets.lock().expect("login rate limiter lock");

        // Bound map growth if sprayed with arbitrary unknown usernames.
        if guard.len() >= 4096 && !guard.contains_key(&key) {
            guard.retain(|_, entries| {
                while entries
                    .front()
                    .is_some_and(|t| now.saturating_duration_since(*t) >= self.window)
                {
                    entries.pop_front();
                }
                !entries.is_empty()
            });
        }

        let entries = guard.entry(key).or_default();
        while entries
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) >= self.window)
        {
            entries.pop_front();
        }
        if entries.len() >= self.max_attempts {
            return false;
        }
        entries.push_back(now);
        true
    }
}
