//! Google Cloud / Vertex AI OAuth2 access token provider.
//! Supports static access-token env var, Service Account JSON (RS256 JWT via `ring`),
//! and `authorized_user` Application Default Credentials (refresh token exchange).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STD, URL_SAFE_NO_PAD};
use chrono::Utc;
use ring::rand::SystemRandom;
use ring::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
use serde::Deserialize;
use serde_json::json;
use thiserror::Error;
use tokio::sync::Mutex;

use crate::config::{VertexBackendConfig, default_adc_path};

const DEFAULT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
const CLOUD_PLATFORM_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

#[derive(Debug, Error)]
pub enum GcpAuthError {
    #[error("no Google Cloud credentials found for Vertex AI")]
    MissingCredentials,
    #[error("failed to read credentials file: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid credentials JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid service account private key: {0}")]
    InvalidKey(String),
    #[error("OAuth2 token exchange failed: {0}")]
    TokenExchange(String),
}

#[derive(Debug, Clone)]
pub struct GcpAccessToken {
    pub token: String,
    pub quota_project: Option<String>,
}

struct CachedToken {
    token: GcpAccessToken,
    expires_at: Instant,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum AdcCredentialFile {
    #[serde(rename = "service_account")]
    ServiceAccount {
        client_email: String,
        private_key: String,
        #[serde(default)]
        token_uri: Option<String>,
        #[serde(default)]
        quota_project_id: Option<String>,
    },
    #[serde(rename = "authorized_user")]
    AuthorizedUser {
        client_id: String,
        client_secret: String,
        refresh_token: String,
        #[serde(default)]
        quota_project_id: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct OAuthTokenResponse {
    access_token: String,
    #[serde(default = "default_expires_in")]
    expires_in: u64,
}

fn default_expires_in() -> u64 {
    3600
}

pub struct GcpTokenProvider {
    config: VertexBackendConfig,
    http: reqwest::Client,
    cache: Mutex<Option<CachedToken>>,
}

impl GcpTokenProvider {
    pub fn new(config: VertexBackendConfig) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .expect("reqwest client");
        Self {
            config,
            http,
            cache: Mutex::new(None),
        }
    }

    pub async fn access_token(&self) -> Result<GcpAccessToken, GcpAuthError> {
        if !self.config.access_token_env.is_empty()
            && let Ok(val) = env::var(&self.config.access_token_env)
            && !val.trim().is_empty()
        {
            return Ok(GcpAccessToken {
                token: val.trim().to_string(),
                quota_project: None,
            });
        }

        let mut guard = self.cache.lock().await;
        if let Some(ref cached) = *guard
            && Instant::now() + Duration::from_secs(60) < cached.expires_at
        {
            return Ok(cached.token.clone());
        }

        let creds_path = self.resolve_credentials_path()?;
        let raw = fs::read_to_string(&creds_path)?;
        let parsed: AdcCredentialFile = serde_json::from_str(&raw)?;
        let fresh = match parsed {
            AdcCredentialFile::ServiceAccount {
                client_email,
                private_key,
                token_uri,
                quota_project_id,
            } => {
                let uri = self
                    .config
                    .token_uri_override
                    .clone()
                    .or(token_uri)
                    .unwrap_or_else(|| DEFAULT_TOKEN_URI.to_string());
                self.exchange_service_account(&client_email, &private_key, &uri, quota_project_id)
                    .await?
            }
            AdcCredentialFile::AuthorizedUser {
                client_id,
                client_secret,
                refresh_token,
                quota_project_id,
            } => {
                let uri = self
                    .config
                    .token_uri_override
                    .clone()
                    .unwrap_or_else(|| DEFAULT_TOKEN_URI.to_string());
                self.exchange_refresh_token(
                    &client_id,
                    &client_secret,
                    &refresh_token,
                    &uri,
                    quota_project_id,
                )
                .await?
            }
        };

        let out = fresh.token.clone();
        *guard = Some(fresh);
        Ok(out)
    }

    fn resolve_credentials_path(&self) -> Result<PathBuf, GcpAuthError> {
        if let Some(ref p) = self.config.credentials_path
            && p.is_file()
        {
            return Ok(p.clone());
        }
        if let Ok(env_path) = env::var("GOOGLE_APPLICATION_CREDENTIALS") {
            let p = Path::new(env_path.trim());
            if !env_path.trim().is_empty() && p.is_file() {
                return Ok(p.to_path_buf());
            }
        }
        if let Some(default_path) = default_adc_path()
            && default_path.is_file()
        {
            return Ok(default_path);
        }
        Err(GcpAuthError::MissingCredentials)
    }

    async fn exchange_service_account(
        &self,
        client_email: &str,
        private_key_pem: &str,
        token_uri: &str,
        quota_project: Option<String>,
    ) -> Result<CachedToken, GcpAuthError> {
        let assertion = build_signed_jwt(client_email, private_key_pem, token_uri)?;
        let resp = self
            .http
            .post(token_uri)
            .form(&[
                ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
                ("assertion", assertion.as_str()),
            ])
            .send()
            .await
            .map_err(|e| GcpAuthError::TokenExchange(e.to_string()))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(GcpAuthError::TokenExchange(format!(
                "HTTP {status}: {}",
                body.chars().take(240).collect::<String>()
            )));
        }
        let token_resp: OAuthTokenResponse = resp
            .json()
            .await
            .map_err(|e| GcpAuthError::TokenExchange(e.to_string()))?;
        Ok(CachedToken {
            token: GcpAccessToken {
                token: token_resp.access_token,
                quota_project,
            },
            expires_at: Instant::now() + Duration::from_secs(token_resp.expires_in.max(60)),
        })
    }

    async fn exchange_refresh_token(
        &self,
        client_id: &str,
        client_secret: &str,
        refresh_token: &str,
        token_uri: &str,
        quota_project: Option<String>,
    ) -> Result<CachedToken, GcpAuthError> {
        let resp = self
            .http
            .post(token_uri)
            .form(&[
                ("grant_type", "refresh_token"),
                ("client_id", client_id),
                ("client_secret", client_secret),
                ("refresh_token", refresh_token),
            ])
            .send()
            .await
            .map_err(|e| GcpAuthError::TokenExchange(e.to_string()))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(GcpAuthError::TokenExchange(format!(
                "HTTP {status}: {}",
                body.chars().take(240).collect::<String>()
            )));
        }
        let token_resp: OAuthTokenResponse = resp
            .json()
            .await
            .map_err(|e| GcpAuthError::TokenExchange(e.to_string()))?;
        Ok(CachedToken {
            token: GcpAccessToken {
                token: token_resp.access_token,
                quota_project,
            },
            expires_at: Instant::now() + Duration::from_secs(token_resp.expires_in.max(60)),
        })
    }
}

fn decode_pem_pkcs8(pem: &str) -> Result<Vec<u8>, GcpAuthError> {
    let b64: String = pem
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("-----"))
        .collect();
    BASE64_STD
        .decode(b64.as_bytes())
        .map_err(|e| GcpAuthError::InvalidKey(format!("base64 decode failed: {e}")))
}

fn build_signed_jwt(
    client_email: &str,
    private_key_pem: &str,
    audience: &str,
) -> Result<String, GcpAuthError> {
    let der = decode_pem_pkcs8(private_key_pem)?;
    let key_pair = RsaKeyPair::from_pkcs8(&der)
        .map_err(|_| GcpAuthError::InvalidKey("invalid PKCS#8 RSA private key".into()))?;

    let now = Utc::now().timestamp();
    let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"RS256","typ":"JWT"}"#);
    let claims = json!({
        "iss": client_email,
        "scope": CLOUD_PLATFORM_SCOPE,
        "aud": audience,
        "iat": now,
        "exp": now + 3600,
    });
    let payload = URL_SAFE_NO_PAD.encode(claims.to_string().as_bytes());
    let signing_input = format!("{header}.{payload}");

    let rng = SystemRandom::new();
    let mut signature = vec![0u8; key_pair.public().modulus_len()];
    key_pair
        .sign(
            &RSA_PKCS1_SHA256,
            &rng,
            signing_input.as_bytes(),
            &mut signature,
        )
        .map_err(|_| GcpAuthError::InvalidKey("RSA signing failed".into()))?;

    let sig_b64 = URL_SAFE_NO_PAD.encode(&signature);
    Ok(format!("{signing_input}.{sig_b64}"))
}
