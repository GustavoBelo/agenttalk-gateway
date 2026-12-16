//! Server-side TOML configuration loader and validator.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use thiserror::Error;

pub const VALID_SCOPES: &[&str] = &[
    "session:chat",
    "session:interrupt",
    "personal:read",
    "context:share",
];

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("config file not found: {0}")]
    NotFound(PathBuf),
    #[error("failed to read config: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid TOML config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("{0}")]
    Validation(String),
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub state_db: PathBuf,
    pub turn_timeout_seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterKind {
    Hermes,
    Mock,
}

impl AdapterKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hermes => "hermes",
            Self::Mock => "mock",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HermesTransport {
    Cli,
    Http,
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub name: String,
    pub adapter: AdapterKind,
    pub transport: HermesTransport,
    pub profile: String,
    pub ssh_host: String,
    pub hermes_bin: String,
    pub source_prefix: String,
    pub general_toolsets: Vec<String>,
    pub personal_read_toolsets: Vec<String>,
    pub read_only_guardrail: bool,
    pub reasoning: String,
    pub model: String,
    pub base_url: String,
    pub api_key_env: String,
    pub api_key: String,
    pub supports_interrupt: bool,
    pub mock_delay_ms: u64,
}

#[derive(Debug, Clone)]
pub struct TokenPrincipal {
    pub client_id: String,
    pub subject: String,
    pub token: String,
    pub channel: String,
    pub agent: String,
    pub scopes: BTreeSet<String>,
    pub allowed_context_sources: Vec<String>,
}

impl TokenPrincipal {
    pub fn has_scope(&self, scope: &str) -> bool {
        if scope == "session:interrupt" && self.scopes.contains("session:chat") {
            return true;
        }
        self.scopes.contains(scope)
    }
}

#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub server: ServerConfig,
    pub agents: BTreeMap<String, AgentConfig>,
    pub tokens: Vec<TokenPrincipal>,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    #[serde(default)]
    server: RawServerConfig,
    #[serde(default)]
    agents: BTreeMap<String, RawAgentConfig>,
    #[serde(default)]
    tokens: Vec<RawTokenConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct RawServerConfig {
    host: Option<String>,
    port: Option<u16>,
    state_db: Option<String>,
    turn_timeout_seconds: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RawAgentConfig {
    adapter: String,
    transport: Option<String>,
    profile: Option<String>,
    ssh_host: Option<String>,
    hermes_bin: Option<String>,
    source_prefix: Option<String>,
    general_toolsets: Option<Vec<String>>,
    personal_read_toolsets: Option<Vec<String>>,
    read_only_guardrail: Option<bool>,
    reasoning: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    api_key_env: Option<String>,
    api_key: Option<String>,
    supports_interrupt: Option<bool>,
    mock_delay_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct RawTokenConfig {
    client_id: String,
    subject: String,
    token_env: Option<String>,
    token: Option<String>,
    channel: String,
    agent: String,
    #[serde(default)]
    scopes: Vec<String>,
    #[serde(default)]
    allowed_context_sources: Vec<String>,
}

fn clean_list(items: Vec<String>) -> Vec<String> {
    items
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn load_config(path: impl AsRef<Path>) -> Result<GatewayConfig, ConfigError> {
    let config_path = path.as_ref();
    if !config_path.is_file() {
        return Err(ConfigError::NotFound(config_path.to_path_buf()));
    }
    let abs_path = fs::canonicalize(config_path)?;
    let content = fs::read_to_string(&abs_path)?;
    let raw: RawConfig = toml::from_str(&content)?;

    let timeout = raw.server.turn_timeout_seconds.unwrap_or(90.0);
    if !timeout.is_finite() || timeout <= 0.0 {
        return Err(ConfigError::Validation(
            "server.turn_timeout_seconds must be > 0".into(),
        ));
    }

    let state_db_raw = PathBuf::from(
        raw.server
            .state_db
            .unwrap_or_else(|| "agenttalk-gateway.sqlite3".into()),
    );
    let state_db = if state_db_raw.is_absolute() {
        state_db_raw
    } else {
        abs_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(state_db_raw)
    };

    let server = ServerConfig {
        host: raw.server.host.unwrap_or_else(|| "127.0.0.1".into()),
        port: raw.server.port.unwrap_or(8787),
        state_db,
        turn_timeout_seconds: timeout,
    };

    if raw.agents.is_empty() {
        return Err(ConfigError::Validation(
            "At least one [agents.<name>] entry is required".into(),
        ));
    }

    let mut agents = BTreeMap::new();
    for (name, entry) in raw.agents {
        let adapter = match entry.adapter.trim().to_ascii_lowercase().as_str() {
            "hermes" => AdapterKind::Hermes,
            "mock" => AdapterKind::Mock,
            other => {
                return Err(ConfigError::Validation(format!(
                    "Unsupported adapter for agent '{name}': '{other}'"
                )));
            }
        };

        let transport = match entry
            .transport
            .as_deref()
            .unwrap_or("cli")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "cli" => HermesTransport::Cli,
            "http" => HermesTransport::Http,
            other if adapter == AdapterKind::Hermes => {
                return Err(ConfigError::Validation(format!(
                    "Unsupported Hermes transport for '{name}': '{other}'"
                )));
            }
            _ => HermesTransport::Cli,
        };

        let api_key_env = entry.api_key_env.unwrap_or_default().trim().to_string();
        let api_key = if !api_key_env.is_empty() {
            env::var(&api_key_env).unwrap_or_default()
        } else {
            entry.api_key.unwrap_or_default()
        };

        let profile = entry
            .profile
            .unwrap_or_else(|| "default".into())
            .trim()
            .to_string();
        let hermes_bin = entry
            .hermes_bin
            .unwrap_or_else(|| "hermes".into())
            .trim()
            .to_string();
        let source_prefix = entry
            .source_prefix
            .unwrap_or_else(|| "agenttalk-proto".into())
            .trim()
            .to_string();

        agents.insert(
            name.clone(),
            AgentConfig {
                name,
                adapter,
                transport,
                profile: if profile.is_empty() {
                    "default".into()
                } else {
                    profile
                },
                ssh_host: entry.ssh_host.unwrap_or_default().trim().to_string(),
                hermes_bin: if hermes_bin.is_empty() {
                    "hermes".into()
                } else {
                    hermes_bin
                },
                source_prefix: if source_prefix.is_empty() {
                    "agenttalk-proto".into()
                } else {
                    source_prefix
                },
                general_toolsets: clean_list(entry.general_toolsets.unwrap_or_default()),
                personal_read_toolsets: clean_list(entry.personal_read_toolsets.unwrap_or_else(
                    || {
                        vec![
                            "memory".into(),
                            "session_search".into(),
                            "skills".into(),
                        ]
                    },
                )),
                read_only_guardrail: entry.read_only_guardrail.unwrap_or(true),
                reasoning: entry.reasoning.unwrap_or_default().trim().to_string(),
                model: entry.model.unwrap_or_default().trim().to_string(),
                base_url: entry
                    .base_url
                    .unwrap_or_default()
                    .trim()
                    .trim_end_matches('/')
                    .to_string(),
                api_key_env,
                api_key,
                supports_interrupt: entry.supports_interrupt.unwrap_or(true),
                mock_delay_ms: entry.mock_delay_ms.unwrap_or(0),
            },
        );
    }

    if raw.tokens.is_empty() {
        return Err(ConfigError::Validation(
            "At least one [[tokens]] entry is required".into(),
        ));
    }

    let mut tokens = Vec::with_capacity(raw.tokens.len());
    let mut seen_clients = BTreeSet::new();

    for (idx, entry) in raw.tokens.into_iter().enumerate() {
        let client_id = entry.client_id.trim().to_string();
        let subject = entry.subject.trim().to_string();
        let channel = entry.channel.trim().to_string();
        let agent = entry.agent.trim().to_string();
        if client_id.is_empty() || subject.is_empty() || channel.is_empty() || agent.is_empty() {
            return Err(ConfigError::Validation(format!(
                "tokens[{idx}] requires client_id, subject, channel, and agent"
            )));
        }
        if !seen_clients.insert(client_id.clone()) {
            return Err(ConfigError::Validation(format!(
                "Duplicate client_id: '{client_id}'"
            )));
        }
        if !agents.contains_key(&agent) {
            return Err(ConfigError::Validation(format!(
                "tokens[{idx}] references unknown agent '{agent}'"
            )));
        }

        let token_val = if let Some(env_name) = entry.token_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let val = env::var(env_name).unwrap_or_default().trim().to_string();
            if val.is_empty() {
                return Err(ConfigError::Validation(format!(
                    "Environment variable '{env_name}' for client '{client_id}' is not set"
                )));
            }
            val
        } else {
            let val = entry.token.unwrap_or_default().trim().to_string();
            if val.is_empty() {
                return Err(ConfigError::Validation(format!(
                    "tokens[{idx}] requires token_env or token"
                )));
            }
            val
        };

        let mut scopes = BTreeSet::new();
        for scope in clean_list(entry.scopes) {
            if !VALID_SCOPES.contains(&scope.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "Unknown scope '{scope}' for client '{client_id}'"
                )));
            }
            scopes.insert(scope);
        }

        tokens.push(TokenPrincipal {
            client_id,
            subject,
            token: token_val,
            channel,
            agent,
            scopes,
            allowed_context_sources: clean_list(entry.allowed_context_sources),
        });
    }

    Ok(GatewayConfig {
        server,
        agents,
        tokens,
    })
}
