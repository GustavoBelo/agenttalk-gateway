//! Pluggable agent adapters (Hermes, Mock, and future backends).

pub mod hermes;
pub mod mock;

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::config::{AdapterKind, AgentConfig, DelegationDepth};
use crate::policy::Sensitivity;

#[derive(Debug, Error)]
#[error("{0}")]
pub struct AdapterError(pub String);

/// A backend tool call waiting on explicit human approval before it can run.
#[derive(Debug)]
pub struct ConfirmRequest {
    pub id: String,
    pub description: String,
    /// Grave actions require the owner's confirmation phrase (or a web tap), not just "sim".
    pub strong: bool,
    pub reply: oneshot::Sender<bool>,
}

#[derive(Debug, Clone)]
pub struct TurnRequest {
    pub turn_id: String,
    pub session_id: String,
    pub channel: String,
    pub prompt: String,
    pub raw_user_text: String,
    pub sensitivity: Sensitivity,
    pub backend_session_id: Option<String>,
    pub timeout_seconds: f64,
    /// How much work the turn needs; the adapter picks the model and reasoning effort for it.
    pub depth: DelegationDepth,
    /// When set, backend approval requests are forwarded here; absent or closed denies.
    pub confirm: Option<mpsc::Sender<ConfirmRequest>>,
}

#[derive(Debug, Clone)]
pub struct TurnEvent {
    pub event_type: &'static str,
    pub payload: Value,
}

#[derive(Debug, Clone)]
pub struct TurnResult {
    pub text: String,
    pub backend_session_id: Option<String>,
    pub interrupted: bool,
    pub status: &'static str,
}

#[async_trait]
pub trait AgentAdapter: Send + Sync {
    fn supports_interrupt(&self) -> bool;

    async fn run_turn(
        &self,
        request: TurnRequest,
        cancel: CancellationToken,
        events_tx: Option<mpsc::Sender<TurnEvent>>,
    ) -> Result<TurnResult, AdapterError>;
}

pub fn build_adapter(config: &AgentConfig) -> Arc<dyn AgentAdapter> {
    match config.adapter {
        AdapterKind::Hermes => Arc::new(hermes::HermesAdapter::new(config.clone())),
        AdapterKind::Mock => Arc::new(mock::MockAdapter::new(config.clone())),
    }
}
