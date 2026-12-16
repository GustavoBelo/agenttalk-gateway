//! Deterministic mock adapter for local testing and client contract validation.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::adapters::{AdapterError, AgentAdapter, TurnEvent, TurnRequest, TurnResult};
use crate::config::AgentConfig;
use crate::policy::Sensitivity;
use crate::store::random_id;

pub struct MockAdapter {
    config: AgentConfig,
    history: Mutex<HashMap<String, Vec<String>>>,
}

impl MockAdapter {
    pub fn new(config: AgentConfig) -> Self {
        Self {
            config,
            history: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl AgentAdapter for MockAdapter {
    fn supports_interrupt(&self) -> bool {
        self.config.supports_interrupt
    }

    async fn run_turn(
        &self,
        request: TurnRequest,
        cancel: CancellationToken,
        events_tx: Option<mpsc::Sender<TurnEvent>>,
    ) -> Result<TurnResult, AdapterError> {
        let backend_id = request
            .backend_session_id
            .clone()
            .unwrap_or_else(|| random_id("mock"));

        let prior_count = {
            let guard = self.history.lock().expect("mock history lock");
            guard.get(&backend_id).map_or(0, Vec::len)
        };

        if self.config.mock_delay_ms > 0 {
            let sleep = tokio::time::sleep(Duration::from_millis(self.config.mock_delay_ms));
            tokio::select! {
                _ = cancel.cancelled() => {
                    return Ok(TurnResult {
                        text: String::new(),
                        backend_session_id: Some(backend_id),
                        interrupted: true,
                        status: "interrupted",
                    });
                }
                _ = sleep => {}
            }
        }

        let reply = if request.sensitivity == Sensitivity::Personal {
            if let Some(tx) = &events_tx {
                let _ = tx
                    .send(TurnEvent {
                        event_type: "tool.started",
                        payload: json!({ "tool": "personal_read" }),
                    })
                    .await;
            }
            format!("[personal-read] {}", request.raw_user_text)
        } else if prior_count > 0 {
            format!("[resumed:{prior_count}] {}", request.raw_user_text)
        } else {
            format!("[general] {}", request.raw_user_text)
        };

        let mut emitted = Vec::new();
        for (idx, word) in reply.split(' ').enumerate() {
            if cancel.is_cancelled() {
                return Ok(TurnResult {
                    text: emitted.join(" "),
                    backend_session_id: Some(backend_id),
                    interrupted: true,
                    status: "interrupted",
                });
            }
            let piece = if idx == 0 {
                word.to_string()
            } else {
                format!(" {word}")
            };
            emitted.push(word);
            if let Some(tx) = &events_tx {
                let _ = tx
                    .send(TurnEvent {
                        event_type: "text.delta",
                        payload: json!({ "text": piece }),
                    })
                    .await;
            }
        }

        {
            let mut guard = self.history.lock().expect("mock history lock");
            guard
                .entry(backend_id.clone())
                .or_default()
                .push(request.raw_user_text);
        }

        Ok(TurnResult {
            text: reply,
            backend_session_id: Some(backend_id),
            interrupted: false,
            status: "completed",
        })
    }
}
