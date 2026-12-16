//! AgentTalk Gateway — authenticated session, permission, and agent adapter server.

pub mod adapters;
pub mod auth;
pub mod config;
pub mod policy;
pub mod server;
pub mod store;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
