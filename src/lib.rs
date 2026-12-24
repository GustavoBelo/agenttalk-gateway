//! AgentTalk Gateway — authenticated session, permission, and agent adapter server.

pub mod adapters;
pub mod auth;
pub mod cards;
pub mod config;
pub mod confirm;
pub mod policy;
pub mod push;
pub mod server;
pub mod store;
pub mod voice;
pub mod web;
pub mod web_api;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
