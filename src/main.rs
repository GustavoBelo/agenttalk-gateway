//! CLI entrypoint for agenttalk-gateway.

use std::io::BufRead;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use tokio::net::TcpListener;

use agenttalk_gateway::auth::hash_password;
use agenttalk_gateway::config::load_config;
use agenttalk_gateway::push::generate_vapid_keys_into;
use agenttalk_gateway::server::{GatewayState, build_router};
use agenttalk_gateway::voice::coding_dispatch::{
    MAX_PHRASE_WORDS, normalize_phrase, phrase_sha256_hex,
};

#[derive(Debug, Parser)]
#[command(
    name = "agenttalk-gateway",
    version,
    about = "Authenticated session, permission, and agent-adapter gateway for AgentTalk."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the HTTP/SSE gateway server.
    Serve {
        /// Path to TOML gateway configuration.
        #[arg(short, long)]
        config: PathBuf,
        /// Override bind host.
        #[arg(long)]
        host: Option<String>,
        /// Override bind port.
        #[arg(long)]
        port: Option<u16>,
    },
    /// Validate a TOML gateway configuration and exit.
    CheckConfig {
        /// Path to TOML gateway configuration.
        #[arg(short, long)]
        config: PathBuf,
    },
    /// Read a password from stdin and print an Argon2id PHC hash for [[web_users]].
    HashPassword,
    /// Read a spoken phrase from stdin and print the SHA-256 for `magic_phrase_sha256` in
    /// [voice.coding_dispatch]. The phrase is normalized first and never printed.
    HashPhrase,
    /// Generate the P-256 VAPID keypair for Web Push ([web.push]).
    VapidKeys {
        /// Directory that receives `vapid.key` (mode 0600) and `vapid.pub`.
        #[arg(long)]
        out_dir: PathBuf,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::CheckConfig { config } => match load_config(&config) {
            Ok(cfg) => {
                println!(
                    "Config OK: bind={}:{} agents={} tokens={} web_users={}",
                    cfg.server.host,
                    cfg.server.port,
                    cfg.agents.len(),
                    cfg.tokens.len(),
                    cfg.web_users.len(),
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("Configuration error: {err}");
                ExitCode::from(2)
            }
        },
        Commands::HashPassword => {
            let mut input = String::new();
            let stdin = std::io::stdin();
            if let Err(err) = stdin.lock().read_line(&mut input) {
                eprintln!("Failed to read password from stdin: {err}");
                return ExitCode::from(1);
            }
            let password = input.trim_end_matches(['\r', '\n']);
            if password.is_empty() {
                eprintln!("Password from stdin must not be empty.");
                return ExitCode::from(2);
            }
            match hash_password(password) {
                Ok(hash) => {
                    println!("{hash}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("{err}");
                    ExitCode::from(1)
                }
            }
        }
        Commands::HashPhrase => {
            let mut phrase = String::new();
            if std::io::stdin().lock().read_line(&mut phrase).is_err() {
                eprintln!("Failed to read the phrase from stdin.");
                return ExitCode::from(2);
            }
            let words = normalize_phrase(&phrase).split_whitespace().count();
            if words == 0 {
                eprintln!("The phrase is empty after normalization.");
                return ExitCode::from(2);
            }
            if words > MAX_PHRASE_WORDS {
                eprintln!(
                    "The phrase has {words} words; the matcher recognizes at most {MAX_PHRASE_WORDS}."
                );
                return ExitCode::from(2);
            }
            if words < 3 {
                eprintln!("Warning: a phrase of fewer than 3 words is easy to say by accident.");
            }
            println!("{}", phrase_sha256_hex(&phrase));
            ExitCode::SUCCESS
        }
        Commands::VapidKeys { out_dir } => match generate_vapid_keys_into(&out_dir) {
            Ok((priv_path, pub_path)) => {
                let public = std::fs::read_to_string(&pub_path)
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                println!("VAPID keys written:");
                println!(
                    "  private (mode 0600, keep secret): {}",
                    priv_path.display()
                );
                println!("  public: {}", pub_path.display());
                println!();
                println!("Add to the gateway config:");
                println!("[web.push]");
                println!("enabled = true");
                println!("vapid_private_key_file = \"{}\"", priv_path.display());
                println!("vapid_public_key = \"{public}\"");
                println!("subject = \"mailto:you@example.com\"");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("{err}");
                ExitCode::from(2)
            }
        },
        Commands::Serve { config, host, port } => {
            let mut cfg = match load_config(&config) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("Configuration error: {err}");
                    return ExitCode::from(2);
                }
            };
            if let Some(h) = host {
                cfg.server.host = h;
            }
            if let Some(p) = port {
                cfg.server.port = p;
            }

            let bind_addr = format!("{}:{}", cfg.server.host, cfg.server.port);
            let state = match GatewayState::new(cfg) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("Failed to initialize gateway state: {err}");
                    return ExitCode::from(1);
                }
            };

            let listener = match TcpListener::bind(&bind_addr).await {
                Ok(l) => l,
                Err(err) => {
                    eprintln!("Failed to bind {bind_addr}: {err}");
                    return ExitCode::from(1);
                }
            };
            let local_addr = listener
                .local_addr()
                .map(|a| a.to_string())
                .unwrap_or(bind_addr);
            println!("agenttalk-gateway listening on http://{local_addr}");

            let app = build_router(state.clone());
            let shutdown_state = state.clone();
            let result = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    shutdown_signal().await;
                    shutdown_state.cancel_all();
                })
                .await;

            if let Err(err) = result {
                eprintln!("Server error: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
