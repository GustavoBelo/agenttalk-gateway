//! Thread-safe SQLite session and authorized-context store with strict channel isolation.

use std::fs;
use std::path::Path;
use std::sync::Mutex;

use chrono::Utc;
use rand::RngCore;
use rusqlite::{Connection, OptionalExtension, params};

#[derive(Debug, Clone)]
pub struct SessionRecord {
    pub session_id: String,
    pub subject: String,
    pub channel: String,
    pub agent: String,
    pub backend_session_id: Option<String>,
    pub status: String,
    pub title: String,
    pub shared_context_channels: Vec<String>,
    pub turn_count: i64,
    pub created_at: String,
    pub updated_at: String,
}

pub struct TurnInsert<'a> {
    pub turn_id: &'a str,
    pub session_id: &'a str,
    pub subject: &'a str,
    pub channel: &'a str,
    pub user_text: &'a str,
    pub reply_text: &'a str,
    pub sensitivity: &'a str,
    pub status: &'a str,
    pub interrupted: bool,
    pub duration_ms: u64,
}

pub struct SessionStore {
    conn: Mutex<Connection>,
}

fn utc_now() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub fn random_id(prefix: &str) -> String {
    let mut bytes = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut bytes);
    let mut out = String::with_capacity(prefix.len() + 1 + bytes.len() * 2);
    out.push_str(prefix);
    out.push('_');
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

impl SessionStore {
    pub fn open(db_path: &Path) -> rusqlite::Result<Self> {
        if let Some(parent) = db_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS sessions (
                 session_id TEXT PRIMARY KEY,
                 subject TEXT NOT NULL,
                 channel TEXT NOT NULL,
                 agent TEXT NOT NULL,
                 backend_session_id TEXT,
                 status TEXT NOT NULL DEFAULT 'active',
                 title TEXT NOT NULL DEFAULT '',
                 shared_context_channels TEXT NOT NULL DEFAULT '[]',
                 turn_count INTEGER NOT NULL DEFAULT 0,
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_sessions_owner_channel
                 ON sessions (subject, channel, updated_at DESC);
             CREATE TABLE IF NOT EXISTS turns (
                 turn_id TEXT PRIMARY KEY,
                 session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                 subject TEXT NOT NULL,
                 channel TEXT NOT NULL,
                 user_text TEXT NOT NULL,
                 reply_text TEXT NOT NULL,
                 sensitivity TEXT NOT NULL,
                 status TEXT NOT NULL,
                 interrupted INTEGER NOT NULL DEFAULT 0,
                 duration_ms INTEGER NOT NULL DEFAULT 0,
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_turns_subject_channel
                 ON turns (subject, channel, created_at DESC);",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRecord> {
        let shared_json: String = row.get("shared_context_channels")?;
        let shared_context_channels: Vec<String> =
            serde_json::from_str(&shared_json).unwrap_or_default();
        Ok(SessionRecord {
            session_id: row.get("session_id")?,
            subject: row.get("subject")?,
            channel: row.get("channel")?,
            agent: row.get("agent")?,
            backend_session_id: row.get("backend_session_id")?,
            status: row.get("status")?,
            title: row.get("title")?,
            shared_context_channels,
            turn_count: row.get("turn_count")?,
            created_at: row.get("created_at")?,
            updated_at: row.get("updated_at")?,
        })
    }

    pub fn create_session(
        &self,
        subject: &str,
        channel: &str,
        agent: &str,
        title: &str,
        shared_context_channels: &[String],
    ) -> rusqlite::Result<SessionRecord> {
        let now = utc_now();
        let session_id = random_id("sess");
        let shared_json =
            serde_json::to_string(shared_context_channels).unwrap_or_else(|_| "[]".into());
        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "INSERT INTO sessions (
                session_id, subject, channel, agent, backend_session_id,
                status, title, shared_context_channels, turn_count, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, NULL, 'active', ?5, ?6, 0, ?7, ?8)",
            params![
                session_id,
                subject,
                channel,
                agent,
                title,
                shared_json,
                now,
                now
            ],
        )?;
        conn.query_row(
            "SELECT * FROM sessions WHERE session_id = ?1",
            params![session_id],
            Self::row_to_session,
        )
    }

    pub fn get_session(&self, session_id: &str) -> rusqlite::Result<Option<SessionRecord>> {
        let conn = self.conn.lock().expect("sqlite lock");
        conn.query_row(
            "SELECT * FROM sessions WHERE session_id = ?1",
            params![session_id],
            Self::row_to_session,
        )
        .optional()
    }

    pub fn update_backend_session_id(
        &self,
        session_id: &str,
        backend_session_id: &str,
    ) -> rusqlite::Result<()> {
        if backend_session_id.is_empty() {
            return Ok(());
        }
        let now = utc_now();
        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "UPDATE sessions SET backend_session_id = ?1, updated_at = ?2 WHERE session_id = ?3",
            params![backend_session_id, now, session_id],
        )?;
        Ok(())
    }

    pub fn update_shared_context_channels(
        &self,
        session_id: &str,
        channels: &[String],
    ) -> rusqlite::Result<SessionRecord> {
        let now = utc_now();
        let shared_json = serde_json::to_string(channels).unwrap_or_else(|_| "[]".into());
        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "UPDATE sessions SET shared_context_channels = ?1, updated_at = ?2 WHERE session_id = ?3",
            params![shared_json, now, session_id],
        )?;
        conn.query_row(
            "SELECT * FROM sessions WHERE session_id = ?1",
            params![session_id],
            Self::row_to_session,
        )
    }

    pub fn close_session(&self, session_id: &str) -> rusqlite::Result<Option<SessionRecord>> {
        let now = utc_now();
        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "UPDATE sessions SET status = 'closed', updated_at = ?1 WHERE session_id = ?2",
            params![now, session_id],
        )?;
        conn.query_row(
            "SELECT * FROM sessions WHERE session_id = ?1",
            params![session_id],
            Self::row_to_session,
        )
        .optional()
    }

    pub fn record_turn(&self, turn: TurnInsert<'_>) -> rusqlite::Result<()> {
        let now = utc_now();
        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "INSERT INTO turns (
                turn_id, session_id, subject, channel, user_text, reply_text,
                sensitivity, status, interrupted, duration_ms, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                turn.turn_id,
                turn.session_id,
                turn.subject,
                turn.channel,
                turn.user_text,
                turn.reply_text,
                turn.sensitivity,
                turn.status,
                i32::from(turn.interrupted),
                turn.duration_ms as i64,
                now
            ],
        )?;
        conn.execute(
            "UPDATE sessions SET turn_count = turn_count + 1, updated_at = ?1 WHERE session_id = ?2",
            params![now, turn.session_id],
        )?;
        Ok(())
    }

    pub fn get_authorized_context_excerpts(
        &self,
        subject: &str,
        source_channels: &[String],
        include_personal: bool,
        limit: usize,
    ) -> rusqlite::Result<Vec<(String, String)>> {
        if source_channels.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = (0..source_channels.len())
            .map(|idx| format!("?{}", idx + 2))
            .collect::<Vec<_>>()
            .join(",");
        let limit_idx = source_channels.len() + 2;
        let sensitivity_clause = if include_personal {
            ""
        } else {
            "AND sensitivity = 'general'"
        };
        let sql = format!(
            "SELECT channel, user_text, reply_text
             FROM turns
             WHERE subject = ?1
               AND channel IN ({placeholders})
               AND status = 'completed'
               {sensitivity_clause}
             ORDER BY created_at DESC
             LIMIT ?{limit_idx}"
        );

        let mut dyn_params: Vec<Box<dyn rusqlite::ToSql>> =
            Vec::with_capacity(source_channels.len() + 2);
        dyn_params.push(Box::new(subject.to_string()));
        for ch in source_channels {
            dyn_params.push(Box::new(ch.clone()));
        }
        dyn_params.push(Box::new(limit as i64));
        let param_refs: Vec<&dyn rusqlite::ToSql> = dyn_params.iter().map(AsRef::as_ref).collect();

        let conn = self.conn.lock().expect("sqlite lock");
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(param_refs.as_slice(), |row| {
            let channel: String = row.get(0)?;
            let user_text: String = row.get(1)?;
            let reply_text: String = row.get(2)?;
            Ok((channel, user_text, reply_text))
        })?;

        let mut raw_entries = Vec::new();
        for row in rows {
            raw_entries.push(row?);
        }
        raw_entries.reverse();

        Ok(raw_entries
            .into_iter()
            .map(|(ch, user, reply)| {
                let u: String = user.trim().replace('\n', " ").chars().take(140).collect();
                let r: String = reply.trim().replace('\n', " ").chars().take(180).collect();
                (ch, format!("User: {u} | Reply: {r}"))
            })
            .collect())
    }
}
