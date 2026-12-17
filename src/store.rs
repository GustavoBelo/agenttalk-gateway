//! Thread-safe SQLite session and authorized-context store with strict channel isolation.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use chrono::{Duration, Utc};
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

#[derive(Debug, Clone)]
pub struct WebSessionRecord {
    pub token_hash: String,
    pub username: String,
    pub display_name: String,
    pub subject: String,
    pub agent: String,
    pub channel: String,
    pub scopes: BTreeSet<String>,
    pub created_at: String,
    pub expires_at: String,
    pub last_seen_at: String,
    pub user_agent: String,
}

pub struct WebSessionInsert<'a> {
    pub token_hash: &'a str,
    pub username: &'a str,
    pub display_name: &'a str,
    pub subject: &'a str,
    pub agent: &'a str,
    pub channel: &'a str,
    pub scopes: &'a BTreeSet<String>,
    pub ttl_days: u64,
    pub user_agent: &'a str,
}

/// One browser Web Push subscription, owned by the `subject` that registered it.
#[derive(Debug, Clone)]
pub struct PushSubscriptionRecord {
    pub id: String,
    pub subject: String,
    pub endpoint: String,
    pub p256dh: String,
    pub auth: String,
    pub created_at: String,
}

pub struct PushSubscriptionInsert<'a> {
    pub subject: &'a str,
    pub endpoint: &'a str,
    pub p256dh: &'a str,
    pub auth: &'a str,
    /// Hash of the web session cookie that registered it, so logging out can unsubscribe.
    pub session_token_hash: &'a str,
    pub user_agent: &'a str,
}

#[derive(Debug, Clone)]
pub struct WebMessageRecord {
    pub id: String,
    pub subject: String,
    pub agent: String,
    pub role: String,
    pub body: String,
    pub cards_json: String,
    pub created_at: String,
}

/// Messages kept per subject; older ones are dropped on insert so the inbox cannot grow forever.
pub const MAX_WEB_MESSAGES_PER_SUBJECT: i64 = 500;

/// Most subscriptions one subject may hold (one per browser/device); the oldest are dropped.
pub const MAX_PUSH_SUBSCRIPTIONS_PER_SUBJECT: usize = 10;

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
                 ON turns (subject, channel, created_at DESC);
             CREATE TABLE IF NOT EXISTS web_sessions (
                 token_hash TEXT PRIMARY KEY,
                 username TEXT NOT NULL,
                 display_name TEXT NOT NULL,
                 subject TEXT NOT NULL,
                 agent TEXT NOT NULL,
                 channel TEXT NOT NULL,
                 scopes_json TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 expires_at TEXT NOT NULL,
                 last_seen_at TEXT NOT NULL,
                 user_agent TEXT NOT NULL DEFAULT ''
             );
             CREATE INDEX IF NOT EXISTS idx_web_sessions_expires
                 ON web_sessions (expires_at);
             CREATE INDEX IF NOT EXISTS idx_web_sessions_username
                 ON web_sessions (username);
             CREATE TABLE IF NOT EXISTS web_messages (
                 id TEXT PRIMARY KEY,
                 subject TEXT NOT NULL,
                 agent TEXT NOT NULL,
                 role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                 body TEXT NOT NULL,
                 cards_json TEXT NOT NULL DEFAULT '[]',
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_web_messages_subject
                 ON web_messages (subject);
             CREATE TABLE IF NOT EXISTS web_push_subscriptions (
                 id TEXT PRIMARY KEY,
                 subject TEXT NOT NULL,
                 endpoint TEXT NOT NULL UNIQUE,
                 p256dh TEXT NOT NULL,
                 auth TEXT NOT NULL,
                 session_token_hash TEXT NOT NULL DEFAULT '',
                 user_agent TEXT NOT NULL DEFAULT '',
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_web_push_subject
                 ON web_push_subscriptions (subject, created_at);
             CREATE INDEX IF NOT EXISTS idx_web_push_session
                 ON web_push_subscriptions (session_token_hash);",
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

    fn row_to_web_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<WebSessionRecord> {
        let scopes_json: String = row.get("scopes_json")?;
        let scopes: BTreeSet<String> = serde_json::from_str(&scopes_json).unwrap_or_default();
        Ok(WebSessionRecord {
            token_hash: row.get("token_hash")?,
            username: row.get("username")?,
            display_name: row.get("display_name")?,
            subject: row.get("subject")?,
            agent: row.get("agent")?,
            channel: row.get("channel")?,
            scopes,
            created_at: row.get("created_at")?,
            expires_at: row.get("expires_at")?,
            last_seen_at: row.get("last_seen_at")?,
            user_agent: row.get("user_agent")?,
        })
    }

    pub fn create_web_session(
        &self,
        entry: WebSessionInsert<'_>,
    ) -> rusqlite::Result<WebSessionRecord> {
        let now_dt = Utc::now();
        let now = now_dt.format("%Y-%m-%dT%H:%M:%SZ").to_string();
        let expires_at = (now_dt + Duration::days(entry.ttl_days as i64))
            .format("%Y-%m-%dT%H:%M:%SZ")
            .to_string();
        let scopes_vec: Vec<&String> = entry.scopes.iter().collect();
        let scopes_json = serde_json::to_string(&scopes_vec).unwrap_or_else(|_| "[]".into());
        let user_agent: String = entry.user_agent.trim().chars().take(256).collect();

        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "INSERT INTO web_sessions (
                token_hash, username, display_name, subject, agent, channel,
                scopes_json, created_at, expires_at, last_seen_at, user_agent
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                entry.token_hash,
                entry.username,
                entry.display_name,
                entry.subject,
                entry.agent,
                entry.channel,
                scopes_json,
                now,
                expires_at,
                now,
                user_agent,
            ],
        )?;
        conn.query_row(
            "SELECT * FROM web_sessions WHERE token_hash = ?1",
            params![entry.token_hash],
            Self::row_to_web_session,
        )
    }

    pub fn get_valid_web_session(
        &self,
        token_hash: &str,
    ) -> rusqlite::Result<Option<WebSessionRecord>> {
        let now = utc_now();
        let conn = self.conn.lock().expect("sqlite lock");
        let record = conn
            .query_row(
                "SELECT * FROM web_sessions WHERE token_hash = ?1",
                params![token_hash],
                Self::row_to_web_session,
            )
            .optional()?;
        let Some(mut rec) = record else {
            return Ok(None);
        };
        if rec.expires_at <= now {
            let _ = conn.execute(
                "DELETE FROM web_push_subscriptions WHERE session_token_hash = ?1",
                params![token_hash],
            );
            let _ = conn.execute(
                "DELETE FROM web_sessions WHERE token_hash = ?1",
                params![token_hash],
            );
            return Ok(None);
        }
        let _ = conn.execute(
            "UPDATE web_sessions SET last_seen_at = ?1 WHERE token_hash = ?2",
            params![now, token_hash],
        );
        rec.last_seen_at = now;
        Ok(Some(rec))
    }

    pub fn delete_web_session(&self, token_hash: &str) -> rusqlite::Result<bool> {
        let conn = self.conn.lock().expect("sqlite lock");
        let deleted = conn.execute(
            "DELETE FROM web_sessions WHERE token_hash = ?1",
            params![token_hash],
        )?;
        Ok(deleted > 0)
    }

    pub fn purge_expired_web_sessions(&self) -> rusqlite::Result<usize> {
        let now = utc_now();
        let conn = self.conn.lock().expect("sqlite lock");
        let deleted = conn.execute(
            "DELETE FROM web_sessions WHERE expires_at <= ?1",
            params![now],
        )?;
        conn.execute(
            "DELETE FROM web_push_subscriptions
             WHERE session_token_hash != ''
               AND session_token_hash NOT IN (SELECT token_hash FROM web_sessions)",
            [],
        )?;
        Ok(deleted)
    }

    /// Registers (or re-registers) a browser subscription. The endpoint is unique, so the same
    /// browser subscribing again just takes over the row, including after a different user
    /// logs in on that device.
    pub fn upsert_push_subscription(
        &self,
        sub: PushSubscriptionInsert<'_>,
    ) -> rusqlite::Result<PushSubscriptionRecord> {
        let conn = self.conn.lock().expect("sqlite lock");
        let id = random_id("push");
        conn.execute(
            "INSERT INTO web_push_subscriptions
                 (id, subject, endpoint, p256dh, auth, session_token_hash, user_agent, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(endpoint) DO UPDATE SET
                 subject = excluded.subject,
                 p256dh = excluded.p256dh,
                 auth = excluded.auth,
                 session_token_hash = excluded.session_token_hash,
                 user_agent = excluded.user_agent",
            params![
                id,
                sub.subject,
                sub.endpoint,
                sub.p256dh,
                sub.auth,
                sub.session_token_hash,
                sub.user_agent,
                utc_now()
            ],
        )?;
        conn.execute(
            "DELETE FROM web_push_subscriptions WHERE subject = ?1 AND id NOT IN (
                 SELECT id FROM web_push_subscriptions WHERE subject = ?1
                 ORDER BY created_at DESC, rowid DESC LIMIT ?2)",
            params![sub.subject, MAX_PUSH_SUBSCRIPTIONS_PER_SUBJECT as i64],
        )?;
        conn.query_row(
            "SELECT id, subject, endpoint, p256dh, auth, created_at
             FROM web_push_subscriptions WHERE endpoint = ?1",
            params![sub.endpoint],
            Self::row_to_push_subscription,
        )
    }

    fn row_to_push_subscription(
        row: &rusqlite::Row<'_>,
    ) -> rusqlite::Result<PushSubscriptionRecord> {
        Ok(PushSubscriptionRecord {
            id: row.get(0)?,
            subject: row.get(1)?,
            endpoint: row.get(2)?,
            p256dh: row.get(3)?,
            auth: row.get(4)?,
            created_at: row.get(5)?,
        })
    }

    pub fn list_push_subscriptions(
        &self,
        subject: &str,
    ) -> rusqlite::Result<Vec<PushSubscriptionRecord>> {
        let conn = self.conn.lock().expect("sqlite lock");
        let mut stmt = conn.prepare(
            "SELECT id, subject, endpoint, p256dh, auth, created_at
             FROM web_push_subscriptions WHERE subject = ?1 ORDER BY created_at, rowid",
        )?;
        stmt.query_map(params![subject], Self::row_to_push_subscription)?
            .collect()
    }

    /// Deletes one subscription, but only if it belongs to `subject`.
    pub fn delete_push_subscription(&self, subject: &str, id: &str) -> rusqlite::Result<bool> {
        let conn = self.conn.lock().expect("sqlite lock");
        let deleted = conn.execute(
            "DELETE FROM web_push_subscriptions WHERE id = ?1 AND subject = ?2",
            params![id, subject],
        )?;
        Ok(deleted > 0)
    }

    /// Drops a subscription the push service reported as gone (HTTP 404/410).
    pub fn delete_push_subscription_by_endpoint(&self, endpoint: &str) -> rusqlite::Result<bool> {
        let conn = self.conn.lock().expect("sqlite lock");
        let deleted = conn.execute(
            "DELETE FROM web_push_subscriptions WHERE endpoint = ?1",
            params![endpoint],
        )?;
        Ok(deleted > 0)
    }

    /// Logging out unsubscribes the browser that registered through that web session.
    pub fn delete_push_subscriptions_for_session(
        &self,
        token_hash: &str,
    ) -> rusqlite::Result<usize> {
        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "DELETE FROM web_push_subscriptions WHERE session_token_hash = ?1",
            params![token_hash],
        )
    }

    fn row_to_web_message(row: &rusqlite::Row<'_>) -> rusqlite::Result<WebMessageRecord> {
        Ok(WebMessageRecord {
            id: row.get(0)?,
            subject: row.get(1)?,
            agent: row.get(2)?,
            role: row.get(3)?,
            body: row.get(4)?,
            cards_json: row.get(5)?,
            created_at: row.get(6)?,
        })
    }

    pub fn insert_web_message(
        &self,
        subject: &str,
        agent: &str,
        role: &str,
        body: &str,
        cards_json: &str,
    ) -> rusqlite::Result<WebMessageRecord> {
        let id = random_id("msg");
        let conn = self.conn.lock().expect("sqlite lock");
        conn.execute(
            "INSERT INTO web_messages (id, subject, agent, role, body, cards_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![id, subject, agent, role, body, cards_json, utc_now()],
        )?;
        conn.execute(
            "DELETE FROM web_messages WHERE subject = ?1 AND rowid NOT IN (
                 SELECT rowid FROM web_messages WHERE subject = ?1
                 ORDER BY rowid DESC LIMIT ?2)",
            params![subject, MAX_WEB_MESSAGES_PER_SUBJECT],
        )?;
        conn.query_row(
            "SELECT id, subject, agent, role, body, cards_json, created_at
             FROM web_messages WHERE id = ?1",
            params![id],
            Self::row_to_web_message,
        )
    }

    /// The newest `limit` messages of `subject`, oldest first. With `after` only messages newer
    /// than that id come back, which lets the PWA poll cheaply.
    pub fn list_web_messages(
        &self,
        subject: &str,
        limit: usize,
        after: Option<&str>,
    ) -> rusqlite::Result<Vec<WebMessageRecord>> {
        let conn = self.conn.lock().expect("sqlite lock");
        let floor: i64 = match after {
            Some(id) => conn
                .query_row(
                    "SELECT rowid FROM web_messages WHERE id = ?1 AND subject = ?2",
                    params![id, subject],
                    |r| r.get(0),
                )
                .optional()?
                .unwrap_or(0),
            None => 0,
        };
        let mut stmt = conn.prepare(
            "SELECT id, subject, agent, role, body, cards_json, created_at
             FROM web_messages WHERE subject = ?1 AND rowid > ?2
             ORDER BY rowid DESC LIMIT ?3",
        )?;
        let mut rows = stmt
            .query_map(
                params![subject, floor, limit as i64],
                Self::row_to_web_message,
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.reverse();
        Ok(rows)
    }

    /// The active session the text inbox reuses, so the agent keeps the thread of the conversation.
    pub fn find_active_session_by_title(
        &self,
        subject: &str,
        channel: &str,
        agent: &str,
        title: &str,
    ) -> rusqlite::Result<Option<SessionRecord>> {
        let conn = self.conn.lock().expect("sqlite lock");
        conn.query_row(
            "SELECT * FROM sessions
             WHERE subject = ?1 AND channel = ?2 AND agent = ?3 AND title = ?4 AND status = 'active'
             ORDER BY updated_at DESC, rowid DESC LIMIT 1",
            params![subject, channel, agent, title],
            Self::row_to_session,
        )
        .optional()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_store() -> (SessionStore, tempfile::TempDir) {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let store = SessionStore::open(&tmp.path().join("store.sqlite3")).expect("open");
        (store, tmp)
    }

    fn insert_session(store: &SessionStore, token_hash: &str, subject: &str, expires_at: &str) {
        let scopes = BTreeSet::from(["session:chat".to_string()]);
        store
            .create_web_session(WebSessionInsert {
                token_hash,
                username: subject,
                display_name: subject,
                subject,
                agent: "assistant",
                channel: "voice-web",
                scopes: &scopes,
                ttl_days: 1,
                user_agent: "test",
            })
            .expect("create session");
        let conn = store.conn.lock().expect("lock");
        conn.execute(
            "UPDATE web_sessions SET expires_at = ?1 WHERE token_hash = ?2",
            params![expires_at, token_hash],
        )
        .expect("update expiry");
    }

    #[test]
    fn expired_and_orphaned_web_sessions_clean_up_push_subscriptions() {
        let (store, _tmp) = test_store();
        let past = "2000-01-01T00:00:00Z";
        let future = "2099-01-01T00:00:00Z";

        insert_session(&store, "expired_read", "alice", past);
        insert_session(&store, "expired_purge", "alice", past);
        insert_session(&store, "active_sess", "alice", future);

        for (ep, hash) in [
            ("https://push.example/1", "expired_read"),
            ("https://push.example/2", "expired_purge"),
            ("https://push.example/3", "missing_orphan_hash"),
            ("https://push.example/4", "active_sess"),
        ] {
            store
                .upsert_push_subscription(PushSubscriptionInsert {
                    subject: "alice",
                    endpoint: ep,
                    p256dh: "p256dh",
                    auth: "auth",
                    session_token_hash: hash,
                    user_agent: "test",
                })
                .expect("upsert");
        }

        // Reading an expired session deletes both the session and its push subscription.
        assert!(
            store
                .get_valid_web_session("expired_read")
                .unwrap()
                .is_none()
        );
        let subs: Vec<String> = store
            .list_push_subscriptions("alice")
            .unwrap()
            .into_iter()
            .map(|s| s.endpoint)
            .collect();
        assert!(!subs.contains(&"https://push.example/1".to_string()));
        assert_eq!(subs.len(), 3);

        // Purging expired sessions deletes both expired-session and orphaned subscriptions,
        // while keeping active-session subscriptions intact.
        assert_eq!(store.purge_expired_web_sessions().unwrap(), 1);
        let remaining: Vec<String> = store
            .list_push_subscriptions("alice")
            .unwrap()
            .into_iter()
            .map(|s| s.endpoint)
            .collect();
        assert_eq!(remaining, vec!["https://push.example/4".to_string()]);
    }
}
