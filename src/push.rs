//! Web Push sender: VAPID application-server keys (RFC 8292), RFC 8291 `aes128gcm` payload
//! encryption and an SSRF guard for subscription endpoints. The crypto only uses ring, reqwest
//! and base64,
//! which the gateway already depends on.

use std::error::Error as StdError;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD};
use chrono::Utc;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use ring::aead::{AES_128_GCM, Aad, LessSafeKey, Nonce, UnboundKey};
use ring::agreement::{ECDH_P256, EphemeralPrivateKey, UnparsedPublicKey, agree_ephemeral};
use ring::hkdf::{HKDF_SHA256, KeyType, Salt};
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{ECDSA_P256_SHA256_FIXED_SIGNING, EcdsaKeyPair, KeyPair};
use serde_json::json;
use thiserror::Error;

/// Largest plaintext that fits one `aes128gcm` record of the 4096-byte record size we send.
pub const MAX_PAYLOAD_BYTES: usize = 4096 - 1 - 16;
const RECORD_SIZE: u32 = 4096;
const SEND_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Error)]
#[error("{0}")]
pub struct PushError(pub String);

type PushResult<T> = std::result::Result<T, PushError>;

/// Length-specified HKDF output type required by `ring::hkdf::Okm::fill`.
struct HkdfLen(usize);

impl KeyType for HkdfLen {
    fn len(&self) -> usize {
        self.0
    }
}

fn hkdf(salt: &[u8], ikm: &[u8], info: &[u8], out: &mut [u8]) -> PushResult<()> {
    Salt::new(HKDF_SHA256, salt)
        .extract(ikm)
        .expand(&[info], HkdfLen(out.len()))
        .map_err(|_| PushError("HKDF expand failed".into()))?
        .fill(out)
        .map_err(|_| PushError("HKDF fill failed".into()))
}

#[derive(Debug)]
pub struct VapidKeyPair {
    pkcs8_der: Vec<u8>,
    key_pair: EcdsaKeyPair,
}

impl VapidKeyPair {
    pub fn generate() -> PushResult<Self> {
        let rng = SystemRandom::new();
        let doc = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng)
            .map_err(|e| PushError(format!("failed to generate P-256 VAPID keypair: {e}")))?;
        let pkcs8_der = doc.as_ref().to_vec();
        Self::from_pkcs8(&pkcs8_der)
    }

    pub fn from_pkcs8_b64(encoded: &str) -> PushResult<Self> {
        let clean = encoded.trim();
        let pkcs8_der = URL_SAFE_NO_PAD
            .decode(clean)
            .or_else(|_| URL_SAFE.decode(clean))
            .or_else(|_| STANDARD.decode(clean))
            .map_err(|e| PushError(format!("failed to base64-decode VAPID private key: {e}")))?;
        Self::from_pkcs8(&pkcs8_der)
    }

    fn from_pkcs8(pkcs8_der: &[u8]) -> PushResult<Self> {
        let rng = SystemRandom::new();
        let key_pair = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8_der, &rng)
            .map_err(|e| PushError(format!("invalid P-256 PKCS#8 VAPID key: {e}")))?;
        Ok(Self {
            pkcs8_der: pkcs8_der.to_vec(),
            key_pair,
        })
    }

    /// Loads a PKCS#8 private key and refuses group/other access: anyone holding this key can
    /// push to every subscription of this origin.
    pub fn load_from_file(path: &Path) -> PushResult<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(path)
                .map_err(|e| PushError(format!("failed to stat VAPID key file: {e}")))?
                .permissions()
                .mode();
            if mode & 0o077 != 0 {
                return Err(PushError(
                    "VAPID private key file must not be accessible by group or others (chmod 0600)"
                        .into(),
                ));
            }
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| PushError(format!("failed to read VAPID key file: {e}")))?;
        Self::from_pkcs8_b64(&raw)
    }

    pub fn private_key_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(&self.pkcs8_der)
    }

    /// Uncompressed 65-byte P-256 public key (`0x04 || X || Y`) as base64url, the form
    /// `PushManager.subscribe({ applicationServerKey })` and RFC 8292 expect.
    pub fn public_key_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.key_pair.public_key().as_ref())
    }

    fn build_vapid_authorization(
        &self,
        endpoint: &str,
        subject: &str,
        ttl_secs: i64,
    ) -> PushResult<String> {
        let audience = endpoint_origin(endpoint)?;
        let exp = Utc::now().timestamp() + ttl_secs.clamp(60, 86_400);
        let header_b64 = URL_SAFE_NO_PAD.encode(br#"{"typ":"JWT","alg":"ES256"}"#);
        let claims = json!({ "aud": audience, "exp": exp, "sub": subject });
        let claims_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims).unwrap_or_default());
        let signing_input = format!("{header_b64}.{claims_b64}");
        let rng = SystemRandom::new();
        let sig = self
            .key_pair
            .sign(&rng, signing_input.as_bytes())
            .map_err(|e| PushError(format!("VAPID ES256 sign failed: {e}")))?;
        Ok(format!(
            "vapid t={signing_input}.{}, k={}",
            URL_SAFE_NO_PAD.encode(sig.as_ref()),
            self.public_key_b64()
        ))
    }
}

/// Generates a new VAPID keypair and writes `vapid.key` (mode 0600) and `vapid.pub` into `dir`.
/// An existing `vapid.key` is never replaced: every stored subscription is bound to the public
/// key it was created with, so a silent rotation would orphan them all.
pub fn generate_vapid_keys_into(dir: &Path) -> PushResult<(PathBuf, PathBuf)> {
    let priv_path = dir.join("vapid.key");
    let pub_path = dir.join("vapid.pub");
    if priv_path.exists() || pub_path.exists() {
        return Err(PushError(format!(
            "refusing to overwrite existing VAPID key files in {}",
            dir.display()
        )));
    }
    let pair = VapidKeyPair::generate()?;
    fs::create_dir_all(dir)
        .map_err(|e| PushError(format!("failed to create directory {}: {e}", dir.display())))?;
    // Created with restrictive permissions from the start so the key is never briefly world-readable.
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(&priv_path)
        .and_then(|mut f| {
            use std::io::Write;
            writeln!(f, "{}", pair.private_key_b64())
        })
        .map_err(|e| PushError(format!("failed to write VAPID private key: {e}")))?;
    fs::write(&pub_path, format!("{}\n", pair.public_key_b64()))
        .map_err(|e| PushError(format!("failed to write VAPID public key: {e}")))?;
    Ok((priv_path, pub_path))
}

/// Encrypts a Web Push payload with RFC 8291 `aes128gcm` content coding for one subscription.
pub fn encrypt_aes128gcm(
    p256dh_b64: &str,
    auth_b64: &str,
    plaintext: &[u8],
) -> PushResult<Vec<u8>> {
    if plaintext.len() > MAX_PAYLOAD_BYTES {
        return Err(PushError(format!(
            "push payload of {} bytes exceeds the {}-byte record",
            plaintext.len(),
            MAX_PAYLOAD_BYTES
        )));
    }
    let ua_public = decode_b64_flexible(p256dh_b64)?;
    if ua_public.len() != 65 || ua_public[0] != 0x04 {
        return Err(PushError(
            "subscriber p256dh must be a 65-byte uncompressed P-256 point".into(),
        ));
    }
    let auth_secret = decode_b64_flexible(auth_b64)?;
    if auth_secret.len() != 16 {
        return Err(PushError("subscriber auth secret must be 16 bytes".into()));
    }

    let rng = SystemRandom::new();
    let as_private = EphemeralPrivateKey::generate(&ECDH_P256, &rng)
        .map_err(|e| PushError(format!("failed to generate ephemeral ECDH key: {e}")))?;
    let as_public_bytes = as_private
        .compute_public_key()
        .map_err(|e| PushError(format!("failed to compute ephemeral public key: {e}")))?
        .as_ref()
        .to_vec();

    let peer_pub = UnparsedPublicKey::new(&ECDH_P256, &ua_public);
    let ecdh_secret = agree_ephemeral(as_private, &peer_pub, |shared| shared.to_vec())
        .map_err(|_| PushError("ECDH key agreement failed".into()))?;

    let mut key_info = Vec::with_capacity(14 + ua_public.len() + as_public_bytes.len());
    key_info.extend_from_slice(b"WebPush: info\0");
    key_info.extend_from_slice(&ua_public);
    key_info.extend_from_slice(&as_public_bytes);

    let mut ikm = [0u8; 32];
    hkdf(&auth_secret, &ecdh_secret, &key_info, &mut ikm)?;

    let mut salt_bytes = [0u8; 16];
    rng.fill(&mut salt_bytes)
        .map_err(|_| PushError("failed to generate content encryption salt".into()))?;

    let mut cek = [0u8; 16];
    hkdf(
        &salt_bytes,
        &ikm,
        b"Content-Encoding: aes128gcm\0",
        &mut cek,
    )?;
    let mut nonce_bytes = [0u8; 12];
    hkdf(
        &salt_bytes,
        &ikm,
        b"Content-Encoding: nonce\0",
        &mut nonce_bytes,
    )?;

    // RFC 8188 delimiter `0x02` marks the final record.
    let mut buffer = Vec::with_capacity(plaintext.len() + 1 + 16);
    buffer.extend_from_slice(plaintext);
    buffer.push(0x02);

    let unbound = UnboundKey::new(&AES_128_GCM, &cek)
        .map_err(|_| PushError("AES-128-GCM key init failed".into()))?;
    LessSafeKey::new(unbound)
        .seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce_bytes),
            Aad::empty(),
            &mut buffer,
        )
        .map_err(|_| PushError("AES-128-GCM encryption failed".into()))?;

    let mut body = Vec::with_capacity(21 + as_public_bytes.len() + buffer.len());
    body.extend_from_slice(&salt_bytes);
    body.extend_from_slice(&RECORD_SIZE.to_be_bytes());
    body.push(as_public_bytes.len() as u8);
    body.extend_from_slice(&as_public_bytes);
    body.extend_from_slice(&buffer);
    Ok(body)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PushSendOutcome {
    Delivered(u16),
    Expired(u16),
    RetryableFailure(String),
    PermanentFailure(String),
}

/// POSTs one encrypted payload to a push service endpoint with VAPID authorization.
pub async fn send_web_push(
    client: &reqwest::Client,
    vapid: &VapidKeyPair,
    subject: &str,
    endpoint: &str,
    p256dh: &str,
    auth: &str,
    payload_bytes: &[u8],
) -> PushSendOutcome {
    let auth_header = match vapid.build_vapid_authorization(endpoint, subject, 12 * 3600) {
        Ok(h) => h,
        Err(err) => return PushSendOutcome::PermanentFailure(err.to_string()),
    };
    let encrypted = match encrypt_aes128gcm(p256dh, auth, payload_bytes) {
        Ok(b) => b,
        Err(err) => return PushSendOutcome::PermanentFailure(err.to_string()),
    };

    let resp = client
        .post(endpoint)
        .header("Authorization", auth_header)
        .header("Content-Encoding", "aes128gcm")
        .header("Content-Type", "application/octet-stream")
        .header("TTL", "86400")
        .header("Urgency", "high")
        .timeout(SEND_TIMEOUT)
        .body(encrypted)
        .send()
        .await;

    match resp {
        Ok(r) => {
            let code = r.status().as_u16();
            if r.status().is_success() {
                PushSendOutcome::Delivered(code)
            } else if code == 404 || code == 410 {
                PushSendOutcome::Expired(code)
            } else if code == 429 || code >= 500 {
                PushSendOutcome::RetryableFailure(format!("push service returned HTTP {code}"))
            } else {
                PushSendOutcome::PermanentFailure(format!("push service returned HTTP {code}"))
            }
        }
        Err(err) => {
            if let Some(reason) = find_push_error(&err) {
                PushSendOutcome::PermanentFailure(reason)
            } else {
                PushSendOutcome::RetryableFailure(err.without_url().to_string())
            }
        }
    }
}

fn find_push_error(err: &(dyn StdError + 'static)) -> Option<String> {
    let mut cur: Option<&(dyn StdError + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(pe) = e.downcast_ref::<PushError>() {
            return Some(pe.to_string());
        }
        cur = e.source();
    }
    None
}

fn decode_b64_flexible(raw: &str) -> PushResult<Vec<u8>> {
    let trimmed = raw.trim();
    URL_SAFE_NO_PAD
        .decode(trimmed)
        .or_else(|_| URL_SAFE.decode(trimmed))
        .or_else(|_| STANDARD.decode(trimmed))
        .map_err(|e| PushError(format!("base64 decode failed: {e}")))
}

/// Rejects subscription keys that could never encrypt a payload: `p256dh` is an uncompressed
/// P-256 point (65 bytes) and `auth` a 16-byte secret.
pub fn validate_subscription_keys(p256dh: &str, auth: &str) -> PushResult<()> {
    let key = decode_b64_flexible(p256dh)?;
    if key.len() != 65 || key[0] != 0x04 {
        return Err(PushError(
            "push subscription p256dh must be an uncompressed P-256 public key".into(),
        ));
    }
    if decode_b64_flexible(auth)?.len() != 16 {
        return Err(PushError(
            "push subscription auth must be a 16-byte secret".into(),
        ));
    }
    Ok(())
}

fn endpoint_origin(endpoint: &str) -> PushResult<String> {
    let parsed =
        reqwest::Url::parse(endpoint).map_err(|_| PushError("invalid push endpoint URL".into()))?;
    let host = parsed
        .host_str()
        .ok_or_else(|| PushError("push endpoint URL missing host".into()))?;
    match parsed.port() {
        Some(port) => Ok(format!("{}://{host}:{port}", parsed.scheme())),
        None => Ok(format!("{}://{host}", parsed.scheme())),
    }
}

pub fn is_blocked_ip(ip: std::net::IpAddr) -> bool {
    use std::net::IpAddr;
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || o[0] == 0
                // carrier-grade NAT range (also used by Tailscale)
                || (o[0] == 100 && (o[1] & 0xc0) == 0x40)
                // RFC 2544 benchmarking range (198.18.0.0/15)
                || (o[0] == 198 && (o[1] & 0xfe) == 18)
                // RFC 1112 reserved range (240.0.0.0/4)
                || o[0] >= 240
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_blocked_ip(IpAddr::V4(v4));
            }
            // Reject deprecated IPv4-compatible IPv6 addresses (::/96, e.g. ::127.0.0.1).
            if v6.to_ipv4().is_some() {
                return true;
            }
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                // fc00::/7 unique local, fe80::/10 link-local
                || (seg[0] & 0xfe00) == 0xfc00
                || (seg[0] & 0xffc0) == 0xfe80
                // 64:ff9b::/96 and 64:ff9b:1::/48 embed IPv4 addresses (NAT64)
                || seg[0] == 0x64 && seg[1] == 0xff9b && (seg[2] == 0 || seg[2] == 1)
        }
    }
}

/// Validates a Web Push endpoint before it is stored. Push services are public HTTPS hosts;
/// accepting anything else would let a logged-in user turn the gateway into a request client
/// for internal services.
pub fn validate_push_endpoint(endpoint: &str, allow_private: bool) -> PushResult<reqwest::Url> {
    let url = reqwest::Url::parse(endpoint.trim())
        .map_err(|_| PushError("push subscription endpoint must be a valid URL".into()))?;
    if url.scheme() != "https" && !(allow_private && url.scheme() == "http") {
        return Err(PushError(
            "push subscription endpoint must use https://".into(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(PushError(
            "push subscription endpoint must not contain credentials".into(),
        ));
    }
    if url.fragment().is_some() {
        return Err(PushError(
            "push subscription endpoint must not contain a fragment".into(),
        ));
    }
    if allow_private {
        return Ok(url);
    }
    let host = url
        .host_str()
        .ok_or_else(|| PushError("push subscription endpoint has no host".into()))?
        .trim_matches(['[', ']'])
        .to_ascii_lowercase();
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        if is_blocked_ip(ip) {
            return Err(PushError(
                "push subscription endpoint must not target a private address".into(),
            ));
        }
    } else if host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || !host.contains('.')
    {
        return Err(PushError(
            "push subscription endpoint must be a public hostname".into(),
        ));
    }
    Ok(url)
}

async fn resolve_and_validate_host(
    host: &str,
    port: u16,
    allow_private: bool,
) -> PushResult<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|_| PushError("push subscription endpoint host could not be resolved".into()))?
        .collect();
    if addrs.is_empty() {
        return Err(PushError(
            "push subscription endpoint host could not be resolved".into(),
        ));
    }
    if !allow_private && addrs.iter().any(|addr| is_blocked_ip(addr.ip())) {
        return Err(PushError(
            "push subscription endpoint resolves to a private address".into(),
        ));
    }
    Ok(addrs)
}

/// Like [`validate_push_endpoint`], but also resolves public hostnames so a DNS name pointing
/// at a private address is rejected immediately at subscription time.
pub async fn validate_push_endpoint_resolved(
    endpoint: &str,
    allow_private: bool,
) -> PushResult<reqwest::Url> {
    let url = validate_push_endpoint(endpoint, allow_private)?;
    if allow_private {
        return Ok(url);
    }
    let host = url.host_str().unwrap_or_default().trim_matches(['[', ']']);
    if host.parse::<std::net::IpAddr>().is_ok() {
        return Ok(url);
    }
    let port = url.port_or_known_default().unwrap_or(443);
    resolve_and_validate_host(host, port, false).await?;
    Ok(url)
}

/// Custom DNS resolver pinned onto [`WebPushSender`]'s `reqwest::Client`. It resolves once per
/// connection, rejects the host if any returned IP is blocked, and hands those exact validated
/// addresses directly to reqwest so a DNS rebind cannot slip in between validation and connect.
struct SafePushResolver {
    allow_private: bool,
}

impl Resolve for SafePushResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let allow_private = self.allow_private;
        let host = name.as_str().trim_matches(['[', ']']).to_string();
        Box::pin(async move {
            let addrs = resolve_and_validate_host(&host, 0, allow_private)
                .await
                .map_err(|e| Box::new(e) as Box<dyn StdError + Send + Sync>)?;
            let iter: Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

/// Sends pushes on behalf of the gateway. One instance lives in `GatewayState`.
pub struct WebPushSender {
    vapid: VapidKeyPair,
    subject: String,
    allow_private: bool,
    http: reqwest::Client,
}

impl WebPushSender {
    pub fn new(vapid: VapidKeyPair, subject: String, allow_private: bool) -> PushResult<Self> {
        // Redirects are not followed and DNS goes through `SafePushResolver`: a push service
        // bouncing the request or rebinding DNS cannot sidestep the endpoint guard.
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .dns_resolver(Arc::new(SafePushResolver { allow_private }))
            .build()
            .map_err(|e| PushError(format!("failed to build Web Push HTTP client: {e}")))?;
        Ok(Self {
            vapid,
            subject,
            allow_private,
            http,
        })
    }

    pub fn public_key_b64(&self) -> String {
        self.vapid.public_key_b64()
    }

    /// Delivers one encrypted payload to a stored subscription. Syntactic/IP-literal rules run
    /// upfront; hostname DNS validation runs atomically inside `SafePushResolver` on connect.
    pub async fn send(
        &self,
        endpoint: &str,
        p256dh: &str,
        auth: &str,
        payload: &[u8],
    ) -> PushSendOutcome {
        if let Err(err) = validate_push_endpoint(endpoint, self.allow_private) {
            return PushSendOutcome::PermanentFailure(err.to_string());
        }
        send_web_push(
            &self.http,
            &self.vapid,
            &self.subject,
            endpoint,
            p256dh,
            auth,
            payload,
        )
        .await
    }
}

/// A VAPID `sub` (RFC 8292): an `https:` URL or a `mailto:` address that identifies the
/// operator to push services. Kept here so the config loader and the sender agree.
pub fn validate_vapid_subject(raw: &str) -> PushResult<String> {
    let trimmed = raw.trim();
    let invalid =
        || PushError("web.push.subject must be an https:// URL or a mailto: address".into());
    let url = reqwest::Url::parse(trimmed).map_err(|_| invalid())?;
    match url.scheme() {
        "https" if url.host_str().is_some_and(|h| !h.is_empty()) => {}
        "mailto" if url.path().contains('@') => {}
        _ => return Err(invalid()),
    }
    Ok(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::signature::{ECDSA_P256_SHA256_FIXED, VerificationAlgorithm};

    /// Receiver side of RFC 8291, so the test proves the wire format instead of round-tripping
    /// through the sender's own code paths.
    fn decrypt_aes128gcm(
        ua_private: EphemeralPrivateKey,
        auth_secret: [u8; 16],
        body: &[u8],
    ) -> Vec<u8> {
        let rs = u32::from_be_bytes(body[16..20].try_into().unwrap());
        let idlen = body[20] as usize;
        let sender_public = &body[21..21 + idlen];
        let ciphertext = &body[21 + idlen..];
        let ua_public = ua_private.compute_public_key().unwrap();
        let ua_public = ua_public.as_ref();
        let peer = ring::agreement::UnparsedPublicKey::new(&ECDH_P256, sender_public);
        let secret = agree_ephemeral(ua_private, &peer, |s| s.to_vec()).unwrap();
        assert_eq!(rs, RECORD_SIZE);
        assert_eq!(idlen, 65);
        assert_eq!(sender_public[0], 0x04);

        let mut info = b"WebPush: info\0".to_vec();
        info.extend_from_slice(ua_public);
        info.extend_from_slice(sender_public);
        let mut ikm = [0u8; 32];
        hkdf(&auth_secret, &secret, &info, &mut ikm).unwrap();
        let mut cek = [0u8; 16];
        let mut nonce = [0u8; 12];
        hkdf(
            &body[..16],
            &ikm,
            b"Content-Encoding: aes128gcm\0",
            &mut cek,
        )
        .unwrap();
        hkdf(&body[..16], &ikm, b"Content-Encoding: nonce\0", &mut nonce).unwrap();

        let mut buffer = ciphertext.to_vec();
        let key = LessSafeKey::new(UnboundKey::new(&AES_128_GCM, &cek).unwrap());
        let plain = key
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::empty(),
                &mut buffer,
            )
            .unwrap();
        assert_eq!(plain.last(), Some(&0x02), "missing final-record delimiter");
        plain[..plain.len() - 1].to_vec()
    }

    /// One browser subscription: its P-256 key id, auth secret and private key.
    fn subscription() -> (String, [u8; 16], EphemeralPrivateKey) {
        let rng = SystemRandom::new();
        let ua = EphemeralPrivateKey::generate(&ECDH_P256, &rng).unwrap();
        let p256dh = URL_SAFE_NO_PAD.encode(ua.compute_public_key().unwrap().as_ref());
        (p256dh, [7u8; 16], ua)
    }

    #[test]
    fn aes128gcm_payload_matches_rfc8291_wire_format() {
        let (p256dh, auth, ua) = subscription();
        let auth_b64 = URL_SAFE_NO_PAD.encode(auth);
        let payload = br#"{"title":"Rota pronta","body":"Abra o app"}"#;
        let body = encrypt_aes128gcm(&p256dh, &auth_b64, payload).unwrap();
        assert_eq!(decrypt_aes128gcm(ua, auth, &body), payload.to_vec());

        assert!(encrypt_aes128gcm(&p256dh, &auth_b64, &vec![0u8; MAX_PAYLOAD_BYTES + 1]).is_err());
        assert!(encrypt_aes128gcm("AAAA", &auth_b64, payload).is_err());
        assert!(encrypt_aes128gcm(&p256dh, "AAAA", payload).is_err());
        // Standard base64 with padding, as some clients serialise it, is accepted too.
        let p256dh_std = STANDARD.encode(URL_SAFE_NO_PAD.decode(&p256dh).unwrap());
        assert!(encrypt_aes128gcm(&p256dh_std, &auth_b64, payload).is_ok());
    }

    #[test]
    fn vapid_token_is_an_es256_jwt_bound_to_the_endpoint_origin() {
        let pair = VapidKeyPair::generate().unwrap();
        let header = pair
            .build_vapid_authorization(
                "https://push.example.com/send/abc",
                "mailto:ops@example.com",
                3600,
            )
            .unwrap();
        let (scheme, rest) = header.split_once(' ').unwrap();
        assert_eq!(scheme, "vapid");
        let mut parts = rest.splitn(2, ", k=");
        let jwt = parts.next().unwrap().strip_prefix("t=").unwrap();
        assert_eq!(parts.next().unwrap(), pair.public_key_b64());

        let segments: Vec<&str> = jwt.split('.').collect();
        assert_eq!(segments.len(), 3);
        let [h, c, s] = segments[..] else {
            unreachable!("checked above");
        };
        assert_eq!(h, URL_SAFE_NO_PAD.encode(br#"{"typ":"JWT","alg":"ES256"}"#));
        let claims: serde_json::Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(c).unwrap()).unwrap();
        assert_eq!(claims["aud"], "https://push.example.com");
        assert_eq!(claims["sub"], "mailto:ops@example.com");
        let exp = claims["exp"].as_i64().unwrap();
        let now = Utc::now().timestamp();
        assert!(
            (now + 3590..=now + 3600).contains(&exp),
            "exp {exp} now {now}"
        );
        let signature = URL_SAFE_NO_PAD.decode(s).unwrap();
        ECDSA_P256_SHA256_FIXED
            .verify(
                pair.key_pair.public_key().as_ref().into(),
                format!("{h}.{c}").as_bytes().into(),
                signature.as_slice().into(),
            )
            .unwrap();

        // The port belongs to the audience, and a credential-free origin is required.
        let ported = pair
            .build_vapid_authorization(
                "https://push.example.com:8443/send/abc",
                "https://example.com/contact",
                1,
            )
            .unwrap();
        let ported_jwt = ported
            .strip_prefix("vapid t=")
            .unwrap()
            .split_once(", k=")
            .unwrap()
            .0;
        let ported_claims: serde_json::Value = serde_json::from_slice(
            &URL_SAFE_NO_PAD
                .decode(ported_jwt.split('.').nth(1).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(ported_claims["aud"], "https://push.example.com:8443");
        assert_eq!(ported_claims["sub"], "https://example.com/contact");
        assert!(
            pair.build_vapid_authorization("not a url", "https://example.com", 1)
                .is_err()
        );
    }

    #[test]
    fn key_files_are_private_and_never_overwritten() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("keys");
        let (priv_path, pub_path) = generate_vapid_keys_into(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&priv_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let loaded = VapidKeyPair::load_from_file(&priv_path).unwrap();
        let pub_text = fs::read_to_string(&pub_path).unwrap();
        assert_eq!(pub_text.trim(), loaded.public_key_b64());
        assert_eq!(
            loaded.private_key_b64(),
            fs::read_to_string(&priv_path).unwrap().trim()
        );

        let err = generate_vapid_keys_into(&dir).unwrap_err().to_string();
        assert!(err.contains("refusing to overwrite"), "{err}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let loose = tmp.path().join("loose.key");
            fs::write(&loose, loaded.private_key_b64()).unwrap();
            fs::set_permissions(&loose, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(VapidKeyPair::load_from_file(&loose).is_err());
            fs::set_permissions(&loose, fs::Permissions::from_mode(0o600)).unwrap();
            assert!(VapidKeyPair::load_from_file(&loose).is_ok());
        }
        assert!(VapidKeyPair::from_pkcs8_b64("not base64!!").is_err());
    }

    #[test]
    fn rejects_http_private_and_credentialed_endpoints_unless_testing() {
        for ep in [
            "http://push.example.com/x",
            "http://127.0.0.1:8787",
            "https://127.0.0.1/x",
            "https://localhost/x",
            "https://foo.localhost/x",
            "https://[::1]/x",
            "https://10.1.2.3/x",
            "https://172.16.0.5/x",
            "https://192.168.1.10/x",
            "https://169.254.169.254/latest/meta-data",
            "https://100.64.0.1/x",
            "https://0.0.0.0/x",
            "https://[fc00::1]/x",
            "https://[fd12:3456::1]/x",
            "https://[fe80::1]/x",
            "https://[::ffff:127.0.0.1]/x",
            "https://[::127.0.0.1]/x",
            "https://[::8.8.8.8]/x",
            "https://[ff02::1]/x",
            "https://224.0.0.1/x",
            "https://198.18.0.1/x",
            "https://198.19.255.254/x",
            "https://240.0.0.1/x",
            "https://[64:ff9b::7f00:1]/x",
            "https://user:pw@push.example.com/x",
            "https://push.example.com/x#frag",
            "https://intranet/x",
            "https://printer.local/x",
            "ftp://push.example.com/x",
        ] {
            assert!(validate_push_endpoint(ep, false).is_err(), "{ep}");
        }
        assert!(validate_push_endpoint("https://fcm.googleapis.com/fcm/send/abc", false).is_ok());
        // Edge/WNS push endpoints carry a query token and must be allowed.
        assert!(
            validate_push_endpoint(
                "https://wns2-bl2p.notify.windows.com/?token=AwYAAABtest",
                false
            )
            .is_ok()
        );
        assert!(validate_push_endpoint("https://8.8.8.8/x", false).is_ok());
        assert!(validate_push_endpoint("https://[2606:4700::1]/x", false).is_ok());
        assert!(validate_push_endpoint("http://127.0.0.1:8787/x", true).is_ok());
    }

    #[tokio::test]
    async fn resolved_validation_handles_ipv6_literals_and_blocks_private_dns() {
        // Public IPv6 literal must pass without invoking DNS (requires stripping both `[` and `]`).
        assert!(
            validate_push_endpoint_resolved("https://[2606:4700::1]/push?token=1", false)
                .await
                .is_ok()
        );
        // Deprecated IPv4-compatible IPv6 and multicast are rejected.
        assert!(
            validate_push_endpoint_resolved("https://[::127.0.0.1]/push", false)
                .await
                .is_err()
        );
        assert!(
            validate_push_endpoint_resolved("https://[ff02::1]/push", false)
                .await
                .is_err()
        );
        // SafePushResolver rejects private DNS resolution when allow_private is false.
        assert!(
            resolve_and_validate_host("localhost", 443, false)
                .await
                .is_err()
        );
        assert!(
            resolve_and_validate_host("localhost", 443, true)
                .await
                .is_ok()
        );
    }

    #[test]
    fn vapid_subject_must_be_https_or_mailto() {
        assert_eq!(
            validate_vapid_subject(" https://example.com/contact ").unwrap(),
            "https://example.com/contact"
        );
        assert_eq!(
            validate_vapid_subject("mailto:ops@example.com").unwrap(),
            "mailto:ops@example.com"
        );
        for bad in [
            "http://example.com",
            "mailto:nobody",
            "example.com",
            "",
            "ftp://x.example",
        ] {
            assert!(validate_vapid_subject(bad).is_err(), "{bad}");
        }
    }
}
