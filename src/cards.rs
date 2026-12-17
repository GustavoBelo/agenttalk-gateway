//! Link / deep-link cards attached to inbox messages.
//!
//! Cards come from automation (a Hermes agent calling `/v1/notify`) and end up as tappable
//! buttons in the PWA, so the URL scheme is a strict allowlist: anything that could run script
//! or read local files (`javascript:`, `data:`, `file:`, ...) never reaches the page.

use reqwest::Url;
use serde::{Deserialize, Serialize};

pub const MAX_CARDS: usize = 6;
const MAX_TITLE_CHARS: usize = 80;
const MAX_SUBTITLE_CHARS: usize = 160;
const MAX_URL_LEN: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CardKind {
    Waze,
    Maps,
    Tel,
    Link,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkCard {
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    pub url: String,
    pub kind: CardKind,
}

fn has_control_chars(text: &str) -> bool {
    text.chars().any(char::is_control)
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host_str().map(|h| h.trim_matches(['[', ']'])) {
        Some("localhost") => true,
        Some(host) => host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback()),
        None => false,
    }
}

fn valid_tel(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 32
        && path.chars().any(|c| c.is_ascii_digit())
        && path
            .chars()
            .all(|c| c.is_ascii_digit() || "+-.()*#,; ".contains(c))
}

/// `geo:lat,lon` with an optional `?q=` label (RFC 5870), checked structurally.
fn valid_geo(url: &Url) -> bool {
    let coords: Vec<&str> = url
        .path()
        .split(';')
        .next()
        .unwrap_or("")
        .split(',')
        .collect();
    (2..=3).contains(&coords.len()) && coords.iter().all(|c| c.parse::<f64>().is_ok())
}

/// Validates one card and returns it normalized (trimmed texts, canonical URL). `allow_loopback_http`
/// is the test flag that permits `http://` to a loopback host.
pub fn validate_card(card: LinkCard, allow_loopback_http: bool) -> Result<LinkCard, String> {
    let title = card.title.trim().to_string();
    if title.is_empty() || title.chars().count() > MAX_TITLE_CHARS || has_control_chars(&title) {
        return Err(format!(
            "card title must be 1-{MAX_TITLE_CHARS} printable characters"
        ));
    }
    let subtitle = card
        .subtitle
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if let Some(sub) = &subtitle
        && (sub.chars().count() > MAX_SUBTITLE_CHARS || has_control_chars(sub))
    {
        return Err(format!(
            "card subtitle must be at most {MAX_SUBTITLE_CHARS} printable characters"
        ));
    }

    let raw = card.url.trim();
    if raw.is_empty() || raw.len() > MAX_URL_LEN || has_control_chars(raw) {
        return Err("card url is empty, too long or contains control characters".into());
    }
    let url = Url::parse(raw).map_err(|_| "card url is not a valid URL".to_string())?;
    let web_ok = |url: &Url| match url.scheme() {
        "https" => true,
        "http" => allow_loopback_http && is_loopback_host(url),
        _ => false,
    };
    let scheme_ok = match (card.kind, url.scheme()) {
        (CardKind::Tel, "tel") => valid_tel(url.path()),
        (CardKind::Maps, "geo") => valid_geo(&url),
        (CardKind::Waze, "waze") => true,
        (CardKind::Waze | CardKind::Maps | CardKind::Link, _) => web_ok(&url),
        _ => false,
    };
    if !scheme_ok {
        return Err(format!(
            "card url scheme '{}' is not allowed for kind '{}' (allowed: https, waze, tel, geo)",
            url.scheme(),
            serde_json::to_value(card.kind)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default()
        ));
    }
    if matches!(url.scheme(), "https" | "http")
        && (url.host_str().is_none() || !url.username().is_empty() || url.password().is_some())
    {
        return Err("card url must have a host and no embedded credentials".into());
    }
    Ok(LinkCard {
        title,
        subtitle,
        url: url.to_string(),
        kind: card.kind,
    })
}

pub fn validate_cards(
    cards: Vec<LinkCard>,
    allow_loopback_http: bool,
) -> Result<Vec<LinkCard>, String> {
    if cards.len() > MAX_CARDS {
        return Err(format!("at most {MAX_CARDS} cards per message"));
    }
    cards
        .into_iter()
        .map(|c| validate_card(c, allow_loopback_http))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(kind: CardKind, url: &str) -> LinkCard {
        LinkCard {
            title: "Open".into(),
            subtitle: None,
            url: url.into(),
            kind,
        }
    }

    #[test]
    fn accepts_the_allowlisted_schemes_per_kind() {
        for (kind, url) in [
            (CardKind::Waze, "waze://?ll=-23.55,-46.63&navigate=yes"),
            (CardKind::Waze, "https://waze.com/ul?ll=-23.55,-46.63"),
            (CardKind::Maps, "https://maps.google.com/?q=cafe"),
            (CardKind::Maps, "geo:-23.55,-46.63?q=cafe"),
            (CardKind::Tel, "tel:+5511999990000"),
            (CardKind::Link, "https://example.com/a?b=c"),
        ] {
            validate_card(card(kind, url), false).unwrap_or_else(|e| panic!("{url}: {e}"));
        }
    }

    #[test]
    fn rejects_dangerous_or_mismatched_urls() {
        for (kind, url) in [
            (CardKind::Link, "javascript:alert(1)"),
            (CardKind::Link, "JaVaScRiPt:alert(1)"),
            (CardKind::Link, "data:text/html,<script>1</script>"),
            (CardKind::Link, "file:///etc/passwd"),
            (CardKind::Link, "http://example.com/"),
            (CardKind::Link, "http://127.0.0.1/"),
            (CardKind::Link, "intent://x#Intent;scheme=a;end"),
            (CardKind::Link, "waze://?ll=1,2"),
            (CardKind::Link, "tel:+5511999990000"),
            (CardKind::Tel, "https://example.com/"),
            (CardKind::Tel, "tel:javascript"),
            (CardKind::Maps, "geo:abc,def"),
            (CardKind::Link, "https://user:pw@example.com/"),
            (CardKind::Link, "https://exa\nmple.com/"),
            (CardKind::Link, ""),
        ] {
            assert!(validate_card(card(kind, url), false).is_err(), "{url}");
        }
    }

    #[test]
    fn loopback_http_needs_the_test_flag() {
        let c = card(CardKind::Link, "http://127.0.0.1:8080/x");
        assert!(validate_card(c.clone(), false).is_err());
        assert!(validate_card(c, true).is_ok());
        assert!(validate_card(card(CardKind::Link, "http://example.com/"), true).is_err());
    }

    #[test]
    fn limits_title_subtitle_and_count() {
        let mut c = card(CardKind::Link, "https://example.com/");
        c.title = "x".repeat(81);
        assert!(validate_card(c, false).is_err());
        let mut c = card(CardKind::Link, "https://example.com/");
        c.subtitle = Some("y".repeat(161));
        assert!(validate_card(c, false).is_err());
        let many = vec![card(CardKind::Link, "https://example.com/"); MAX_CARDS + 1];
        assert!(validate_cards(many, false).is_err());
    }
}
