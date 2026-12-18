//! Instant link cards during a live call.
//!
//! Delegating "send me the route" to the backend agent takes ~20 s; this path stores the same
//! inbox message `/v1/notify` would and pushes it to the open PWA over the live socket, so the
//! card is on screen while the model is still talking. No Web Push: the user is in the app.

use std::sync::Arc;

use reqwest::Url;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::cards::{CardKind, LinkCard, validate_card};
use crate::config::TokenPrincipal;
use crate::server::GatewayState;
use crate::voice::LiveServerEvent;
use crate::voice::coding_dispatch::CodingDispatchRegistry;
use crate::voice::delegation::is_portuguese;
use crate::web_api::message_json;

pub const SHOW_LINK_TOOL: &str = "show_link";
pub const SHOW_LINK_MARKER: &str = "SHOW_LINK";
const MAX_TEXT_CHARS: usize = 300;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShowLinkArgs {
    pub kind: Option<String>,
    pub title: String,
    pub url: String,
    pub text: Option<String>,
}

impl ShowLinkArgs {
    pub fn from_tool_args(args: &Value) -> Self {
        let field = |key: &str| {
            args.get(key)
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        Self {
            kind: field("kind"),
            title: field("title").unwrap_or_default(),
            url: field("url").unwrap_or_default(),
            text: field("text"),
        }
    }
}

/// The marker line, wherever the model put it: models add a lead-in, backticks or lowercase.
fn marker_rest(text: &str) -> Option<&str> {
    text.lines().find_map(|line| {
        let line = line.trim().trim_matches('`').trim();
        let head = line.get(..SHOW_LINK_MARKER.len())?;
        let rest = &line[SHOW_LINK_MARKER.len()..];
        (head.eq_ignore_ascii_case(SHOW_LINK_MARKER) && rest.starts_with(char::is_whitespace))
            .then_some(rest)
    })
}

/// Whether a Codex handoff is a link-card request (well-formed or not).
pub fn is_marker(text: &str) -> bool {
    marker_rest(text).is_some()
}

/// Parses `SHOW_LINK <kind> | <title> | <url-or-place> | <text>` (kind and text may be empty).
pub fn parse_marker(text: &str) -> Option<ShowLinkArgs> {
    let rest = marker_rest(text)?;
    let mut parts = rest.splitn(4, '|').map(str::trim);
    let kind = parts.next()?.to_string();
    let title = parts.next()?.to_string();
    let url = parts.next()?.to_string();
    let text = parts.next().unwrap_or("").to_string();
    Some(ShowLinkArgs {
        kind: Some(kind).filter(|k| !k.is_empty()),
        title,
        url,
        text: Some(text).filter(|t| !t.is_empty()),
    })
}

/// Function declaration for Gemini Live. Blocking on purpose: the answer is instant and the
/// model should wait for it before telling the user the card is on screen.
pub fn tool_declaration() -> Value {
    json!({
        "name": SHOW_LINK_TOOL,
        "description": "Show a tappable link card on the user's screen right now (route in Waze or Google Maps, a web link, a phone number to call). Instant; it is also saved in the user's Mensagens list. Use it instead of delegating when the user asks for a route, a link, a phone number or to send something to their phone during the call.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "title": { "type": "STRING", "description": "Short card title, a few words." },
                "url": {
                    "type": "STRING",
                    "description": "An https:// URL or tel: number. For kind waze or maps it may instead be an address, a place name or 'lat,lon'; for tel a phone number."
                },
                "text": { "type": "STRING", "description": "Optional one-line message shown with the card." },
                "kind": {
                    "type": "STRING",
                    "enum": ["waze", "maps", "tel", "link"],
                    "description": "Card type; optional, inferred from the url when omitted."
                }
            },
            "required": ["title", "url"]
        }
    })
}

/// Instructions for every live session (the tool/marker exists whether or not coding dispatch
/// is enabled).
pub fn prompt_addendum(language: &str, via_marker: bool) -> String {
    let pt = is_portuguese(language);
    let how = match (via_marker, pt) {
        (false, true) => format!("chame a ferramenta {SHOW_LINK_TOOL}"),
        (false, false) => format!("call the {SHOW_LINK_TOOL} tool"),
        (true, true) => format!(
            "delegue exatamente no formato `{SHOW_LINK_MARKER} <waze|maps|tel|link> | <título curto> | <url, endereço ou lat,lon> | <texto curto>`"
        ),
        (true, false) => format!(
            "hand off exactly in the form `{SHOW_LINK_MARKER} <waze|maps|tel|link> | <short title> | <url, address or lat,lon> | <short text>`"
        ),
    };
    if pt {
        format!(
            "LINKS NA TELA:\nQuando o usuário pedir uma rota (Waze ou Maps), um link, um número \
             de telefone ou pedir para mandar algo no celular durante a chamada, {how}. É \
             instantâneo: NÃO delegue isso ao agente backend. Para rotas, passe o endereço ou \
             lugar no lugar da URL. Depois diga, em poucas palavras, que já está na tela."
        )
    } else {
        format!(
            "LINKS ON SCREEN:\nWhen the user asks during the call for a route (Waze or Maps), a \
             link, a phone number, or to send something to their phone, {how}. It is instant: do \
             NOT delegate it to the backend agent. For routes, pass the address or place instead \
             of a URL. Then say briefly that it is on screen."
        )
    }
}

fn looks_like_scheme_url(raw: &str) -> bool {
    match raw.split_once(':') {
        Some((scheme, _)) => {
            scheme.len() >= 2
                && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
        }
        None => false,
    }
}

fn is_lat_lon(raw: &str) -> bool {
    let Some((lat, lon)) = raw.split_once(',') else {
        return false;
    };
    let ok = |s: &str, max: f64| {
        let digits = s.strip_prefix('-').unwrap_or(s);
        !digits.is_empty()
            && digits.chars().all(|c| c.is_ascii_digit() || c == '.')
            && digits.matches('.').count() <= 1
            && !digits.starts_with('.')
            && !digits.ends_with('.')
            && s.parse::<f64>().is_ok_and(|v| v.abs() <= max)
    };
    ok(lat, 90.0) && ok(lon, 180.0)
}

fn encode_query(pairs: &[(&str, &str)]) -> String {
    let mut url = Url::parse("https://x.invalid/").expect("static url");
    url.query_pairs_mut().extend_pairs(pairs.iter().copied());
    url.query().unwrap_or_default().to_string()
}

fn parse_kind(raw: Option<&str>) -> Result<Option<CardKind>, String> {
    match raw.map(str::to_ascii_lowercase).as_deref() {
        None | Some("") => Ok(None),
        Some("waze") => Ok(Some(CardKind::Waze)),
        Some("maps") => Ok(Some(CardKind::Maps)),
        Some("tel") => Ok(Some(CardKind::Tel)),
        Some("link") => Ok(Some(CardKind::Link)),
        Some(other) => Err(format!(
            "unknown kind '{other}' (use waze, maps, tel or link)"
        )),
    }
}

fn infer_kind(url: &Url) -> CardKind {
    let host = url.host_str().unwrap_or("");
    match url.scheme() {
        "tel" => CardKind::Tel,
        "waze" => CardKind::Waze,
        "geo" => CardKind::Maps,
        _ if host == "waze.com" || host.ends_with(".waze.com") => CardKind::Waze,
        _ if host == "maps.google.com"
            || host == "maps.app.goo.gl"
            || ((host == "google.com" || host.ends_with(".google.com"))
                && url.path().starts_with("/maps")) =>
        {
            CardKind::Maps
        }
        _ => CardKind::Link,
    }
}

/// Builds the card the way `scripts/agenttalk-notify.py` does (waze/maps from a place or
/// `lat,lon`, tel from digits), then runs the same allowlist `/v1/notify` uses.
pub fn build_card(args: &ShowLinkArgs, allow_loopback_http: bool) -> Result<LinkCard, String> {
    let kind = parse_kind(args.kind.as_deref())?;
    let raw = args.url.trim();
    if raw.is_empty() {
        return Err("url is required".into());
    }
    let (kind, url) = match kind {
        Some(kind @ (CardKind::Waze | CardKind::Maps)) if !looks_like_scheme_url(raw) => {
            let url = match (kind, is_lat_lon(raw)) {
                (CardKind::Waze, true) => {
                    format!(
                        "https://waze.com/ul?ll={}&navigate=yes",
                        raw.replace(' ', "")
                    )
                }
                (CardKind::Waze, false) => {
                    format!("https://waze.com/ul?{}", encode_query(&[("q", raw)]))
                }
                _ => format!(
                    "https://www.google.com/maps/search/?{}",
                    encode_query(&[("api", "1"), ("query", raw)])
                ),
            };
            (kind, url)
        }
        Some(CardKind::Tel) if !looks_like_scheme_url(raw) => {
            let mut number: String = raw.chars().filter(char::is_ascii_digit).collect();
            if raw.trim_start().starts_with('+') {
                number.insert(0, '+');
            }
            (CardKind::Tel, format!("tel:{number}"))
        }
        Some(kind) => (kind, raw.to_string()),
        None => {
            let parsed = Url::parse(raw)
                .map_err(|_| "url is not a valid URL; set kind to waze, maps or tel to pass a place or number".to_string())?;
            (infer_kind(&parsed), raw.to_string())
        }
    };
    validate_card(
        LinkCard {
            title: args.title.clone(),
            subtitle: None,
            url,
            kind,
        },
        allow_loopback_http,
    )
}

/// Runs one `show_link` call and returns the text handed back to the voice model. Errors are
/// phrased for the model so it can tell the user what went wrong.
pub async fn run_show_link(
    state: &Arc<GatewayState>,
    principal: &TokenPrincipal,
    language: &str,
    args: &ShowLinkArgs,
    server_tx: &mpsc::Sender<LiveServerEvent>,
) -> String {
    let pt = is_portuguese(language);
    if !CodingDispatchRegistry::is_web_session(principal) {
        return if pt {
            "Erro: só é possível mostrar cartões em uma sessão autenticada do app web.".into()
        } else {
            "Error: link cards need an authenticated web app session.".into()
        };
    }
    let card = match build_card(args, state.config.web.push.allow_private_endpoints) {
        Ok(card) => card,
        Err(e) => {
            return if pt {
                format!("Erro: cartão recusado ({e}).")
            } else {
                format!("Error: card rejected ({e}).")
            };
        }
    };
    let text: String = args
        .text
        .as_deref()
        .unwrap_or(&card.title)
        .chars()
        .take(MAX_TEXT_CHARS)
        .collect();
    let cards_json = serde_json::to_string(&[&card]).unwrap_or_else(|_| "[]".into());
    let msg = match state.store.insert_web_message(
        &principal.subject,
        &principal.agent,
        "assistant",
        &text,
        &cards_json,
    ) {
        Ok(msg) => msg,
        Err(_) => {
            return if pt {
                "Erro: não consegui salvar o cartão.".into()
            } else {
                "Error: could not save the card.".into()
            };
        }
    };
    let _ = server_tx
        .send(LiveServerEvent::Meta(json!({
            "type": "link.card",
            "message": message_json(&msg),
        })))
        .await;
    if pt {
        "Cartão mostrado na tela do usuário.".into()
    } else {
        "Card shown on the user's screen.".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(kind: &str, url: &str) -> ShowLinkArgs {
        ShowLinkArgs {
            kind: Some(kind).filter(|k| !k.is_empty()).map(String::from),
            title: "T".into(),
            url: url.into(),
            text: None,
        }
    }

    #[test]
    fn builds_waze_and_maps_urls_from_places() {
        let c = build_card(&args("waze", "-23.55,-46.63"), false).unwrap();
        assert_eq!(c.url, "https://waze.com/ul?ll=-23.55,-46.63&navigate=yes");
        let c = build_card(&args("waze", "Av Paulista 1000"), false).unwrap();
        assert_eq!(c.url, "https://waze.com/ul?q=Av+Paulista+1000");
        let c = build_card(&args("maps", "Café & Co"), false).unwrap();
        assert_eq!(
            c.url,
            "https://www.google.com/maps/search/?api=1&query=Caf%C3%A9+%26+Co"
        );
        let c = build_card(&args("tel", "+55 11 99999-0000"), false).unwrap();
        assert_eq!(c.url, "tel:+5511999990000");
    }

    #[test]
    fn rejects_bad_schemes_and_infers_kind() {
        assert!(build_card(&args("link", "javascript:alert(1)"), false).is_err());
        assert!(build_card(&args("waze", "javascript:alert(1)"), false).is_err());
        assert!(build_card(&args("link", "http://example.com"), false).is_err());
        assert!(build_card(&args("", "not a url"), false).is_err());
        assert_eq!(
            build_card(&args("", "https://waze.com/ul?q=x"), false)
                .unwrap()
                .kind,
            CardKind::Waze
        );
    }

    #[test]
    fn parses_marker() {
        let a = parse_marker("SHOW_LINK waze | Casa | Rua A, 10 | Rota pra casa").unwrap();
        assert_eq!(a.kind.as_deref(), Some("waze"));
        assert_eq!(a.url, "Rua A, 10");
        assert_eq!(a.text.as_deref(), Some("Rota pra casa"));
        assert!(parse_marker("SHOW_LINKX a | b | c").is_none());
        assert!(parse_marker("SHOW_LINK link | only title").is_none());
        let a = parse_marker("Claro.\n`show_link maps | Casa | Rua A |`").unwrap();
        assert_eq!(a.kind.as_deref(), Some("maps"));
        assert_eq!(a.title, "Casa");
        assert_eq!(a.text, None);
        assert!(is_marker("SHOW_LINK only"));
        assert!(!is_marker("mostra o SHOW_LINKS"));
    }
}
