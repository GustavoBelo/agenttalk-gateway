//! Static Voice PWA served by the gateway binary itself, so a phone only needs one origin
//! (and one TLS terminator) for both the UI and the same-origin live WebSocket.

use std::sync::Arc;

use axum::Router;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;

use crate::server::GatewayState;

const CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; \
connect-src 'self'; worker-src 'self'; manifest-src 'self'; base-uri 'none'; \
form-action 'self'; frame-ancestors 'none'";

fn asset(content_type: &'static str, body: &'static [u8], cache: &'static str) -> Response {
    let mut resp = body.into_response();
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CSP),
    );
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    resp
}

macro_rules! static_route {
    ($router:expr, $path:literal, $ctype:literal, $file:literal, $cache:literal) => {
        $router.route(
            $path,
            get(|| async { asset($ctype, include_bytes!(concat!("../web/", $file)), $cache) }),
        )
    };
}

/// Adds the PWA routes. Assets revalidate on every load (`no-cache`) because they ship inside
/// the binary and must change together with the API after an upgrade.
pub fn add_routes(router: Router<Arc<GatewayState>>) -> Router<Arc<GatewayState>> {
    let r = static_route!(
        router,
        "/",
        "text/html; charset=utf-8",
        "index.html",
        "no-cache"
    );
    let r = static_route!(
        r,
        "/manifest.webmanifest",
        "application/manifest+json",
        "manifest.webmanifest",
        "no-cache"
    );
    let r = static_route!(
        r,
        "/sw.js",
        "text/javascript; charset=utf-8",
        "sw.js",
        "no-cache"
    );
    let r = static_route!(r, "/icon.svg", "image/svg+xml", "icon.svg", "no-cache");
    // iOS ignores SVG for home-screen icons, so ship raster copies.
    let r = static_route!(
        r,
        "/apple-touch-icon.png",
        "image/png",
        "apple-touch-icon.png",
        "no-cache"
    );
    let r = static_route!(r, "/icon-512.png", "image/png", "icon-512.png", "no-cache");
    let r = static_route!(
        r,
        "/worklet.js",
        "text/javascript; charset=utf-8",
        "worklet.js",
        "no-cache"
    );
    // Pre-recorded "still here" clips (24 kHz PCM16 mono) the PWA plays while the backend works.
    let r = static_route!(
        r,
        "/fillers.pcm",
        "application/octet-stream",
        "fillers.pcm",
        "no-cache"
    );
    let r = static_route!(
        r,
        "/app.js",
        "text/javascript; charset=utf-8",
        "app.js",
        "no-cache"
    );
    static_route!(
        r,
        "/styles.css",
        "text/css; charset=utf-8",
        "styles.css",
        "no-cache"
    )
}
