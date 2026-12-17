//! Web Push subscription endpoints: auth, SSRF guard, ownership and logout cleanup.

mod common;

use reqwest::StatusCode;
use serde_json::{Value, json};

use common::{Options, cookie, spawn};

/// A syntactically valid subscription key pair (uncompressed P-256 point + 16-byte secret).
fn keys() -> Value {
    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    let mut point = vec![0x04u8];
    point.extend([7u8; 64]);
    json!({ "p256dh": URL_SAFE_NO_PAD.encode(point), "auth": URL_SAFE_NO_PAD.encode([9u8; 16]) })
}

async fn subscribe(base: &str, cookie: &str, endpoint: &str) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{base}/v1/web/push/subscriptions"))
        .header("Cookie", cookie)
        .json(&json!({ "endpoint": endpoint, "keys": keys() }))
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn vapid_key_needs_a_session_and_an_enabled_gateway() {
    let on = spawn(Options::default()).await;
    let client = reqwest::Client::new();
    let anon = client
        .get(format!("{}/v1/web/push/vapid-public-key", on.base))
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);

    let ck = cookie(&on.base, "alice", "alice-pass").await;
    let ok: Value = client
        .get(format!("{}/v1/web/push/vapid-public-key", on.base))
        .header("Cookie", &ck)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // Uncompressed P-256 point, base64url without padding.
    assert_eq!(ok["public_key"].as_str().unwrap().len(), 87);

    let me: Value = client
        .get(format!("{}/v1/web/me", on.base))
        .header("Cookie", &ck)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me["push_enabled"], true);

    let off = spawn(Options {
        push: false,
        ..Options::default()
    })
    .await;
    let ck = cookie(&off.base, "alice", "alice-pass").await;
    let resp = client
        .get(format!("{}/v1/web/push/vapid-public-key", off.base))
        .header("Cookie", &ck)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        subscribe(&off.base, &ck, "https://push.example.com/a")
            .await
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn subscription_endpoints_reject_ssrf_targets_and_bad_keys() {
    let fx = spawn(Options::default()).await;
    let ck = cookie(&fx.base, "alice", "alice-pass").await;

    let anon = reqwest::Client::new()
        .post(format!("{}/v1/web/push/subscriptions", fx.base))
        .json(&json!({ "endpoint": "https://push.example.com/a", "keys": keys() }))
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);

    for endpoint in [
        "http://push.example.com/a",
        "https://127.0.0.1/a",
        "https://localhost/a",
        "https://10.0.0.5/a",
        "https://192.168.1.10/a",
        "https://169.254.169.254/latest",
        "https://[::1]/a",
        "https://service.internal/a",
        "https://user:pw@push.example.com/a",
        "javascript:alert(1)",
        "not a url",
    ] {
        let resp = subscribe(&fx.base, &ck, endpoint).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{endpoint}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_subscription", "{endpoint}");
    }

    let bad_keys = reqwest::Client::new()
        .post(format!("{}/v1/web/push/subscriptions", fx.base))
        .header("Cookie", &ck)
        .json(&json!({
            "endpoint": "https://push.example.com/a",
            "keys": { "p256dh": "AAAA", "auth": "AAAA" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_keys.status(), StatusCode::BAD_REQUEST);
    assert!(
        fx.state
            .store
            .list_push_subscriptions("alice")
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn private_endpoints_are_accepted_only_with_the_test_flag() {
    let fx = spawn(Options {
        allow_private: true,
        ..Options::default()
    })
    .await;
    let ck = cookie(&fx.base, "alice", "alice-pass").await;
    let resp = subscribe(&fx.base, &ck, "http://127.0.0.1:9/push").await;
    assert_eq!(resp.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn subscriptions_are_owned_idempotent_and_removed_on_logout() {
    let fx = spawn(Options::default()).await;
    let alice = cookie(&fx.base, "alice", "alice-pass").await;
    let bob = cookie(&fx.base, "bob", "bob-pass").await;
    let client = reqwest::Client::new();

    let first: Value = subscribe(&fx.base, &alice, "https://push.example.com/a")
        .await
        .json()
        .await
        .unwrap();
    let again = subscribe(&fx.base, &alice, "https://push.example.com/a").await;
    assert_eq!(again.status(), StatusCode::CREATED);
    assert_eq!(
        fx.state
            .store
            .list_push_subscriptions("alice")
            .unwrap()
            .len(),
        1
    );
    let id = fx.state.store.list_push_subscriptions("alice").unwrap()[0]
        .id
        .clone();
    assert!(first["id"].is_string());

    // Another user cannot delete it; it looks like an unknown id.
    let stolen = client
        .delete(format!("{}/v1/web/push/subscriptions/{id}", fx.base))
        .header("Cookie", &bob)
        .send()
        .await
        .unwrap();
    assert_eq!(stolen.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        fx.state
            .store
            .list_push_subscriptions("alice")
            .unwrap()
            .len(),
        1
    );

    let removed = client
        .delete(format!("{}/v1/web/push/subscriptions/{id}", fx.base))
        .header("Cookie", &alice)
        .send()
        .await
        .unwrap();
    assert_eq!(removed.status(), StatusCode::OK);
    assert!(
        fx.state
            .store
            .list_push_subscriptions("alice")
            .unwrap()
            .is_empty()
    );

    // Logging out unsubscribes the browser that registered through that session.
    subscribe(&fx.base, &alice, "https://push.example.com/b").await;
    subscribe(&fx.base, &bob, "https://push.example.com/c").await;
    client
        .post(format!("{}/v1/web/logout", fx.base))
        .header("Cookie", &alice)
        .send()
        .await
        .unwrap();
    assert!(
        fx.state
            .store
            .list_push_subscriptions("alice")
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        fx.state.store.list_push_subscriptions("bob").unwrap().len(),
        1
    );
}
