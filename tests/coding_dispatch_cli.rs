//! `agenttalk-gateway hash-phrase`.

use std::io::Write;
use std::process::{Command, Stdio};

fn hash_phrase(input: &str) -> (bool, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_agenttalk-gateway"))
        .arg("hash-phrase")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).trim().to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

#[test]
fn prints_the_hash_of_the_normalized_phrase_and_never_the_phrase() {
    let (ok, hash, err) = hash_phrase("  ABC  \n");
    assert!(ok);
    assert!(err.contains("fewer than 3 words"));
    // sha256("abc")
    assert_eq!(
        hash,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let (ok2, hash2, err2) = hash_phrase("Lua, azul — de COBRE!\n");
    let (_, hash3, _) = hash_phrase("lua azul de cobre\n");
    assert!(ok2);
    assert_eq!(hash2, hash3);
    assert!(err2.is_empty());
    assert!(!hash2.contains("lua"));
}

#[test]
fn rejects_empty_and_unmatchable_phrases() {
    let (ok, out, _) = hash_phrase("  ?!  \n");
    assert!(!ok);
    assert!(out.is_empty());
    let (ok, out, err) = hash_phrase("um dois tres quatro cinco seis sete\n");
    assert!(!ok);
    assert!(out.is_empty());
    assert!(err.contains("at most"));
}
