// SPDX-License-Identifier: MIT OR Apache-2.0
// Generate fuzz inputs from the measured artifact consumer's literal dispatch.
// A new dispatch syntax must be reviewed instead of silently losing branches.
use std::{env, fs, path::PathBuf};

fn main() {
    let source = "../../crates/antecedent-io/src/measured_inference.rs";
    println!("cargo:rerun-if-changed={source}");
    let text = fs::read_to_string(source).expect("measured inference consumer");
    let (_, arms) = text.split_once("match expected.route.as_str() {").expect("consumer dispatch");
    let (arms, _) = arms.split_once("_ => Err(refusal(").expect("unsupported route arm");
    let mut keys = Vec::new();
    for line in arms.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let (pattern, _) = line.split_once("=>").expect("literal dispatch arm");
        let key = pattern
            .trim()
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .expect("string dispatch key");
        assert!(key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
        keys.push(key);
    }
    assert!(!keys.is_empty());
    assert!(!keys.contains(&"unregistered_route"));
    keys.push("unregistered_route");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("measured_keys.rs"), format!("&{keys:?}")).unwrap();
}
