//! Engineering tests of the surface `static_discovery_oracle.rs` covers. `static_discovery_oracle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use serde_json::Value as JsonValue;
use std::fs;
use std::path::PathBuf;

mod common;

fn fixture() -> JsonValue {
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance/discovery/static_oracle_matrix/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("static-discovery fixture"))
        .expect("parse static-discovery fixture")
}

#[test]
fn static_discovery_fixture_records_exact_pins_and_retained_generator() {
    let fixture = fixture();
    let oracle = &fixture["oracle"];
    assert_eq!(oracle["projects"]["fci_ges"]["package"]["version"], "0.1.4.3");
    assert_eq!(oracle["projects"]["direct_lingam"]["package"]["version"], "1.9.1");
    assert_eq!(oracle["generator_retained"], true);
    assert_eq!(
        oracle["generator"],
        "assurance/verification/conformance/discovery/static_oracle_matrix/reference.py"
    );
    assert_eq!(
        fixture["historical_oracle"]["generation_location"],
        "temporary external harness; not retained",
        "the historical deleted-generator disclosure must be preserved"
    );
    for package in ["numpy", "scipy", "scikit-learn", "pandas"] {
        assert_eq!(oracle["packages"][package]["metadata_sha256"].as_str().unwrap().len(), 64);
    }
}
