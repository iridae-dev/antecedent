//! Engineering tests of the surface `rpcmci_fixed_regime_oracle.rs` covers. `rpcmci_fixed_regime_oracle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::fs;
use std::path::PathBuf;

use serde_json::Value as JsonValue;

fn fixture() -> JsonValue {
    let path = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR when it runs tests").leak() as &'static str)
        .join("../../assurance/verification/conformance/discovery/rpcmci_fixed_regime_matrix/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("fixed-regime fixture"))
        .expect("parse fixed-regime fixture")
}

#[test]
fn fixed_regime_fixture_records_scope_and_retained_harness() {
    let fixture = fixture();
    let oracle = &fixture["oracle"];
    assert_eq!(oracle["packages"]["tigramite"]["version"], "5.2.9.7");
    assert_eq!(oracle["packages"]["numpy"]["version"], "2.1.3");
    assert_eq!(
        fixture["historical_oracle"]["generation_location"],
        "temporary external harness; not retained"
    );
    assert_eq!(oracle["generator_retained"], true);
    for name in ["reference.py", "reference.py.lock"] {
        assert!(
            PathBuf::from(
                std::env::var("CARGO_MANIFEST_DIR")
                    .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                    .leak() as &'static str
            )
            .join("../../assurance/verification/conformance/discovery/jpcmci_plus_matrix")
            .join(name)
            .is_file()
        );
    }
    assert!(oracle["scope"].as_str().unwrap().contains("caller-supplied"));
    for package in ["tigramite", "numpy", "scipy"] {
        assert_eq!(oracle["packages"][package]["metadata_sha256"].as_str().unwrap().len(), 64);
    }
}
