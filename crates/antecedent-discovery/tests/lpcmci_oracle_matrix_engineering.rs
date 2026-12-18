//! Engineering tests of the surface `lpcmci_oracle_matrix.rs` covers. `lpcmci_oracle_matrix.rs` keeps the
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
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance/discovery/lpcmci_matrix/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("LPCMCI fixture"))
        .expect("parse LPCMCI fixture")
}

#[test]
fn lpcmci_fixture_records_retained_harness_and_historical_pins() {
    let fixture = fixture();
    let oracle = &fixture["oracle"];
    assert_eq!(oracle["packages"]["tigramite"]["version"], "5.2.1.30");
    assert_eq!(oracle["packages"]["numpy"]["version"], "1.23.5");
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
            .join("../../assurance/verification/conformance/discovery/lpcmci_matrix")
            .join(name)
            .is_file()
        );
    }
    assert!(oracle["api"].as_str().unwrap().contains("run_lpcmci"));
    for package in ["tigramite", "numpy", "scipy"] {
        assert_eq!(oracle["packages"][package]["metadata_sha256"].as_str().unwrap().len(), 64);
    }
}
