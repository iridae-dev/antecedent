//! Engineering tests of the surface `multiplicity_oracle.rs` covers. `multiplicity_oracle.rs` keeps the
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

fn fixture() -> JsonValue {
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance/discovery/multiplicity/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("multiplicity fixture"))
        .expect("parse multiplicity fixture")
}

#[test]
fn multiplicity_fixture_records_retained_generator_and_historical_pins() {
    let fixture = fixture();
    let oracle = &fixture["oracle"];
    assert_eq!(oracle["version"], "0.14.4");
    assert_eq!(oracle["generator_retained"], true);
    let root = std::path::Path::new(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../..");
    for field in ["generator", "environment_lock"] {
        assert!(root.join(oracle[field].as_str().unwrap()).is_file(), "{field}");
    }
    let oracle = &fixture["historical_oracle"];
    assert_eq!(oracle["packages"]["statsmodels"]["version"], "0.14.4");
    assert_eq!(oracle["packages"]["numpy"]["version"], "2.1.3");
    assert_eq!(oracle["generation_location"], "temporary external harness; not retained");
    for package in ["statsmodels", "numpy", "scipy"] {
        assert_eq!(oracle["packages"][package]["metadata_sha256"].as_str().unwrap().len(), 64);
    }
}
