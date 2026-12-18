//! Engineering tests of the surface `bayesian_ci_oracle.rs` covers. `bayesian_ci_oracle.rs` keeps the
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
    .join("../../assurance/verification/conformance/discovery/bayesian_ci/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("Bayesian CI fixture"))
        .expect("parse Bayesian CI fixture")
}

#[test]
fn bayesian_ci_fixture_records_model_pins_and_its_retained_generator() {
    let fixture = fixture();
    let oracle = &fixture["oracle"];
    assert_eq!(
        oracle["generator"],
        "assurance/verification/conformance/discovery/bayesian_ci/reference.py"
    );
    assert_eq!(oracle["generator_retained"], true);
    let root = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../..");
    assert!(root.join(oracle["generator"].as_str().unwrap()).is_file());
    assert!(root.join(oracle["environment_lock"].as_str().unwrap()).is_file());
    assert_eq!(fixture["model"]["alpha0"], 1e-3);
    assert_eq!(fixture["model"]["coefficient_prior_precision"], 0.01);
}
