//! Engineering tests of the surface `advanced_ci_oracle.rs` covers. `advanced_ci_oracle.rs` keeps the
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
    .join("../../assurance/verification/conformance/discovery/advanced_ci/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("advanced CI fixture"))
        .expect("parse advanced CI fixture")
}

#[test]
fn advanced_ci_fixture_has_pinned_reproducible_provenance() {
    let fixture = fixture();
    let oracle = &fixture["oracle"];
    assert_eq!(oracle["generator_retained"], true, "the generator must be retained");
    assert_eq!(
        oracle["generator"],
        "assurance/verification/conformance/discovery/advanced_ci/reference.py"
    );
    assert_eq!(
        fixture["historical_oracle"]["generation_location"],
        "temporary external harness; not retained",
        "the historical deleted-generator disclosure must be preserved"
    );
    assert_eq!(oracle["packages"]["tigramite"]["version"], "5.2.1.30");
    assert_eq!(oracle["packages"]["numpy"]["version"], "1.23.5");
    assert!(oracle["command"].as_str().unwrap().contains("reference.py --check"));
    assert!(
        fixture["historical_oracle"]["command"].as_str().unwrap().contains("tigramite==5.2.1.30")
    );
    for package in ["tigramite", "numpy", "scipy", "scikit-learn", "dcor"] {
        assert_eq!(oracle["packages"][package]["metadata_sha256"].as_str().unwrap().len(), 64);
    }
}
