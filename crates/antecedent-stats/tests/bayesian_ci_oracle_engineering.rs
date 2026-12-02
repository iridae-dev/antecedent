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

use antecedent_core::ExecutionContext;
use antecedent_stats::{
    CiBatchRequest, CiQuery, CiWorkspace, ConditionalIndependenceTest, ConfidenceMethod,
    SignificanceMethod,
};
use serde_json::Value as JsonValue;

fn fixture() -> JsonValue {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../assurance/verification/conformance/discovery/bayesian_ci/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("Bayesian CI fixture"))
        .expect("parse Bayesian CI fixture")
}

fn columns(case: &JsonValue) -> (Vec<Vec<f64>>, Vec<usize>) {
    let columns = case["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|column| column.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect())
        .collect();
    let z = case["z_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    (columns, z)
}

fn run(test: &dyn ConditionalIndependenceTest, case: &JsonValue, seed: u64) -> (f64, f64) {
    let (owned, z) = columns(case);
    let refs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
    let query = [CiQuery { x: 0, y: 1, z_start: 0, z_len: z.len() }];
    let request = CiBatchRequest {
        columns: &refs,
        queries: &query,
        z_flat: &z,
        significance: SignificanceMethod::Analytic,
        confidence: ConfidenceMethod::None,
    };
    let mut workspace = CiWorkspace::default();
    let output = test
        .test_batch_adhoc(&request, &mut workspace, &ExecutionContext::for_tests(seed))
        .unwrap();
    (output.results[0].statistic, output.results[0].p_value)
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
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    assert!(root.join(oracle["generator"].as_str().unwrap()).is_file());
    assert!(root.join(oracle["environment_lock"].as_str().unwrap()).is_file());
    assert_eq!(fixture["model"]["alpha0"], 1e-3);
    assert_eq!(fixture["model"]["coefficient_prior_precision"], 0.01);
}
