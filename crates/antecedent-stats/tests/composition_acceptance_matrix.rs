//! Keep the committed declaration admission matrix synchronized with the specifications.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../examples/composition_acceptance.rs"]
mod generator;

#[test]
fn the_composition_acceptance_matrix_matches_production_admission() {
    let matrix = include_str!("../../../contract/composition_acceptance.json");
    assert!(
        matrix == generator::generate(),
        "composition matrix is stale. Run cargo run --locked -p antecedent-stats --example composition_acceptance -- --write contract/composition_acceptance.json"
    );
}
