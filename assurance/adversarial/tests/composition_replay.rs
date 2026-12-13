//! Replay of the generated composition sequences against production admission.
//!
//! Every ordered pair, and every triple whose prefix admitted, is regenerated from the
//! operation specifications and compared with the committed table. Regeneration calls
//! `admit_group`, so a disagreement in admission, refusal, or standing fails the test.
//! Standing names are the composition rule's: interval as one operation breaks standing,
//! and the model-based interval group is unmeasurable.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../../crates/antecedent-stats/examples/composition_acceptance.rs"]
mod generator;

use serde_json::Value;

fn lean_standing(id: &str) -> &'static str {
    match id {
        "transport" | "reconcile" | "stack" | "interval.conformal" => "breaks",
        "interval.model_based" | "assess" | "attribute" => "unmeasurable",
        "condition" | "roll_forward" | "nowcast" | "aggregate" | "intervene" | "counterfactual"
        | "decide" => "preserves",
        other => panic!("no standing in the composition rule for {other}"),
    }
}

#[test]
fn generated_composition_sequences_replay_on_production_admission() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contract/composition_acceptance.json");
    let committed = std::fs::read_to_string(&path).expect("composition table");
    let replayed = generator::generate();
    assert_eq!(
        committed, replayed,
        "a generated composition sequence does not replay; regenerate contract/composition_acceptance.json"
    );
    let table: Value = serde_json::from_str(&committed).expect("composition table json");
    let specs = table["specifications"].as_array().expect("specifications");
    assert_eq!(specs.len(), 14, "thirteen operations, with both interval groups");
    for spec in specs {
        let id = spec["id"].as_str().expect("id");
        assert_eq!(spec["effect"]["standing"], lean_standing(id), "{id}");
    }
    let pairs = table["pairs"].as_array().expect("pairs");
    let triples = table["triples"].as_array().expect("triples");
    assert_eq!(pairs.len(), 14 * 14);
    assert!(triples.len() < 14 * 14 * 14, "triples are only the reachable prefixes");
    assert!(!triples.is_empty());
}
