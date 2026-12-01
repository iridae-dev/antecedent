//! Engineering tests of the surface `augmented_did_reference.rs` covers. `augmented_did_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::augmented_panel_did::estimate;
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn cases() -> Vec<Value> {
    serde_json::from_str::<Value>(include_str!("oracle_data/augmented_did_reference.json")).unwrap()
        ["cases"]
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn a_constant_error_in_the_supplied_prediction_cancels() {
    let case = cases().into_iter().find(|c| c["name"] == "biased_prediction").unwrap();
    let treated: Vec<bool> =
        case["treated"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let (pre, post, p) = (floats(&case["pre"]), floats(&case["post"]), floats(&case["p"]));
    let m = floats(&case["m"]);
    let shifted: Vec<f64> = m.iter().map(|v| v + 1000.0).collect();
    let a = estimate(&pre, &post, &treated, &p, &m).unwrap().effect;
    let b = estimate(&pre, &post, &treated, &p, &shifted).unwrap().effect;
    assert!((a - b).abs() < 1e-9, "{a} {b}");
}
