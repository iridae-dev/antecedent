//! Engineering tests of the surface `bayesian_panel_did_reference.rs` covers. `bayesian_panel_did_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use serde_json::Value;

fn cases() -> Vec<Value> {
    serde_json::from_str::<Value>(include_str!("oracle_data/bayesian_panel_did_reference.json"))
        .unwrap()
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn the_prior_moves_the_posterior_as_the_reference_says() {
    // The diffuse and informative references differ in mean by more than the tolerance, so a
    // sampler ignoring the declared prior scale could not pass the test above.
    let all = cases();
    for form in ["cross_section", "panel", "augmented"] {
        let pick = |tag: &str| {
            all.iter().find(|c| c["name"] == format!("{form}_{tag}")).unwrap()["mean"]
                .as_f64()
                .unwrap()
        };
        assert!((pick("diffuse") - pick("informative")).abs() > 0.05, "{form}");
    }
}
