//! Engineering tests of the surface `history_outcome_model_reference.rs` covers. `history_outcome_model_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::history_match::HistoryUnit;
use antecedent_estimate::history_outcome_model::prepare_history_outcome_model;
use serde_json::Value;

fn reference() -> Value {
    serde_json::from_str(include_str!("oracle_data/history_outcome_model_reference.json")).unwrap()
}

fn units(reference: &Value, weight: impl Fn(usize) -> f64) -> Vec<HistoryUnit> {
    reference["units"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, u)| {
            let history: Vec<f64> =
                u["history"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            HistoryUnit::try_new(
                &history,
                u["outcome"].as_f64().unwrap(),
                u["treated"].as_bool().unwrap(),
                weight(i),
            )
            .unwrap()
            .in_period(u["period"].as_i64().unwrap())
        })
        .collect()
}

#[test]
fn unequal_sampling_weights_and_ragged_histories_are_refused() {
    let reference = reference();
    assert!(
        format!(
            "{:?}",
            prepare_history_outcome_model(&units(&reference, |i| 1.0 + (i % 2) as f64)).err()
        )
        .contains("route_not_supported"),
        "route_not_supported"
    );
    let mut ragged = units(&reference, |_| 1.0);
    ragged[0] = HistoryUnit::try_new(&[0.1, 0.2], 1.0, true, 1.0).unwrap().in_period(10);
    assert!(
        format!("{:?}", prepare_history_outcome_model(&ragged).err())
            .contains("every history to have the same length"),
        "every history to have the same length"
    );
}
