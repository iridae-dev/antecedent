//! Engineering tests of the surface `marginal_structural_model_reference.rs` covers. `marginal_structural_model_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::marginal_structural_model::{MsmSummary, pointwise_intervals_95};
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-300), "{what}: got {got} want {want}");
}

#[test]
fn intervals_require_every_support_floor_and_use_the_normal_quantile() {
    let fit = |subjects_obs: usize, ess: f64, se: f64| MsmSummary {
        intercept: 1.0,
        intercept_standard_error: se,
        period_effects: vec![2.0, -3.0],
        standard_errors: vec![se, 2.0 * se],
        effective_sample_size: ess,
        maximum_weight: 3.0,
        observed_subjects: subjects_obs,
    };
    let ok = fit(200, 150.0, 0.25);
    let bands = pointwise_intervals_95(&ok, 300).expect("floors met exactly");
    let z = 1.959_963_984_540_054;
    close(bands.intercept[0], 1.0 - z * 0.25, 1e-14, "lower");
    close(bands.intercept[1], 1.0 + z * 0.25, 1e-14, "upper");
    close(bands.period_effects[1][1], -3.0 + z * 0.5, 1e-14, "second effect upper");
    assert!(pointwise_intervals_95(&ok, 299).is_none(), "subjects floor");
    assert!(pointwise_intervals_95(&fit(199, 150.0, 0.25), 300).is_none(), "observed floor");
    assert!(pointwise_intervals_95(&fit(200, 149.999, 0.25), 300).is_none(), "ESS floor");
    assert!(pointwise_intervals_95(&fit(200, 150.0, 0.0), 300).is_none(), "degenerate SE");
    assert!(pointwise_intervals_95(&fit(200, 150.0, f64::NAN), 300).is_none(), "non-finite SE");
}
