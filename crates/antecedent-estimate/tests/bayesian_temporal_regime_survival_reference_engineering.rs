//! Engineering tests of the surface `bayesian_temporal_regime_survival_reference.rs` covers. `bayesian_temporal_regime_survival_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use serde_json::Value;

/// Product draws per design.
const DRAWS: usize = 60_000;
/// Half-width, in standard errors, of every statistical acceptance band. A two-sided 5-sigma
/// band fails a correct, differently seeded product with probability about 6e-7 per statistic.
const SIGMAS: f64 = 5.0;

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

#[test]
fn the_exact_check_resolves_the_posterior_spread_of_the_hazard() {
    // The first design is wide enough that the exact posterior mean of the survival contrast
    // differs from the hazard-mode plug-in by many standard errors of the product's draws, so
    // a posterior that collapsed to its mode would fail the comparison above.
    let reference: Value = serde_json::from_str(include_str!(
        "oracle_data/bayesian_temporal_regime_survival_reference.json"
    ))
    .unwrap();
    let case = &reference["cases"][0];
    let sd = floats(&case["mc"]["sd"])[0];
    let band = SIGMAS * sd / (DRAWS as f64).sqrt() + 1e-5;
    let exact = floats(&case["exact"]["mean"])[0];
    let plug_in = floats(&case["exact"]["plug_in"])[0];
    assert!((exact - plug_in).abs() > 4.0 * band, "{exact} vs {plug_in} (band {band})");
}
