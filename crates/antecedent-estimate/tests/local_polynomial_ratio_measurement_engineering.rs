//! Engineering tests of the surface `local_polynomial_ratio_measurement.rs` covers. `local_polynomial_ratio_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
//! The 95 percent coverage of the fuzzy-RD and regression-kink bias-corrected intervals is
//! measured by `fuzzy_jump_ratio_normal_interval_covers_known_truth` and
//! `regression_kink_ratio_normal_interval_covers_known_truth` in
//! `local_polynomial_ratio_measurement.rs` (same generators, 2,000 replications).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::local_polynomial_ratio::fit_local_polynomial_ratio;

fn grid() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let running: Vec<f64> = (1..=40).map(|index| -1.0 + f64::from(index) / 20.5).collect();
    let treatment: Vec<f64> = running.iter().map(|&x| f64::from(x > 0.0)).collect();
    let outcome: Vec<f64> = running.iter().map(|&x| 0.5 * x + 2.0 * f64::from(x > 0.0)).collect();
    (running, outcome, treatment)
}

#[test]
fn misaligned_vectors_are_refused() {
    let (running, outcome, treatment) = grid();
    assert!(
        fit_local_polynomial_ratio(&running, &outcome[1..], &treatment, 0.0, 0.5, false).is_err()
    );
    assert!(
        fit_local_polynomial_ratio(&running, &outcome, &treatment[1..], 0.0, 0.5, true).is_err()
    );
    assert!(fit_local_polynomial_ratio(&[], &[], &[], 0.0, 0.5, false).is_err());
}

#[test]
fn non_positive_bandwidth_and_non_finite_values_are_refused() {
    let (running, mut outcome, treatment) = grid();
    assert!(fit_local_polynomial_ratio(&running, &outcome, &treatment, 0.0, 0.0, false).is_err());
    assert!(
        fit_local_polynomial_ratio(&running, &outcome, &treatment, f64::NAN, 0.5, false).is_err()
    );
    outcome[3] = f64::NAN;
    assert!(fit_local_polynomial_ratio(&running, &outcome, &treatment, 0.0, 0.5, false).is_err());
}
