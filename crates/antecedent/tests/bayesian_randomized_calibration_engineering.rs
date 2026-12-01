//! Engineering tests of the surface `bayesian_randomized_calibration.rs` covers. `bayesian_randomized_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "simulation dimensions are small counts"
)]

mod common;

// ------------------------------------------------------------------ randomized arm contrasts

/// The fixed units of the design: baseline covariates are deterministic sequences and the unit
/// effect is `1.4 + 0.2 * x1`. The randomization variance of the arm-mean contrast is
/// `S1^2 / n1 + S0^2 / n0 - S_tau^2 / n` with `S_tau^2 = 0.04 Var(x1)`, about 0.02 against arm
/// variances above one, so Neyman's bound exceeds it by under half a percent.
fn fixed_unit_outcomes(n: usize) -> (Vec<f64>, Vec<f64>, f64) {
    let x1: Vec<f64> = (0..n).map(|i| (0.17 * i as f64).sin()).collect();
    let x2: Vec<f64> = (0..n).map(|i| (0.11 * i as f64).cos()).collect();
    let control: Vec<f64> =
        (0..n).map(|i| 2.0 + 1.2 * x1[i] - 0.7 * x2[i] + 0.5 * (0.29 * i as f64).sin()).collect();
    let treated: Vec<f64> = (0..n).map(|i| control[i] + 1.4 + 0.2 * x1[i]).collect();
    let truth = x1.iter().map(|x| 1.4 + 0.2 * x).sum::<f64>() / n as f64;
    (control, treated, truth)
}

// ------------------------------------------------------------------------------- switchback

// ---------------------------------------------------------------------------- complier effect

// ----------------------------------------------------------------------- piecewise survival

const CONTROL_HAZARD: f64 = 0.4;
const TREATED_HAZARD: f64 = 0.25;
const HORIZON: f64 = 3.0;

fn survival_truths() -> [f64; 2] {
    let survival = |hazard: f64| (-hazard * HORIZON).exp();
    let restricted_mean = |hazard: f64| (1.0 - (-hazard * HORIZON).exp()) / hazard;
    [
        survival(TREATED_HAZARD) - survival(CONTROL_HAZARD),
        restricted_mean(TREATED_HAZARD) - restricted_mean(CONTROL_HAZARD),
    ]
}

// ---------------------------------------------------------------------- continuous dose policy

const WINDOW: f64 = 1.0;
/// Intercept, slope and curvature of each baseline group's exactly quadratic dose response.
const GROUP_CURVES: [[f64; 3]; 2] = [[1.0, 0.5, 0.25], [2.0, -0.3, 0.4]];
const POLICY_DOSES: [f64; 2] = [1.5, 2.5];
const REFERENCE_DOSES: [f64; 2] = [2.5, 1.5];

/// Average of the group's curve over the Epanechnikov window of half-width [`WINDOW`] centred at
/// `target`: the second moment of that kernel is one fifth of the squared half-width.
fn window_average(group: usize, target: f64) -> f64 {
    let [a, b, c] = GROUP_CURVES[group];
    a + b * target + c * (target * target + WINDOW * WINDOW / 5.0)
}

/// The policy value, the reference value and their difference, with equal group shares.
fn dose_truths() -> [f64; 3] {
    let value =
        |doses: [f64; 2]| 0.5 * window_average(0, doses[0]) + 0.5 * window_average(1, doses[1]);
    let (policy, reference) = (value(POLICY_DOSES), value(REFERENCE_DOSES));
    [policy, reference, policy - reference]
}

// ------------------------------------------------------------------ cluster Bayesian bootstrap

// --------------------------------------------------------------------- model-based arm effect

// ---------------------------------------------------------------------------- quick checks

/// The known truths are the ones the designs state.
#[test]
fn the_stated_truths_are_the_ones_the_generators_imply() {
    let [survival, restricted] = survival_truths();
    assert!((survival - (-0.75_f64).exp() + (-1.2_f64).exp()).abs() < 1e-12);
    assert!(
        (restricted - (4.0 * (1.0 - (-0.75_f64).exp()) - 2.5 * (1.0 - (-1.2_f64).exp()))).abs()
            < 1e-12
    );
    let [policy, reference, increment] = dose_truths();
    assert!((policy - reference - increment).abs() < 1e-12);
    // Group A at 1.5: 1 + 0.75 + 0.25 * (2.25 + 0.2); group B at 2.5: 2 - 0.75 + 0.4 * (6.25 + 0.2).
    let expected = 0.5 * (1.0 + 0.75 + 0.25 * 2.45) + 0.5 * (2.0 - 0.75 + 0.4 * 6.45);
    assert!((policy - expected).abs() < 1e-12, "{policy} vs {expected}");
    let (control, treated, truth) = fixed_unit_outcomes(300);
    let mean_difference = treated.iter().zip(&control).map(|(t, c)| t - c).sum::<f64>() / 300.0;
    assert!((mean_difference - truth).abs() < 1e-12);
}

