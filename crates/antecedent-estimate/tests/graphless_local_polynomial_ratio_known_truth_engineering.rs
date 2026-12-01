//! Engineering tests of the surface `graphless_local_polynomial_ratio_known_truth.rs` covers. `graphless_local_polynomial_ratio_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::needless_range_loop, reason = "small dense linear algebra written by index")]

use antecedent_estimate::local_polynomial_ratio::fit_local_polynomial_ratio;

fn rel_close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * (1.0 + want.abs()), "{what}: got {got:e}, want {want:e}");
}

fn grid() -> Vec<f64> {
    // Dyadic grid on (-1, 1) with the cutoff itself on the treated side.
    (-63..64).map(|k| f64::from(k) / 64.0).collect()
}

fn exact_poly(x: f64, c: &[f64]) -> f64 {
    c.iter()
        .enumerate()
        .map(|(p, a)| a * x.powi(i32::try_from(p).expect("polynomial degree fits i32")))
        .sum()
}

#[test]
fn fuzzy_jump_exact_cubic_truth_recovers_the_ratio_with_zero_variance() {
    let x = grid();
    let y_base = [1.0, 2.0, 0.5, -0.7];
    let t_base = [0.25, 0.1, -0.2, 0.05];
    let jump_t = 0.5; // first-stage discontinuity
    let effect = 2.0; // local effect: outcome jump is effect * jump_t
    let t: Vec<f64> =
        x.iter().map(|&v| exact_poly(v, &t_base) + if v >= 0.0 { jump_t } else { 0.0 }).collect();
    let y: Vec<f64> = x
        .iter()
        .zip(&t)
        .map(|(&v, _)| exact_poly(v, &y_base) + if v >= 0.0 { effect * jump_t } else { 0.0 })
        .collect();
    let fit = fit_local_polynomial_ratio(&x, &y, &t, 0.0, 1.0, false).unwrap();
    rel_close(fit.first_stage, jump_t, 1e-9, "first stage equals the planted treatment jump");
    rel_close(
        fit.reduced_form,
        effect * jump_t,
        1e-9,
        "reduced form equals the planted outcome jump",
    );
    rel_close(fit.estimate, effect, 1e-9, "ratio equals the planted local effect");
    assert!(fit.standard_error < 1e-6, "exact polynomial has no residual variance");
}

#[test]
fn regression_kink_exact_quartic_truth_recovers_the_slope_ratio_with_zero_variance() {
    let x = grid();
    let h = 1.0;
    let y_base = [0.5, -1.0, 0.8, 0.3, -0.6];
    let t_base = [0.2, 0.4, -0.3, 0.1, 0.2];
    let kink_t = 0.4; // first-stage slope change
    let effect = 3.0; // outcome slope change is effect * kink_t
    let t: Vec<f64> = x.iter().map(|&v| exact_poly(v, &t_base) + kink_t * v.max(0.0)).collect();
    let y: Vec<f64> =
        x.iter().map(|&v| exact_poly(v, &y_base) + effect * kink_t * v.max(0.0)).collect();
    let fit = fit_local_polynomial_ratio(&x, &y, &t, 0.0, h, true).unwrap();
    rel_close(fit.first_stage, kink_t, 1e-8, "first-stage slope change");
    rel_close(fit.reduced_form, effect * kink_t, 1e-8, "outcome slope change");
    rel_close(fit.estimate, effect, 1e-8, "ratio equals the planted kink effect");
    assert!(fit.standard_error < 1e-5, "exact polynomial has no residual variance");
}

