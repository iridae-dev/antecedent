//! Engineering tests of the surface `temporal_routes_calibration.rs` covers. `temporal_routes_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// ------------------------------------------------------------ sequential contrast

// ---------------------------------------------------------------- sequential regime

// ---------------------------------------------------------------------- policy value

// ------------------------------------------------------------------ history routes

/// `E[s | treated]` for a score `s ~ N(0, 1)` treated with probability `expit(.8 s)`:
/// `2 E[s expit(.8 s)]` (the treated share is one half by symmetry), by the trapezoid rule on
/// `[-10, 10]`.
fn treated_mean_score() -> f64 {
    const STEPS: u32 = 200_000;
    let width = 20.0 / f64::from(STEPS);
    let integrand = |s: f64| s * expit(0.8 * s) * (-0.5 * s * s).exp();
    let inner: f64 = (1..STEPS).map(|k| integrand(-10.0 + width * f64::from(k))).sum();
    let ends = 0.5 * (integrand(-10.0) + integrand(10.0));
    2.0 * width * (inner + ends) / (2.0 * std::f64::consts::PI).sqrt()
}

#[test]
fn the_treated_mean_score_is_the_tilted_normal_mean() {
    // An independent quadrature of the same integral gives 0.350452056355.
    assert!((treated_mean_score() - 0.350_452_056_355).abs() < 1e-9);
}

// ------------------------------------------------------- frequentist policy value

