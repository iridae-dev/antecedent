//! Engineering tests of the surface `categorical_treatment_facade_truth.rs` covers. `categorical_treatment_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "small counts convert exactly")]

/// Student-t distribution function of integer degrees of freedom `nu`, in closed form:
/// with `theta = atan(t / sqrt(nu))`, an even `nu` gives
/// `1/2 + sin(theta)/2 * sum_{k < nu/2} prod_{i <= k} (2i - 1)/(2i) cos^2(theta)`, and an odd
/// `nu` gives `1/2 + (theta + sin(theta) cos(theta) sum_{k < (nu-1)/2} prod_{i <= k}
/// (2i)/(2i + 1) cos^2(theta)) / pi`.
fn student_t_cdf(t: f64, nu: u32) -> f64 {
    let theta = (t / f64::from(nu).sqrt()).atan();
    let (s, c2) = (theta.sin(), theta.cos().powi(2));
    let (mut term, mut total) = (1.0, 1.0);
    if nu % 2 == 0 {
        for k in 1..nu / 2 {
            term *= f64::from(2 * k - 1) / f64::from(2 * k) * c2;
            total += term;
        }
        0.5 + 0.5 * s * total
    } else {
        for k in 1..(nu - 1) / 2 {
            term *= f64::from(2 * k) / f64::from(2 * k + 1) * c2;
            total += term;
        }
        let series = if nu == 1 { 0.0 } else { s * theta.cos() * total };
        0.5 + (theta + series) / std::f64::consts::PI
    }
}

/// The `p` quantile of the standard Student-t law, by bisection on [`student_t_cdf`].
fn student_t_quantile(p: f64, nu: u32) -> f64 {
    let (mut low, mut high) = (-1e3_f64, 1e3_f64);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if student_t_cdf(mid, nu) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

#[test]
fn the_student_t_closed_form_matches_known_quantiles() {
    // Hand values: t_1 is Cauchy, t_2 has F(t) = 1/2 + t / (2 sqrt(t^2 + 2)).
    assert!((student_t_cdf(1.0, 1) - 0.75).abs() < 1e-15);
    let t = 1.3_f64;
    assert!((student_t_cdf(t, 2) - (0.5 + t / (2.0 * (t * t + 2.0).sqrt()))).abs() < 1e-15);
    // t_3 has F(2) = 1/2 + (atan(2 / sqrt 3) + 2 sqrt(3) / 7) / pi = 0.930337015720578.
    assert!((student_t_cdf(2.0, 3) - 0.930_337_015_720_578).abs() < 1e-12);
    // The 97.5% point at 13 degrees of freedom (scipy.stats.t: 2.1603686564610).
    assert!((student_t_quantile(0.975, 13) - 2.160_368_656_461_013).abs() < 1e-9);
}

