//! Engineering tests of the surface `score_posterior_interval_known_truth.rs` covers. `score_posterior_interval_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::cast_precision_loss, reason = "draw counts are small integers")]

/// Exact distribution function of the Dirichlet(1, ..., 1)-weighted mean of distinct scores.
fn exact_cdf(scores: &[f64], x: f64) -> f64 {
    let power = i32::try_from(scores.len() - 1).unwrap();
    let above: f64 = scores
        .iter()
        .enumerate()
        .filter(|(_, score)| **score > x)
        .map(|(i, score)| {
            let spread: f64 = scores
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, other)| score - other)
                .product();
            (score - x).powi(power) / spread
        })
        .sum();
    1.0 - above
}

#[test]
fn the_exact_law_is_uniform_for_two_scores_and_triangular_for_three() {
    // Two scores: the mean is uniform between them. Three scores 0, 1, 2: the density is the
    // triangle on [0, 2], so the distribution function at 1/2 is 1/8 and at 1 is 1/2.
    assert!((exact_cdf(&[1.0, 3.0], 1.5) - 0.25).abs() < 1e-15);
    assert!((exact_cdf(&[0.0, 1.0, 2.0], 0.5) - 0.125).abs() < 1e-15);
    assert!((exact_cdf(&[0.0, 1.0, 2.0], 1.0) - 0.5).abs() < 1e-15);
}

