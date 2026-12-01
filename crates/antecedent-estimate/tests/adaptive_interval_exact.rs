//! The interval constructions behind the measured adaptive-inference cells against closed forms.
//!
//! Beta posteriors with an integer shape of one have an explicit quantile function, so the
//! equal-tailed credible interval is known without any numerical inverse: Beta(1, 1) is the
//! uniform law, Beta(2, 1) has CDF x^2 and Beta(1, 2) has CDF 1 - (1 - x)^2. The Wald interval
//! is the estimate plus and minus the standard normal quantile times the standard error, with
//! the quantiles 1.959963984540054 (95%) and 1.6448536269514722 (90%). The Welch difference of
//! two small arms is computed by hand.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::adaptive_measured_interval::beta_credible_interval;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!((got - want).abs() <= tol, "{what}: got {got}, want {want}");
}

#[test]
fn a_one_shape_posterior_interval_is_the_explicit_quantile() {
    // Beta(2, 1): F(x) = x^2, so the p-quantile is sqrt(p).
    let (lo, hi) = beta_credible_interval(2.0, 1.0, 0.95).expect("interval");
    close(lo, 0.025_f64.sqrt(), 1e-9, "Beta(2,1) lower");
    close(hi, 0.975_f64.sqrt(), 1e-9, "Beta(2,1) upper");
    // Beta(1, 2): F(x) = 1 - (1 - x)^2, so the p-quantile is 1 - sqrt(1 - p).
    let (lo, hi) = beta_credible_interval(1.0, 2.0, 0.95).expect("interval");
    close(lo, 1.0 - 0.975_f64.sqrt(), 1e-9, "Beta(1,2) lower");
    close(hi, 1.0 - 0.025_f64.sqrt(), 1e-9, "Beta(1,2) upper");
}

