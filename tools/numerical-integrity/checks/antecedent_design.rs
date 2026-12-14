#![allow(
    non_snake_case,
    reason = "The double underscore separates the regime from the case name."
)]

use antecedent_design::decision_reliability::{
    BatchPlan, Functional, WithinStreamDependence, estimate,
};

fn iid_expected_utility_error(exponent: i32) {
    let scale = 2.0_f64.powi(exponent);
    let draws = [-scale, scale].repeat(32);
    let actual = estimate(
        &draws,
        None,
        WithinStreamDependence::Independent,
        BatchPlan::SquareRoot,
        &Functional::ExpectedUtility,
    )
    .unwrap();
    let expected = scale / 63.0_f64.sqrt();
    assert!(
        (actual.estimate.standard_error / expected - 1.0).abs() <= 2e-15,
        "2^{exponent}: {:e} vs {expected:e}",
        actual.estimate.standard_error,
    );
}

#[test]
fn overflow__iid_monte_carlo_error_retains_representable_standard_error() {
    iid_expected_utility_error(600);
}

#[test]
fn underflow__iid_monte_carlo_error_retains_representable_standard_error() {
    iid_expected_utility_error(-600);
}
