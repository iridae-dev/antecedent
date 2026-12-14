#![allow(non_snake_case, reason = "The double underscore separates the regime from the case name.")]

use antecedent_stats::divergence::max_abs_cusum;
use antecedent_stats::matching::euclidean;

fn power_of_two(exponent: i32) -> f64 {
    if exponent < -1022 {
        f64::from_bits(1 << (exponent + 1074))
    } else {
        f64::from_bits(u64::try_from(exponent + 1023).unwrap() << 52)
    }
}

fn pythagorean_triples(exponents: std::ops::RangeInclusive<i32>) {
    for exponent in exponents {
        let unit = power_of_two(exponent);
        let got = euclidean(&[4.0 * unit, -3.0 * unit], &[unit, unit]);
        assert_eq!(got.to_bits(), (5.0 * unit).to_bits(), "unit = 2^{exponent}");
    }
}

#[test]
fn ordinary__distance_pythagorean_triples() {
    pythagorean_triples(-511..=508);
}

#[test]
fn underflow__distance_pythagorean_triples() {
    pythagorean_triples(-1074..=-512);
}

#[test]
fn overflow__distance_pythagorean_triples() {
    pythagorean_triples(509..=1021);
}

#[test]
fn overflow__distance_outside_binary64() {
    assert_eq!(euclidean(&[f64::MAX], &[-f64::MAX]), f64::INFINITY);
}

#[test]
fn nonfinite__distance_nan_propagates() {
    assert!(euclidean(&[f64::NAN], &[1.0]).is_nan());
}

#[test]
fn boundary__cusum_excludes_first_and_last_prefixes() {
    assert_eq!(max_abs_cusum(&[2.0, -1.0, -1.0]).to_bits(), 1.0_f64.to_bits());
    assert_eq!(max_abs_cusum(&[1.0, -1.0]).to_bits(), 0.0_f64.to_bits());
}

#[test]
fn overflow__cusum_of_constant_is_zero() {
    assert_eq!(max_abs_cusum(&[f64::MAX; 4]).to_bits(), 0.0_f64.to_bits());
}

#[test]
fn cancellation__cusum_of_large_offset_series() {
    let origin = 4_503_599_627_370_496.0;
    let unshifted = [-3.0, -1.0, -2.0, -3.0];
    let shifted = unshifted.map(|value| origin + value);
    // Mean -9/4 in offset units. The interior prefixes are 1/2 and 3/4.
    assert_eq!(max_abs_cusum(&unshifted).to_bits(), 0.75_f64.to_bits());
    assert_eq!(max_abs_cusum(&shifted).to_bits(), 0.75_f64.to_bits());
}

#[test]
fn ordinary__student_t_df_one_matches_cauchy_survival() {
    use antecedent_stats::special::student_t_sf;
    for t in [0.25_f64, 0.5, 1.0, 2.0, 4.0, 32.0] {
        let expected = t.recip().atan() / std::f64::consts::PI;
        let got = student_t_sf(t, 1.0);
        assert!((got / expected - 1.0).abs() <= 2e-13, "{t}: {got} vs {expected}");
    }
}

#[test]
fn overflow__student_t_retains_representable_cauchy_survival() {
    use antecedent_stats::special::student_t_sf;
    for t in [1e154_f64, 1e163, 1e200, 1e300, f64::MAX] {
        // The df=1 case is Cauchy. Compute its right tail without squaring t.
        let expected = t.recip().atan() / std::f64::consts::PI;
        let got = student_t_sf(t, 1.0);
        assert!((got / expected - 1.0).abs() <= 2e-13, "{t:e}: {got:e} vs {expected:e}");
    }
}

#[test]
fn nonfinite__student_t_survival_endpoints_and_nan() {
    use antecedent_stats::special::student_t_sf;
    assert_eq!(student_t_sf(f64::INFINITY, 1.0), 0.0);
    assert_eq!(student_t_sf(f64::NEG_INFINITY, 1.0), 1.0);
    assert!(student_t_sf(f64::NAN, 1.0).is_nan());
    assert!(student_t_sf(0.0, f64::INFINITY).is_nan());
}

#[test]
fn underflow__gamma_survival_at_subnormal_probabilities() {
    use antecedent_stats::special::gamma_q;
    for x in [709.0_f64, 730.0, 743.0, 745.0, 746.0] {
        // The unit-shape gamma law is Exp(1), so its survival is e^(-x).
        let expected = (-x).exp();
        assert!(gamma_q(1.0, x).to_bits().abs_diff(expected.to_bits()) <= 2, "x = {x}");
    }
}

#[test]
fn cancellation__ridge_preserves_a_small_penalty_on_a_null_direction() {
    use antecedent_stats::regularized::{RidgeIntercept, fit_ridge_with};
    let lambda = power_of_two(-60);
    // x1=x2=[1,-1]. The minimum norm solution splits the coefficient exactly.
    let fit =
        fit_ridge_with(&[1.0, -1.0, 1.0, -1.0], 2, 2, &[2.0, -2.0], lambda, RidgeIntercept::None)
            .unwrap();
    assert!(
        fit.coefficients.iter().all(|coefficient| (coefficient - 1.0).abs() < 5e-7),
        "{:?}",
        fit.coefficients
    );
}
