#![allow(
    non_snake_case,
    reason = "The double underscore separates the regime from the case name."
)]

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
    assert_eq!(
        max_abs_cusum(&[2.0, -1.0, -1.0]).to_bits(),
        1.0_f64.to_bits()
    );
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
