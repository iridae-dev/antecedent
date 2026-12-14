use antecedent_stats::divergence::max_abs_cusum;
use antecedent_stats::matching::euclidean;

#[test]
fn ordinary__distance_pythagorean_triple() {
    assert_eq!(
        euclidean(&[4.0, -3.0], &[1.0, 1.0]).to_bits(),
        5.0_f64.to_bits()
    );
}

#[test]
fn underflow__distance_pythagorean_triple() {
    let least = f64::from_bits(1);
    for unit in [least, f64::MIN_POSITIVE, f64::from_bits(573_u64 << 52)] {
        let expected = 5.0 * unit;
        let got = euclidean(&[3.0 * unit, 4.0 * unit], &[0.0, 0.0]);
        assert_eq!(got.to_bits(), expected.to_bits(), "unit = {unit:e}");
    }
}

#[test]
fn overflow__distance_pythagorean_triple() {
    let unit = f64::from_bits(2043_u64 << 52);
    let got = euclidean(&[3.0 * unit, 4.0 * unit], &[0.0, 0.0]);
    assert_eq!(got.to_bits(), (5.0 * unit).to_bits());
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
