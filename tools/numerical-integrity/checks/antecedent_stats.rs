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
        let actual = gamma_q(1.0, x);
        // Allow log-domain rounding proportional to |x|, with a two-ulp floor
        // at the bottom of the subnormal range.
        let tolerance = (4.0 * x * f64::EPSILON * expected).max(f64::from_bits(2));
        assert!(
            (actual - expected).abs() <= tolerance,
            "x={x}: got {actual:e}, expected {expected:e}, tolerance {tolerance:e}",
        );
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

fn cusum_against_exact_prefixes(origin: f64) {
    let mut mismatches = 0;
    let mut first_mismatch = None;
    for n in [4_usize, 8, 16, 32, 64] {
        for seed in 0..64_u64 {
            let mut rng = seed + 1;
            let offsets: Vec<_> = (0..n)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    i64::try_from(rng & 255).unwrap() - 128
                })
                .collect();
            let total = offsets.iter().sum::<i64>();
            let count = i64::try_from(n).unwrap();
            let mut prefix = offsets[0];
            let mut maximum = 0;
            for (index, &value) in offsets.iter().enumerate().skip(1).take(n - 2) {
                prefix += value;
                let prefix_size = i64::try_from(index + 1).unwrap();
                maximum = maximum.max((count * prefix - prefix_size * total).abs());
            }
            // The integer numerator is exact; n is a power of two.
            let expected = maximum as f64 / count as f64;
            let input: Vec<_> = offsets.iter().map(|&offset| origin + offset as f64).collect();
            let got = max_abs_cusum(&input);
            if got.to_bits() != expected.to_bits() {
                mismatches += 1;
                first_mismatch.get_or_insert_with(|| {
                    format!("n={n} seed={seed}, {offsets:?}: got {got}, expected {expected}")
                });
            }
        }
    }
    assert_eq!(
        mismatches,
        0,
        "first of {mismatches} mismatches with origin {origin}: {}",
        first_mismatch.as_deref().unwrap_or("")
    );
}

#[test]
fn ordinary__cusum_matches_generated_integer_prefixes() {
    cusum_against_exact_prefixes(0.0);
}

#[test]
fn cancellation__cusum_matches_generated_shifted_integer_prefixes() {
    cusum_against_exact_prefixes(4_503_599_627_370_496.0);
}

fn nearest_matches_analytic_caliper(exponents: &[i32]) {
    use antecedent_core::ExecutionContext;
    use antecedent_stats::matching::{MatchingDistance, MatchingIndex};
    use antecedent_stats::matching_boxtree::BoxTreeIndex;
    let ctx = ExecutionContext::production_default(1);
    let id: Vec<usize> = (0..64).collect();
    for &exponent in exponents {
        let scale = power_of_two(exponent);
        let mut coordinates: Vec<_> = (1..=64).map(|k| f64::from(k) * scale).collect();
        coordinates.reverse();
        let kd =
            MatchingIndex::exact_within(&coordinates, 1, &id, MatchingDistance::Euclidean, &ctx)
                .unwrap();
        let boxed = BoxTreeIndex::exact_within(&coordinates, 1, &ctx).unwrap();
        // Exactly one donor lies at the inclusive caliper. Others are at integer multiples.
        assert_eq!(kd.nearest(&[0.0], Some(scale)).unwrap(), Some((63, scale)));
        assert_eq!(boxed.nearest(&[0.0], Some(scale)).unwrap(), Some((63, scale)));
        assert_eq!(kd.nearest(&[0.0], Some(scale.next_down())).unwrap(), None);
        assert_eq!(boxed.nearest(&[0.0], Some(scale.next_down())).unwrap(), None);
    }
}

#[test]
fn underflow__matching_prunes_by_the_unsquared_caliper() {
    nearest_matches_analytic_caliper(&[-1074, -1022, -700, -540]);
}

#[test]
fn overflow__matching_prunes_by_the_unsquared_caliper() {
    nearest_matches_analytic_caliper(&[512, 700, 1000]);
}

#[test]
fn boundary__matching_obeys_the_inclusive_caliper() {
    nearest_matches_analytic_caliper(&[-3, 0, 3]);
}

#[test]
fn ordinary__faer_fit_and_inverse_information() {
    use antecedent_stats::{FaerBackend, LeastSquaresWorkspace};
    let design = [1.0, 1.0, 1.0, 1.0, -2.0, -1.0, 1.0, 2.0];
    let outcome = [-3.0, -3.0, 7.0, 7.0];
    let (fit, _) = FaerBackend
        .least_squares_with_information_root(
            &design,
            4,
            2,
            &outcome,
            &mut LeastSquaresWorkspace::default(),
        )
        .unwrap();
    // The added residual [1,-2,2,-1] is orthogonal to both columns.
    for (got, expected) in fit.coefficients.iter().zip([2.0, 3.0]) {
        assert!((got - expected).abs() <= 16.0 * f64::EPSILON);
    }
    let inverse = FaerBackend.least_squares_inverse_information(&design, 4, 2).unwrap();
    for (got, expected) in inverse.iter().zip([0.25, 0.0, 0.0, 0.1]) {
        assert!((got - expected).abs() <= 16.0 * f64::EPSILON);
    }
}

#[test]
fn boundary__faer_min_norm_resolves_exact_rank_deficiency() {
    use antecedent_stats::FaerBackend;
    let fit =
        FaerBackend.min_norm_least_squares(&[1.0, -1.0, 1.0, -1.0], 2, 2, &[2.0, -2.0]).unwrap();
    assert_eq!(fit.rank, 1);
    for coefficient in fit.coefficients {
        assert!((coefficient - 1.0).abs() <= 16.0 * f64::EPSILON);
    }
}

#[test]
fn ordinary__faer_symmetric_eigen_matches_exact_roots() {
    // Characteristic polynomial (lambda - 1)(lambda - 3).
    let (values, _) =
        antecedent_stats::covariance::symmetric_eigen(&[2.0, 1.0, 1.0, 2.0], 2).unwrap();
    for (got, expected) in values.iter().zip([1.0, 3.0]) {
        assert!((got - expected).abs() <= 16.0 * f64::EPSILON);
    }
}

#[test]
fn overflow__faer_inverse_information_refuses_unrepresentable_result() {
    // The true inverse information is 1e400. The normalized triangular solve
    // itself is finite, and the final product must take the range refusal.
    let result = antecedent_stats::FaerBackend.least_squares_inverse_information(&[1e-200], 1, 1);
    assert!(matches!(result, Err(antecedent_stats::StatsError::Backend(_))));
}

#[test]
fn underflow__faer_inverse_information_preserves_binary64_rounding() {
    // The reciprocals of these dyadic inputs are exact in binary64.
    // 2^-1030 is subnormal, and 2^-1100 rounds to zero.
    for (power, expected) in [(515, 1_u64 << 44), (550, 0)] {
        let design = [power_of_two(power)];
        let inverse =
            antecedent_stats::FaerBackend.least_squares_inverse_information(&design, 1, 1).unwrap();
        assert_eq!(inverse[0].to_bits(), expected);
    }
}

#[test]
fn ordinary__faer_gram_matches_integer_column_products() {
    use antecedent_stats::gram::form_xtx;
    let (rows, cols) = (2048, 16);
    let design: Vec<_> =
        (0..rows * cols).map(|k| if k / rows == k % rows { 2.0 } else { 0.0 }).collect();
    let mut gram = vec![0.0; cols * cols];
    form_xtx(&design, rows, cols, &mut gram);
    for row in 0..cols {
        for col in 0..cols {
            assert_eq!(gram[row * cols + col], if row == col { 4.0 } else { 0.0 });
        }
    }
}

#[test]
fn overflow__ln_beta_preserves_representable_large_balanced_value() {
    use antecedent_stats::special::ln_beta;
    let shape = 2.0_f64.powi(1023);
    // Stirling leaves the leading -2a ln(2). The correction is hundreds,
    // far below one ulp of this binary64 result.
    let expected = -shape * (2.0 * std::f64::consts::LN_2);
    let actual = ln_beta(shape, shape);
    assert!(
        (actual / expected - 1.0).abs() <= 2e-15,
        "{actual:e} vs {expected:e}"
    );
}

#[test]
fn underflow__beta_quantile_resolves_small_representable_medians() {
    use antecedent_stats::special::beta_quantile;
    for exponent in [32, 128, 256, 512] {
        let shape = 2.0_f64.powi(exponent);
        // I_x(1,b) = 1 - (1-x)^b, inverted with expm1 to preserve small x.
        let expected = -(-std::f64::consts::LN_2 / shape).exp_m1();
        let actual = beta_quantile(0.5, 1.0, shape);
        assert!(
            (actual / expected - 1.0).abs() <= 2e-12,
            "2^{exponent}: {actual:e} vs {expected:e}"
        );
    }
}

#[test]
fn cancellation__upper_gamma_preserves_small_shape_tail() {
    use antecedent_stats::special::gamma_q;
    for exponent in [-32, -64, -128, -256, -512] {
        let shape = 2.0_f64.powi(exponent);
        // For 0<a<=1, Gamma(1+a) <= 1 by log convexity and >= 1/e
        // by integrating t^a e^-t for t>=1. Bound the numerator below
        // on [1,2] and above on [1/2,1] and [1,infinity).
        let actual = gamma_q(shape, 0.5);
        assert!(
            actual >= shape / 16.0 && actual <= 4.0 * shape,
            "2^{exponent}: {actual:e}"
        );
    }
}

#[test]
fn overflow__poisson_log_mass_preserves_finite_deviance() {
    use antecedent_stats::special::poisson_log_mass;
    let count = power_of_two(1023);
    // Rounded from k*ln(rate) - rate - ln(k!) using 380 decimal digits.
    // Stirling beyond the 1/(12*k) term contributes less than 1e-900.
    for (ratio, expected) in [(8.0, -1.082_608_145_410_412_5e308), (16.0, -1.649_463_198_916_857e308)] {
        let actual = poisson_log_mass(count / ratio, count);
        assert!(
            (actual / expected - 1.0).abs() <= 2e-15, "ratio {ratio}: {actual:e} vs {expected:e}"
        );
    }
}

#[test]
fn overflow__population_moments_of_a_finite_constant_are_finite() {
    use antecedent_stats::divergence::mean_var;
    let value = power_of_two(1023);
    assert_eq!(mean_var(&[value; 2]), (value, 0.0));
}

#[test]
fn cancellation__population_moments_preserve_adjacent_variance() {
    use antecedent_stats::divergence::mean_var;
    let base = power_of_two(52);
    let (_, shifted) = mean_var(&[base, base.next_up()]);
    // The two observations are exactly a unit apart. Variance equals 1/4.
    assert_eq!(shifted.to_bits(), 0.25_f64.to_bits());
}
