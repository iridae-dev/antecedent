#![allow(non_snake_case, reason = "The double underscore separates the regime from the case name.")]

use antecedent_kernels::numeric::{mean, sigmoid};
use antecedent_kernels::welford::Welford;

#[test]
fn overflow__mean_of_same_sign_values() {
    for value in [f64::MAX, -f64::MAX] {
        assert_eq!(mean(&[value; 3]).to_bits(), value.to_bits());
    }
}

#[test]
fn cancellation__mean_of_exact_dyadic_sum() {
    let wide = f64::from_bits(1123_u64 << 52);
    assert_eq!(mean(&[wide, 3.0, -wide]).to_bits(), 1.0_f64.to_bits());
}

#[test]
fn nonfinite__mean_distinguishes_infinity_and_nan() {
    assert_eq!(mean(&[f64::INFINITY, 1.0]), f64::INFINITY);
    assert!(mean(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    assert!(mean(&[f64::NAN, 1.0]).is_nan());
    assert!(mean(&[]).is_nan());
}

#[test]
fn underflow__sigmoid_rounds_at_the_smallest_subnormal() {
    // At -745 the exact value is between 0.5 and 1.5 times 2^-1074.
    // At -746 it lies below the midpoint between zero and 2^-1074.
    assert_eq!(sigmoid(-745.0).to_bits(), 1);
    assert_eq!(sigmoid(-746.0).to_bits(), 0);
}

#[test]
fn overflow__sigmoid_at_extreme_finite_arguments() {
    assert_eq!(sigmoid(-f64::MAX).to_bits(), 0);
    assert_eq!(sigmoid(f64::MAX).to_bits(), 1.0_f64.to_bits());
}

#[test]
fn boundary__welford_variance_of_adjacent_values() {
    let lower: f64 = 4_503_599_627_370_496.0;
    let upper = lower.next_up();
    for pair in [[lower, upper], [upper, lower]] {
        let mut moments = Welford::default();
        for value in pair {
            moments.push(value);
        }
        // The ordinates differ by exactly one. The two centered squares sum to 1/2.
        assert_eq!(moments.m2().to_bits(), 0.5_f64.to_bits());
    }
}

#[test]
fn overflow__weighted_welford_preserves_representable_scatter() {
    let value = f64::from_bits(2046_u64 << 52); // 2^1023
    let small_weight = f64::from_bits(23_u64 << 52); // 2^-1000
    let mut moments = Welford::default();
    moments.try_push_weighted(2.0, value).unwrap();
    let initial_scatter = moments.m2();
    moments.try_push_weighted(small_weight, value.next_up()).unwrap();

    // A single observation has zero scatter. The second observation has gap
    // 2^971, and its weighted square rounds to 2^942 after the mass correction.
    let expected = f64::from_bits(1965_u64 << 52);
    assert_eq!(
        (initial_scatter, moments.sample_variance().unwrap()),
        (0.0, expected),
    );
}

#[test]
fn overflow__welford_preserves_mean_of_opposite_values() {
    let value = f64::from_bits(2046_u64 << 52); // 2^1023
    for series in [[value, -value], [-value, value]] {
        let mut moments = Welford::default();
        for observation in series {
            moments.try_push(observation).unwrap();
        }
        // Opposite values cancel exactly, while their scatter exceeds binary64.
        assert_eq!((moments.mean(), moments.m2()), (0.0, f64::INFINITY));
    }
}

fn sd_of_symmetric_dyadic_triples(exponents: std::ops::RangeInclusive<i32>) {
    for exponent in exponents {
        let scale = if exponent < -1022 {
            f64::from_bits(1 << (exponent + 1074))
        } else {
            f64::from_bits(u64::try_from(exponent + 1023).unwrap() << 52)
        };
        // Mean 0, sum of squares 2s², divisor 2.
        assert_eq!(
            antecedent_kernels::numeric::sample_std(&[-scale, 0.0, scale]).to_bits(),
            scale.to_bits(),
            "scale = 2^{exponent}"
        );
    }
}

#[test]
fn underflow__sample_sd_recovers_unsquarable_gaps() {
    sd_of_symmetric_dyadic_triples(-1074..=-512);
}

#[test]
fn ordinary__sample_sd_of_dyadic_triples() {
    sd_of_symmetric_dyadic_triples(-511..=510);
}

#[test]
fn overflow__sample_sd_recovers_unsquarable_gaps() {
    sd_of_symmetric_dyadic_triples(511..=1023);
}

#[test]
fn ordinary__cholesky_exact_known_factor() {
    use antecedent_kernels::cholesky_spd_into;
    let a = [4.0, 6.0, 6.0, 25.0];
    let mut l = [0.0; 4];
    cholesky_spd_into(&a, 2, &mut l).unwrap();
    // L = [[2,0],[3,4]], and multiplying L by Lᵀ over the integers gives A.
    assert_eq!(l, [2.0, 0.0, 3.0, 4.0]);
}

#[test]
fn boundary__cholesky_detects_exact_singularity() {
    use antecedent_kernels::{CholeskyError, cholesky_spd_into};
    let mut l = [0.0; 4];
    assert!(matches!(
        cholesky_spd_into(&[1.0; 4], 2, &mut l),
        Err(CholeskyError::NotPositiveDefinite { index: 1 })
    ));
}

#[test]
fn cancellation__masked_mean_retains_small_terms() {
    use antecedent_kernels::{scalar::masked_mean, view::F64VectorView};
    let scale = 2.0_f64.powi(53);
    let data = [scale, 1.0, -scale, 1.0];
    assert_eq!(
        masked_mean(F64VectorView::contiguous(&data), None).unwrap(),
        Some(0.5)
    );
}

#[test]
fn cancellation__masked_second_moments_are_translation_invariant() {
    use antecedent_kernels::{
        scalar::{masked_covariance, masked_variance},
        view::F64VectorView,
    };
    let origin = 2.0_f64.powi(52);
    let shifted = [origin, origin + 1.0];
    let view = F64VectorView::contiguous(&shifted);
    assert_eq!(
        (
            masked_variance(view, None).unwrap(),
            masked_covariance(view, view, None).unwrap()
        ),
        (Some(0.25), Some(0.25)),
    );
}

#[test]
fn overflow__masked_covariance_with_a_constant_is_zero() {
    use antecedent_kernels::{scalar::masked_covariance, view::F64VectorView};
    let x = [2.0_f64.powi(1023); 2];
    let y = [-1.0, 1.0];
    assert_eq!(
        masked_covariance(
            F64VectorView::contiguous(&x),
            F64VectorView::contiguous(&y),
            None
        )
        .unwrap(),
        Some(0.0),
    );
}

#[test]
fn underflow__weighted_mean_is_invariant_to_a_shared_weight_scale() {
    use antecedent_kernels::scalar::weighted_mean;
    for exponent in [-1, -512, -1022, -1023, -1073, -1074] {
        let scale = if exponent < -1022 {
            f64::from_bits(1 << (exponent + 1074))
        } else {
            2.0_f64.powi(exponent)
        };
        assert_eq!(
            weighted_mean(&[0.5], &[scale]).unwrap(),
            Some(0.5),
            "2^{exponent}"
        );
    }
}

#[test]
fn overflow__gaussian_log_density_scales_the_residual() {
    use antecedent_kernels::special::gaussian_log_density_common_mean;
    let scale = 2.0_f64.powi(1023);
    let mut actual = [0.0; 2];
    gaussian_log_density_common_mean(&[scale, -scale], -scale, scale, &mut actual).unwrap();
    // The points are two and zero standard deviations from the mean.
    let expected = [-712.008_504_246_028_7, -710.008_504_246_028_7];
    for (got, expected) in actual.into_iter().zip(expected) {
        assert!((got - expected).abs() <= 2e-13, "{got} vs {expected}");
    }
}

#[test]
fn underflow__gaussian_log_density_accepts_subnormal_scale() {
    use antecedent_kernels::special::gaussian_log_density;
    let scale = f64::from_bits(1);
    let mut actual = [0.0; 2];
    gaussian_log_density(&[scale, 0.0], &[0.0; 2], scale, &mut actual).unwrap();
    // The points are one and zero standard deviations from the mean.
    let expected = [743.021_133_388_176_6, 743.521_133_388_176_6];
    for (got, expected) in actual.into_iter().zip(expected) {
        assert!((got - expected).abs() <= 2e-13, "{got} vs {expected}");
    }
}

#[test]
fn cancellation__pearson_correlation_is_translation_invariant() {
    use antecedent_kernels::{ParCorrMode, ParCorrQuery, ParCorrWorkspace, partial_correlation_batch};
    let x = [0.0, 2.0, 2.0, 3.0];
    let shifted = x.map(|value| 4_503_599_627_370_496.0 + value);
    let y = [-1.0, 0.0, 0.0, 1.0];
    let query = ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 0 };
    // The exact centered dot product is 3 and the sums of squares are 19/4 and 2.
    let expected = 3.0 / 9.5_f64.sqrt();
    let mut workspace = ParCorrWorkspace::default();
    for mode in [ParCorrMode::Native, ParCorrMode::Portable] {
        let mut out = [None];
        for column in [&x, &shifted] {
            partial_correlation_batch(&[column, &y], &[query], &[], &mut out, &mut workspace, mode)
                .unwrap();
            let actual = out[0].unwrap();
            assert!((actual - expected).abs() <= 2e-15, "{actual} vs {expected}");
        }
    }
}

#[test]
fn cancellation__binomial_mode_mass_preserves_the_next_draw_interval() {
    use antecedent_core::CausalRng;
    use antecedent_kernels::sample_binomial;
    let trials = 1_u64 << 45;
    let mut rng = CausalRng::from_seed(267);
    let uniform = rng.clone().next_f64();
    // Closed-form binomial masses evaluated with 100 decimal digits.
    let after_one = 0.367_879_441_171_447_55;
    let after_two = 0.551_819_161_757_171_3;
    assert!(uniform > after_one && uniform < after_two);
    assert_eq!(sample_binomial(&mut rng, trials, 2.0_f64.powi(-45)), 2);
}
