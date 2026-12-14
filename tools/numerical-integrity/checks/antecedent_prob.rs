#![allow(non_snake_case, reason = "The double underscore separates the regime from the case name.")]

use antecedent_prob::{
    BetaBinomialPosterior, BetaHyperparameters, GammaHyperparameters, GammaPoissonPosterior,
};

#[test]
fn ordinary__beta_posterior_matches_symmetry_and_dyadic_moments() {
    // Beta(1,1) and one success of two give Beta(2,2).
    let posterior =
        BetaBinomialPosterior::new(BetaHyperparameters { alpha: 1.0, beta: 1.0 }, 1, 2).unwrap();
    assert_eq!(posterior.mean().to_bits(), 0.5_f64.to_bits());
    assert_eq!(posterior.variance().to_bits(), 0.05_f64.to_bits());
    assert!((posterior.cdf(0.5) - 0.5).abs() <= 8.0 * f64::EPSILON);
}

#[test]
fn overflow__balanced_beta_has_representable_variance() {
    let shape = f64::from_bits(1623_u64 << 52); // 2^600
    let posterior =
        BetaBinomialPosterior::new(BetaHyperparameters { alpha: shape, beta: shape }, 0, 0)
            .unwrap();
    // 1 / [4(2·2^600 + 1)] rounds to 2^-603, even though alpha*beta overflows.
    let expected = f64::from_bits(420_u64 << 52);
    assert_eq!(posterior.mean().to_bits(), 0.5_f64.to_bits());
    assert_eq!(posterior.variance().to_bits(), expected.to_bits());
}

#[test]
fn overflow__balanced_beta_retains_mean_when_shape_sum_overflows() {
    let shape = f64::from_bits(2046_u64 << 52); // 2^1023
    let posterior =
        BetaBinomialPosterior::new(BetaHyperparameters { alpha: shape, beta: shape }, 0, 0)
            .unwrap();
    assert_eq!(posterior.mean().to_bits(), 0.5_f64.to_bits());
}

#[test]
fn underflow__balanced_beta_has_representable_variance() {
    let shape = f64::from_bits(423_u64 << 52); // 2^-600
    let posterior =
        BetaBinomialPosterior::new(BetaHyperparameters { alpha: shape, beta: shape }, 0, 0)
            .unwrap();
    // 1 / [4(2·2^-600 + 1)] rounds to 1/4 while the shape product underflows.
    assert_eq!(posterior.variance().to_bits(), 0.25_f64.to_bits());
}

#[test]
fn overflow__gamma_posterior_retains_moments_after_rate_sum_overflows() {
    let scale = f64::from_bits(2046_u64 << 52); // 2^1023
    let posterior = GammaPoissonPosterior::from_totals(
        GammaHyperparameters { shape: scale, rate: scale },
        0,
        scale,
    )
    .unwrap();
    // Posterior shape 2^1023 and rate 2^1024 give mean 1/2 and variance 2^-1025.
    let variance_bits = 1 << (1074 - 1025);
    assert_eq!(posterior.mean().to_bits(), 0.5_f64.to_bits());
    assert_eq!(posterior.variance().to_bits(), variance_bits);
}
