//! Engineering tests of the surface `adaptive_inference_oracle.rs` covers. `adaptive_inference_oracle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::needless_range_loop, reason = "enumerations index parallel per-arm arrays by arm")]

use antecedent_core::CausalRng;
use antecedent_stats::adaptive_inference::{
    AdaptiveInferenceError, BetaPosterior, Estimand, OutcomeModelPrior, Sidedness,
    SpendingFunction, WeightScheme, adaptive_scores, best_arm_probabilities, boundaries,
    regularized_incomplete_beta, weighted_estimate,
};

fn never() -> bool {
    false
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn post(alpha: f64, beta: f64) -> BetaPosterior {
    BetaPosterior::new(alpha, beta).expect("valid posterior")
}

// -- Beta posterior ---------------------------------------------------------------------------

#[test]
fn counts_update_the_beta_posterior_and_its_moments() {
    let p = BetaPosterior::from_counts(1.0, 1.0, 7, 3).unwrap();
    close(p.alpha(), 8.0, 0.0, "alpha");
    close(p.beta(), 4.0, 0.0, "beta");
    close(p.mean(), 8.0 / 12.0, 1e-15, "mean");
    // alpha beta / ((alpha + beta)^2 (alpha + beta + 1)) = 32 / (144 * 13).
    close(p.variance(), 32.0 / (144.0 * 13.0), 1e-15, "variance");
}

#[test]
fn a_beta_shape_below_one_or_not_finite_is_refused() {
    let shape = "a Beta shape must be finite and at least one";
    assert_eq!(
        BetaPosterior::new(0.5, 1.0).err(),
        Some(AdaptiveInferenceError::InvalidParameter(shape)),
        "a shape below one is refused"
    );
    assert_eq!(
        BetaPosterior::new(f64::NAN, 1.0).err(),
        Some(AdaptiveInferenceError::InvalidParameter(shape))
    );
}

#[test]
fn incomplete_beta_matches_closed_forms_and_scipy() {
    let x: f64 = 0.37;
    // Integer shapes: I_x(a, b) = sum_{j=a}^{a+b-1} C(a+b-1, j) x^j (1-x)^(a+b-1-j).
    for (a, b) in [(1_u32, 1_u32), (2, 1), (1, 3), (3, 2), (4, 5), (6, 6)] {
        let n = a + b - 1;
        let mut expected = 0.0;
        for j in a..=n {
            let mut binomial = 1.0;
            for i in 0..j {
                binomial *= f64::from(n - i) / f64::from(i + 1);
            }
            expected += binomial
                * x.powi(i32::try_from(j).unwrap())
                * (1.0 - x).powi(i32::try_from(n - j).unwrap());
        }
        let value = regularized_incomplete_beta(x, f64::from(a), f64::from(b)).unwrap();
        close(value, expected, 1e-12, &format!("I_x({a},{b})"));
    }
    // Non-integer and large shapes against scipy.special.betainc.
    close(
        regularized_incomplete_beta(0.3, 2.5, 4.0).unwrap(),
        0.352_197_585_906_767_2,
        1e-12,
        "I_0.3(2.5,4)",
    );
    close(
        regularized_incomplete_beta(0.55, 30.0, 20.0).unwrap(),
        0.232_888_606_786_569_3,
        1e-12,
        "I_0.55(30,20)",
    );
    close(
        regularized_incomplete_beta(0.56, 500.0, 400.0).unwrap(),
        0.604_862_187_242_888_3,
        1e-9,
        "I_0.56(500,400)",
    );
    assert_eq!(
        regularized_incomplete_beta(1.5, 1.0, 1.0),
        Err(AdaptiveInferenceError::InvalidParameter(
            "incomplete beta argument must lie in [0, 1]"
        ))
    );
    assert_eq!(
        regularized_incomplete_beta(0.5, 0.0, 1.0),
        Err(AdaptiveInferenceError::InvalidParameter(
            "incomplete beta shapes must be finite and positive"
        ))
    );
}

#[test]
fn best_arm_probabilities_are_exchangeable_normalized_and_match_scipy() {
    let uniform = [post(1.0, 1.0); 3];
    for p in best_arm_probabilities(&uniform, &never).unwrap() {
        close(p, 1.0 / 3.0, 1e-10, "exchangeable arms");
    }
    // Beta(2,1) against two uniforms: P(best) = E[theta^2] = 1/2, then 1/4 each.
    let p =
        best_arm_probabilities(&[post(2.0, 1.0), post(1.0, 1.0), post(1.0, 1.0)], &never).unwrap();
    close(p[0], 0.5, 1e-10, "arm 0");
    close(p[1], 0.25, 1e-10, "arm 1");
    close(p[2], 0.25, 1e-10, "arm 2");
    // scipy quad for (8,4), (5,7), (3,3).
    let p =
        best_arm_probabilities(&[post(8.0, 4.0), post(5.0, 7.0), post(3.0, 3.0)], &never).unwrap();
    close(p[0], 0.709_572_080_900_658_1, 1e-9, "arm 0");
    close(p[1], 0.064_502_417_759_927_43, 1e-9, "arm 1");
    close(p[2], 0.225_925_501_330_939_4, 1e-9, "arm 2");
    close(p.iter().sum::<f64>(), 1.0, 1e-9, "normalization");
    // Permutation invariance.
    let q =
        best_arm_probabilities(&[post(3.0, 3.0), post(8.0, 4.0), post(5.0, 7.0)], &never).unwrap();
    close(q[1], p[0], 1e-12, "relabelled arm");
    assert_eq!(
        best_arm_probabilities(&[post(1.0, 1.0)], &never).err(),
        Some(AdaptiveInferenceError::Shape("a posterior comparison needs between 2 and 64 arms")),
        "one arm is not a comparison"
    );
}

// -- adaptively weighted scores ------------------------------------------------------------------

const HAND_ARMS: [usize; 4] = [0, 1, 1, 0];
const HAND_PROBABILITIES: [f64; 8] = [0.5, 0.5, 0.5, 0.5, 0.3, 0.7, 0.2, 0.8];
const HAND_OUTCOMES: [f64; 4] = [1.0, 0.0, 1.0, 0.0];
const PRIOR: OutcomeModelPrior = OutcomeModelPrior { mean: 0.5, strength: 1.0 };

fn hand_scores() -> Vec<f64> {
    adaptive_scores(2, &HAND_ARMS, &HAND_PROBABILITIES, &HAND_OUTCOMES, PRIOR, &never).unwrap()
}

#[test]
fn a_low_probability_arm_is_refused_not_clipped() {
    let scores = hand_scores();
    let outcome = weighted_estimate(
        2,
        &HAND_PROBABILITIES,
        &scores,
        Estimand::ArmMean(0),
        WeightScheme::Uniform,
        None,
        0.25,
    );
    assert!(matches!(outcome, Err(AdaptiveInferenceError::Positivity { unit: 3, arm: 0, .. })));
    let bad = adaptive_scores(2, &[0, 1], &[0.7, 0.2, 0.5, 0.5], &[0.0, 1.0], PRIOR, &never);
    assert!(
        matches!(bad, Err(AdaptiveInferenceError::InvalidParameter(_))),
        "rows must sum to one"
    );
}

fn uniform01(rng: &mut CausalRng) -> f64 {
    rng.next_f64()
}

#[test]
fn simulated_epsilon_greedy_trials_recover_the_contrast_with_calibrated_variance() {
    // Whole-procedure simulation of epsilon-greedy trials, fixed seeds. Engineering asserts only
    // that every trial yields a finite estimate and a finite positive variance. Unbiasedness of
    // the contrast and calibration of its variance are repeated-sampling claims, measured by
    // `epsilon_greedy_contrast_is_unbiased_over_repeated_trials` and
    // `epsilon_greedy_reported_variance_matches_the_empirical_variance` in
    // `adaptive_measurement.rs` (same design: arms 0.4/0.6, epsilon 0.3, horizon 300,
    // variance-stabilized weights).
    let (truth, replicates, horizon, epsilon) = ([0.4, 0.6], 20_u64, 300_usize, 0.3);
    let mut estimates = Vec::new();
    let mut variances = Vec::new();
    for replicate in 0..replicates {
        let mut rng = CausalRng::from_seed(0xAD_A971_0000 + replicate);
        let (mut sum, mut count) = ([0.0_f64; 2], [0.0_f64; 2]);
        let (mut arms, mut probabilities, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..horizon {
            let means = [
                if count[0] > 0.0 { sum[0] / count[0] } else { 0.5 },
                if count[1] > 0.0 { sum[1] / count[1] } else { 0.5 },
            ];
            let mut e = [epsilon / 2.0; 2];
            if (means[0] - means[1]).abs() < f64::EPSILON {
                e = [0.5, 0.5];
            } else {
                e[usize::from(means[1] > means[0])] += 1.0 - epsilon;
            }
            let arm = usize::from(uniform01(&mut rng) >= e[0]);
            let y = f64::from(u8::from(uniform01(&mut rng) < truth[arm]));
            arms.push(arm);
            probabilities.extend_from_slice(&e);
            outcomes.push(y);
            sum[arm] += y;
            count[arm] += 1.0;
        }
        let scores = adaptive_scores(2, &arms, &probabilities, &outcomes, PRIOR, &never).unwrap();
        let fit = weighted_estimate(
            2,
            &probabilities,
            &scores,
            Estimand::Contrast { plus: 1, minus: 0 },
            WeightScheme::VarianceStabilizing,
            None,
            0.01,
        )
        .unwrap();
        estimates.push(fit.estimate);
        variances.push(fit.variance);
    }
    assert_eq!(estimates.len(), usize::try_from(replicates).unwrap());
    assert!(estimates.iter().all(|e| e.is_finite()));
    assert!(variances.iter().all(|v| v.is_finite() && *v > 0.0));
}

// -- confidence sequence ---------------------------------------------------------------------------

// -- group-sequential boundaries ------------------------------------------------------------------

#[test]
fn spending_functions_match_their_closed_forms() {
    // 2 - 2 Phi(1.959963984540054 / sqrt(0.5)) and 0.05 ln(1 + (e - 1)/2).
    close(
        SpendingFunction::OBrienFlemingType.spend(0.5, 0.05),
        0.005_574_596_680_784_305,
        1e-12,
        "OBF-type at 1/2",
    );
    close(
        SpendingFunction::PocockType.spend(0.5, 0.05),
        0.031_005_725_347_913_876,
        1e-12,
        "Pocock-type at 1/2",
    );
    close(SpendingFunction::OBrienFlemingType.spend(1.0, 0.05), 0.05, 1e-12, "total");
    close(SpendingFunction::PocockType.spend(1.0, 0.05), 0.05, 1e-12, "total");
}

#[test]
fn two_sided_boundaries_match_an_independent_grid_recursion() {
    // Computed by the trapezoid-rule recursion on a 4001-point grid in an
    // independent implementation (SciPy and NumPy).
    let b = boundaries(
        &[1.0 / 3.0, 2.0 / 3.0, 1.0],
        0.05,
        SpendingFunction::OBrienFlemingType,
        Sidedness::TwoSidedSymmetric,
        &never,
    )
    .unwrap();
    for (got, want) in b.critical.iter().zip([3.394_757_2, 2.406_732_9, 2.015_246_9]) {
        close(*got, want, 5e-5, "two-sided OBF-type");
    }
    let pocock = boundaries(
        &[1.0 / 3.0, 2.0 / 3.0, 1.0],
        0.05,
        SpendingFunction::PocockType,
        Sidedness::TwoSidedSymmetric,
        &never,
    )
    .unwrap();
    for (got, want) in pocock.critical.iter().zip([2.279_428_2, 2.294_911_4, 2.295_938_7]) {
        close(*got, want, 5e-5, "two-sided Pocock-type");
    }
    // The spending bookkeeping adds to the total.
    close(b.cumulative_spend[2], 0.05, 1e-12, "total alpha");
    close(b.spend_increments.iter().sum::<f64>(), 0.05, 1e-12, "increments");
}

#[test]
fn invalid_information_fractions_are_refused() {
    let increasing = AdaptiveInferenceError::InvalidParameter(
        "information fractions must be strictly increasing in (0, 1]",
    );
    for (bad, want) in [
        (
            vec![],
            AdaptiveInferenceError::Shape("a group-sequential rule has between 1 and 20 looks"),
        ),
        (vec![0.5, 0.5, 1.0], increasing.clone()),
        (vec![0.0, 1.0], increasing.clone()),
        (vec![0.5, 1.2], increasing),
    ] {
        let outcome = boundaries(
            &bad,
            0.05,
            SpendingFunction::OBrienFlemingType,
            Sidedness::TwoSidedSymmetric,
            &never,
        );
        assert_eq!(outcome.err(), Some(want), "{bad:?} must be refused with its reason");
    }
    let cancelled = boundaries(
        &[0.5, 1.0],
        0.05,
        SpendingFunction::OBrienFlemingType,
        Sidedness::TwoSidedSymmetric,
        &|| true,
    );
    assert_eq!(cancelled, Err(AdaptiveInferenceError::Cancelled));
}
