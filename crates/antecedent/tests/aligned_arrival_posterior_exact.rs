//! The aligned arm-rate posterior of an adaptive trial, against closed-form Beta moments.
//!
//! Two arms, two binary responses per participant and independent responses. The control arm
//! has four participants with 0, 1, 1 and 2 successes: 4 successes and 4 failures, so the
//! uniform-prior posterior is Beta(5, 5) with mean 1/2. The active arm has 2, 2, 1 and 2
//! successes: 7 successes and 1 failure, so the posterior is Beta(8, 2) with mean 4/5. The
//! arms are independent, so the mean of their product is 2/5 and the contrast has mean 3/10.
//! The finite support is a 32 by 32 midpoint quantile grid.
//!
//! With a declared positive response correlation the support is the joint conditional-bin
//! projection. Two exchangeable binary responses with mean p and correlation r have
//! probability p^2 + r p (1 - p) of two successes, 2 p (1 - p) (1 - r) of one and
//! (1 - p)^2 + r p (1 - p) of none. The posterior mean of each arm rate is then the
//! likelihood-weighted mean over a fine grid of p under the uniform prior, and the two arms
//! are independent given the declared correlation.
//!
//! With a Beta(1, 1) prior on the correlation the arms share one estimated correlation. The
//! joint posterior of the correlation `r` and the two arm rates is proportional to the product
//! of each arm's likelihood, so `r` has the posterior weight `Z_active(r) Z_control(r)` where
//! `Z_arm(r)` integrates the arm's likelihood over its rate, and given `r` the arm rates are
//! independent with means `m_arm(r)`. The posterior means are the `r`-weighted means of `m_arm`,
//! the mean product is the `r`-weighted mean of `m_active m_control` and the centered cross
//! moment is positive because both conditional means move with `r`.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::adaptive_arrival_adapter::{AlignedArms, aligned_arrival_posterior};
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, BetaPrior, BorrowingPlan, CorrelationPrior, DecisionRules,
    ParticipantDeclaration, ParticipantSpec,
};

fn spec_declared(correlation: Option<f64>) -> ParticipantSpec {
    ParticipantSpec::new(ParticipantDeclaration {
        arms: 2,
        responses: Some(2),
        correlation,
        correlation_prior: correlation
            .is_none()
            .then_some(CorrelationPrior { alpha: 1.0, beta: 1.0 }),
        borrowing: Some(BorrowingPlan::uniform(2, BetaPrior::UNIFORM)),
        enrolment: Some(vec![4, 4]),
        lag_looks: 0,
        min_exploration: Some(0.1),
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 100.0 }),
    })
    .unwrap()
}

fn spec_with(correlation: f64) -> ParticipantSpec {
    spec_declared(Some(correlation))
}

fn spec() -> ParticipantSpec {
    spec_with(0.0)
}

const OUTCOMES: [(usize, u32); 8] =
    [(0, 0), (0, 1), (0, 1), (0, 2), (1, 2), (1, 2), (1, 1), (1, 2)];

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn independent_arm_rates_match_the_beta_posterior_moments() {
    antecedent::evidence_unit!("capability", "design_based.aligned_arrival_posterior");
    let posterior = aligned_arrival_posterior(
        &spec(),
        &OUTCOMES,
        AlignedArms {
            active: 1,
            control: 0,
            coordinates: 3,
            with_arm_rates: true,
            with_contrast: true,
        },
        &ExecutionContext::for_tests(3),
    )
    .ok()
    .unwrap();
    assert!(posterior.weights.is_none());
    assert_eq!(posterior.draws.len(), 32 * 32 * 3);
    let rows = posterior.draws.chunks(3);
    let n = rows.len() as f64;
    let (mut active, mut control, mut contrast, mut product) = (0.0, 0.0, 0.0, 0.0);
    for row in rows {
        assert!((row[0] - row[1] - row[2]).abs() < 1e-15);
        active += row[0] / n;
        control += row[1] / n;
        contrast += row[2] / n;
        product += row[0] * row[1] / n;
    }
    assert!((active - 0.8).abs() < 3e-3, "{active}");
    assert!((control - 0.5).abs() < 3e-3, "{control}");
    assert!((contrast - 0.3).abs() < 3e-3, "{contrast}");
    assert!((product - 0.4).abs() < 3e-3, "{product}");
}

/// Probability of `successes` out of two exchangeable binary responses with mean `p` and
/// pairwise correlation `r`.
fn pair_pmf(successes: u32, p: f64, r: f64) -> f64 {
    match successes {
        0 => (1.0 - p).powi(2) + r * p * (1.0 - p),
        1 => 2.0 * p * (1.0 - p) * (1.0 - r),
        _ => p * p + r * p * (1.0 - p),
    }
}

/// Posterior mean rate of one arm under the uniform prior on a fine midpoint grid.
fn grid_mean(arm: usize, r: f64) -> f64 {
    const GRID: usize = 40_000;
    let (mut mass, mut moment) = (0.0, 0.0);
    for i in 0..GRID {
        let p = (i as f64 + 0.5) / GRID as f64;
        let likelihood: f64 = OUTCOMES
            .iter()
            .filter(|(row_arm, _)| *row_arm == arm)
            .map(|&(_, successes)| pair_pmf(successes, p, r))
            .product();
        mass += likelihood;
        moment += likelihood * p;
    }
    moment / mass
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn correlated_arm_rates_match_the_grid_posterior_means() {
    antecedent::evidence_unit!("capability", "design_based.aligned_arrival_posterior");
    let r = 0.5;
    let posterior = aligned_arrival_posterior(
        &spec_with(r),
        &OUTCOMES,
        AlignedArms {
            active: 1,
            control: 0,
            coordinates: 3,
            with_arm_rates: true,
            with_contrast: true,
        },
        &ExecutionContext::for_tests(3),
    )
    .ok()
    .unwrap();
    let weights = posterior.weights.as_ref().expect("a correlated support carries masses");
    assert_eq!(posterior.draws.len(), weights.len() * 3);
    assert!(weights.iter().all(|&weight| weight > 0.0));
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    let (mut active, mut control, mut contrast, mut product) = (0.0, 0.0, 0.0, 0.0);
    for (row, &weight) in posterior.draws.chunks(3).zip(weights) {
        assert!((row[0] - row[1] - row[2]).abs() < 1e-15);
        active += weight * row[0];
        control += weight * row[1];
        contrast += weight * row[2];
        product += weight * row[0] * row[1];
    }
    let (want_active, want_control) = (grid_mean(1, r), grid_mean(0, r));
    assert!((active - want_active).abs() < 3e-3, "{active} {want_active}");
    assert!((control - want_control).abs() < 3e-3, "{control} {want_control}");
    assert!((contrast - (want_active - want_control)).abs() < 6e-3, "{contrast}");
    assert!((product - want_active * want_control).abs() < 3e-3, "{product}");
}

/// Control participants with 0, 1, 2 and 2 successes and active participants with 2, 2, 1 and 2.
const SKEWED: [(usize, u32); 8] = [(0, 0), (0, 1), (0, 2), (0, 2), (1, 2), (1, 2), (1, 1), (1, 2)];

/// The likelihood of one arm's participants at rate `p` and correlation `r`.
fn arm_likelihood(arm: usize, p: f64, r: f64) -> f64 {
    SKEWED
        .iter()
        .filter(|(row_arm, _)| *row_arm == arm)
        .map(|&(_, successes)| pair_pmf(successes, p, r))
        .product()
}

/// Posterior moments under a shared Beta(1, 1) correlation by midpoint integration over the
/// correlation and each arm's rate: the means of the active and control rates, the mean of their
/// product and their centered cross moment.
fn shared_correlation_moments() -> (f64, f64, f64, f64) {
    const CORRELATIONS: usize = 400;
    const RATES: usize = 1_000;
    let (mut mass, mut active, mut control, mut product) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..CORRELATIONS {
        let r = (i as f64 + 0.5) / CORRELATIONS as f64;
        let conditional = |arm: usize| {
            let (mut z, mut moment) = (0.0, 0.0);
            for j in 0..RATES {
                let p = (j as f64 + 0.5) / RATES as f64;
                let likelihood = arm_likelihood(arm, p, r);
                z += likelihood / RATES as f64;
                moment += likelihood * p / RATES as f64;
            }
            (z, moment / z)
        };
        let (z_active, m_active) = conditional(1);
        let (z_control, m_control) = conditional(0);
        let weight = z_active * z_control;
        mass += weight;
        active += weight * m_active;
        control += weight * m_control;
        product += weight * m_active * m_control;
    }
    let (active, control, product) = (active / mass, control / mass, product / mass);
    (active, control, product, product - active * control)
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn estimated_shared_correlation_arm_rates_match_the_numerical_integral() {
    antecedent::evidence_unit!("capability", "design_based.aligned_arrival_posterior");
    let posterior = aligned_arrival_posterior(
        &spec_declared(None),
        &SKEWED,
        AlignedArms {
            active: 1,
            control: 0,
            coordinates: 3,
            with_arm_rates: true,
            with_contrast: true,
        },
        &ExecutionContext::for_tests(3),
    )
    .ok()
    .unwrap();
    let weights = posterior.weights.as_ref().expect("a correlated support carries masses");
    assert_eq!(posterior.draws.len(), weights.len() * 3);
    assert!(weights.iter().all(|&weight| weight > 0.0));
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    let (mut active, mut control, mut contrast, mut product) = (0.0, 0.0, 0.0, 0.0);
    for (row, &weight) in posterior.draws.chunks(3).zip(weights) {
        assert!((row[0] - row[1] - row[2]).abs() < 1e-15);
        active += weight * row[0];
        control += weight * row[1];
        contrast += weight * row[2];
        product += weight * row[0] * row[1];
    }
    let (want_active, want_control, want_product, want_cross) = shared_correlation_moments();
    assert!((active - want_active).abs() < 3e-3, "{active} {want_active}");
    assert!((control - want_control).abs() < 3e-3, "{control} {want_control}");
    assert!((contrast - (want_active - want_control)).abs() < 6e-3, "{contrast}");
    assert!((product - want_product).abs() < 3e-3, "{product} {want_product}");
    // The shared correlation couples the arms: the centered cross moment is small but positive
    // (about 1.4e-4), and independent arms would give zero.
    let cross = product - active * control;
    assert!(want_cross > 1.0e-4, "{want_cross}");
    assert!(cross > 5.0e-5, "{cross}");
    assert!((cross - want_cross).abs() < 8.0e-5, "{cross} {want_cross}");
}
