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
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::adaptive_arrival_adapter::{AlignedArms, aligned_arrival_posterior};
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, BetaPrior, BorrowingPlan, DecisionRules, ParticipantDeclaration,
    ParticipantSpec,
};

fn spec_with(correlation: f64) -> ParticipantSpec {
    ParticipantSpec::new(ParticipantDeclaration {
        arms: 2,
        responses: Some(2),
        correlation: Some(correlation),
        correlation_prior: None,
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
