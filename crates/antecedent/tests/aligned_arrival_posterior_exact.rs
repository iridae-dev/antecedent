//! The aligned arm-rate posterior of an adaptive trial, against closed-form Beta moments.
//!
//! Two arms, two binary responses per participant and independent responses. The control arm
//! has four participants with 0, 1, 1 and 2 successes: 4 successes and 4 failures, so the
//! uniform-prior posterior is Beta(5, 5) with mean 1/2. The active arm has 2, 2, 1 and 2
//! successes: 7 successes and 1 failure, so the posterior is Beta(8, 2) with mean 4/5. The
//! arms are independent, so the mean of their product is 2/5 and the contrast has mean 3/10.
//! The finite support is a 32 by 32 midpoint quantile grid.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::adaptive_arrival_adapter::{AlignedArms, aligned_arrival_posterior};
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, BetaPrior, BorrowingPlan, DecisionRules, ParticipantDeclaration,
    ParticipantSpec,
};

fn spec() -> ParticipantSpec {
    ParticipantSpec::new(ParticipantDeclaration {
        arms: 2,
        responses: Some(2),
        correlation: Some(0.0),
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
