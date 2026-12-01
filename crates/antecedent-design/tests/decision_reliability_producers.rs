//! The producer connection: cohort-decision and sequential-evaluation outputs reach the
//! reliability carrier only as per-draw utilities from a declared joint law, and refuse
//! with a typed reason otherwise.
//!
//! Oracle. The cohort contrast draws are `x = (2.0, 2.4, 2.2, 2.3)` with mean `2.225`;
//! the utility of `treat` is `4 x - 1.5`, so its draws are `(6.5, 8.1, 7.3, 7.7)` with
//! mean `7.4` and sample variance `16 * 0.0875 / 3`, standard error `0.34157`; `wait` is
//! identically zero.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_design::decision_reliability::{
    JointLawStanding, ProducerOutput, RankingRequest, RolloutNoise, RolloutUtilityDraws,
    StreamPurpose, reach_carrier,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn rollout_input(noise: RolloutNoise) -> RolloutUtilityDraws {
    RolloutUtilityDraws {
        model_identity: "model-1".into(),
        stream_scheme: "seed_rollout_time_role".into(),
        seed: 9,
        utility_unit: "qaly".into(),
        purpose: StreamPurpose::Selection,
        replicate: 0,
        noise,
        policies: vec![
            ("keep".into(), vec![3.0, 1.0, 2.0, 2.0]),
            ("switch".into(), vec![1.0, 1.0, 2.0, 0.0]),
        ],
        reported_means: vec![("keep".into(), 2.0), ("switch".into(), 1.0)],
        max_standard_errors: 4.0,
    }
}

// ---- point-only outputs refuse with a typed reason ---------------------------------

// ---- cohort decision ----------------------------------------------------------------

// ---- sequential rollouts and off-policy returns ------------------------------------

#[test]
fn structurally_shared_rollout_noise_supports_ranking_to_the_carrier() {
    let carrier =
        reach_carrier(ProducerOutput::Rollout(rollout_input(RolloutNoise::StructuralExogenous)))
            .unwrap();
    assert_eq!(carrier.joint_law(), JointLawStanding::OneSharedLaw);
    let ranking = carrier.rank(&RankingRequest::default(), &ctx()).unwrap();
    // keep = (3, 1, 2, 2), switch = (1, 1, 2, 0): keep is strictly better in draws 0 and
    // 3, tied in 1 and 2; best probability (1 + 0.5 + 0.5 + 1) / 4 = 0.75.
    let keep = ranking.statements.iter().find(|s| s.id == "keep").unwrap();
    assert!((keep.probability_best.value - 0.75).abs() < 1e-12);
}

