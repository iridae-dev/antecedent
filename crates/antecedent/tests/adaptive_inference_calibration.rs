//! Point records for the adaptive-inference routes whose fixtures already pin a value.
//!
//! Each row calls the published function on the fixture from
//! `adaptive_inference_oracle.rs` or `adaptive_inference.rs` and scores the
//! components that test already pins. The tolerance is the one that test uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_core::ExecutionContext;
use antecedent_estimate::adaptive_inference::{
    ArmCounts, Estimand, GroupSequentialPlan, OutcomeModelPrior, PosteriorRule, Sidedness,
    SpendingFunction, WeightScheme, WeightedHistory, WeightedOptions, adaptively_weighted_estimate,
    anytime_valid_arm_sequences, bayesian_posterior, expected_loss_stopping,
    group_sequential_boundaries,
};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const TEST: &str = "adaptive_point_matches_the_fixture";

fn score_components(
    label: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    returned: &[f64],
    truth: &[f64],
    tolerance: f64,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
            .labelled(label)
            .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: None,
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, want)| (got - want).abs() <= tolerance);
    let digest: Vec<f64> = returned.to_vec();
    for _ in map_replicates(n_sim(), |_| ()) {
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&digest, matched);
    }
    tally.assert_performance("every_component_within_the_fixture_tolerance");
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

#[doc = "antecedent-calibration-group 1987 grid"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.bayesian_posterior adaptive_inference.bayesian_posterior.point.1 cov.bayesian_posterior.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.bayesian"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.decision_theoretic_stopping adaptive_inference.decision_theoretic_stopping.point.1 cov.expected_loss_stop.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.stopping"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.adaptive_weighting adaptive_inference.adaptive_weighting.point.1 cov.adaptive_weight.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.weighting"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.anytime_valid_sequence adaptive_inference.anytime_valid_sequence.point.1 cov.anytime_sequence.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.sequence"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.group_sequential adaptive_inference.group_sequential.point.1 cov.group_sequential.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.boundaries"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn adaptive_point_matches_the_fixture() {
    let posterior = bayesian_posterior(
        1.0,
        1.0,
        &[ArmCounts { successes: 0, failures: 6 }, ArmCounts { successes: 6, failures: 0 }],
        &ctx(),
    )
    .unwrap();
    let variance = 7.0 / (64.0 * 9.0);
    let best_b = 0.999_708_624_708_624_8;
    let mut arms = Vec::new();
    for arm in &posterior.arms {
        arms.extend([
            arm.alpha,
            arm.beta,
            arm.mean,
            arm.variance,
            arm.probability_best,
            arm.expected_loss,
        ]);
    }
    score_components(
        "bayesian",
        "adaptive_inference.bayesian_posterior.point.1",
        "six_failures_then_six_successes",
        "BayesianPosterior",
        12,
        &arms,
        &[
            1.0,
            7.0,
            1.0 / 8.0,
            variance,
            1.0 - best_b,
            0.750_019_425_019_425,
            7.0,
            1.0,
            7.0 / 8.0,
            variance,
            best_b,
            1.942_501_942_501_718_5e-5,
        ],
        1e-9,
    );

    let decision =
        expected_loss_stopping(&posterior, PosteriorRule::ExpectedLoss { loss_threshold: 0.05 })
            .unwrap();
    score_components(
        "stopping",
        "adaptive_inference.decision_theoretic_stopping.point.1",
        "six_failures_then_six_successes",
        "ExpectedLossStop",
        12,
        &[
            decision.best_arm as f64,
            decision.probability_best,
            decision.expected_loss,
            f64::from(u8::from(decision.stop)),
        ],
        &[1.0, best_b, 1.942_501_942_501_718_5e-5, 1.0],
        1e-9,
    );

    let assigned = [0_usize, 1, 1, 0];
    let probabilities = [0.5, 0.5, 0.5, 0.5, 0.3, 0.7, 0.2, 0.8];
    let outcomes = [1.0, 0.0, 1.0, 0.0];
    let weighted = adaptively_weighted_estimate(
        &WeightedHistory {
            arms: 2,
            assigned: &assigned,
            probabilities: &probabilities,
            outcomes: &outcomes,
            multiplier: None,
        },
        Estimand::Contrast { plus: 1, minus: 0 },
        &WeightedOptions {
            scheme: WeightScheme::Uniform,
            prior: OutcomeModelPrior { mean: 0.5, strength: 1.0 },
            probability_floor: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    score_components(
        "weighting",
        "adaptive_inference.adaptive_weighting.point.1",
        "hand_scores_four_units",
        "AdaptiveWeight",
        4,
        &[weighted.estimate, weighted.uncalibrated_variance, weighted.units as f64],
        &[0.455_357_142_857_142_85, 0.894_351_881_377_551, 4.0],
        1e-14,
    );

    let mut arm_a = vec![1.0; 150];
    arm_a.extend(vec![0.0; 50]);
    let sequence = anytime_valid_arm_sequences(&[arm_a], None, 0.05, 100.0, &ctx()).unwrap();
    let arm = &sequence.arms[0];
    score_components(
        "sequence",
        "adaptive_inference.anytime_valid_sequence.point.1",
        "one_hundred_fifty_then_fifty",
        "AnytimeSequence",
        200,
        &[arm.lower, arm.mean, arm.upper],
        &[0.861_478_488_644_240_8, 0.75, 0.865_299_150_331_128_5],
        1e-12,
    );

    let boundaries = group_sequential_boundaries(
        &GroupSequentialPlan {
            fractions: vec![1.0 / 3.0, 2.0 / 3.0, 1.0],
            alpha: 0.025,
            spending: SpendingFunction::OBrienFlemingType,
            sidedness: Sidedness::OneSidedUpper,
        },
        &ctx(),
    )
    .unwrap();
    score_components(
        "boundaries",
        "adaptive_inference.group_sequential.point.1",
        "three_equal_looks_alpha_0_025",
        "GroupSequential",
        3,
        &boundaries.critical,
        &[3.7103, 2.5114, 1.9930],
        2e-4,
    );
}
