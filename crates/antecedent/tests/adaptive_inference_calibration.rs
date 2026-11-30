//! Point records for the adaptive-inference routes whose fixtures already pin a value.
//!
//! Each row calls the published function on the fixture from
//! `adaptive_inference_oracle.rs` or `adaptive_inference.rs` and scores the
//! components that test already pins. The tolerance is the one that test uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::AdaptiveInferenceSession;
use antecedent_contract::adaptive_design::{
    AdaptiveDesignDeclaration, AssignmentFamily, BoundarySidedness, DelayMechanism,
    InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch,
    ProcedureCell, SpendingKind, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::adaptive_inference_result_artifact::AdaptiveResultSpec;
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const TEST: &str = "adaptive_point_matches_the_fixture";

fn score_components(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[f64],
    tolerance: f64,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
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
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(n_sim(), |_| compute()) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, want)| (got - want).abs() <= tolerance);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("every_component_within_the_fixture_tolerance");
}

fn analyse(declaration: AdaptiveDesignDeclaration, request: &AdaptiveResultSpec) -> Vec<f64> {
    AdaptiveInferenceSession::prepare(declaration)
        .unwrap()
        .analyse(request, &ctx())
        .unwrap()
        .result
        .values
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
    let variance = 7.0 / (64.0 * 9.0);
    let best_b = 0.999_708_624_708_624_8;
    let posterior =
        AdaptiveResultSpec::BayesianPosterior { look: 1, prior_alpha: 1.0, prior_beta: 1.0 };
    score_components(
        "bayesian",
        "adaptive_inference.bayesian_posterior",
        "adaptive_inference.bayesian_posterior.point.1",
        "six_failures_then_six_successes",
        "BayesianPosterior",
        12,
        || analyse(thompson(), &posterior),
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

    let stopping =
        AdaptiveResultSpec::PosteriorStopping { look: 1, prior_alpha: 1.0, prior_beta: 1.0 };
    score_components(
        "stopping",
        "adaptive_inference.decision_theoretic_stopping",
        "adaptive_inference.decision_theoretic_stopping.point.1",
        "six_failures_then_six_successes",
        "ExpectedLossStop",
        12,
        || analyse(decision_thompson(), &stopping),
        &[1.0, best_b, 1.942_501_942_501_718_5e-5, 1.0],
        1e-9,
    );

    let weighting = AdaptiveResultSpec::AdaptiveWeighting {
        look: 1,
        plus_arm: 1,
        minus_arm: Some(0),
        scheme: "uniform".to_owned(),
        prior_mean: 0.5,
        prior_strength: 1.0,
        size_weighted: false,
    };
    score_components(
        "weighting",
        "adaptive_inference.adaptive_weighting",
        "adaptive_inference.adaptive_weighting.point.1",
        "hand_scores_four_units",
        "AdaptiveWeight",
        4,
        || {
            let values = analyse(weighted(), &weighting);
            values[..3].to_vec()
        },
        &[0.455_357_142_857_142_85, 0.894_351_881_377_551, 4.0],
        1e-14,
    );

    let sequence = AdaptiveResultSpec::ConfidenceSequence {
        look: 1,
        alpha: 0.05,
        tuning_samples: 100.0,
        contrast: None,
    };
    score_components(
        "sequence",
        "adaptive_inference.anytime_valid_sequence",
        "adaptive_inference.anytime_valid_sequence.point.1",
        "one_hundred_fifty_then_fifty",
        "AnytimeSequence",
        200,
        || {
            let values = analyse(sequence_trial(), &sequence);
            vec![values[2], values[1], values[3]]
        },
        &[0.861_478_488_644_240_8, 0.75, 0.865_299_150_331_128_5],
        1e-12,
    );

    let boundaries =
        AdaptiveResultSpec::GroupSequential { look: 2, control_arm: 0, treatment_arm: 1 };
    score_components(
        "boundaries",
        "adaptive_inference.group_sequential",
        "adaptive_inference.group_sequential.point.1",
        "three_equal_looks_alpha_0_025",
        "GroupSequential",
        3,
        || {
            let values = analyse(group_trial(), &boundaries);
            vec![values[1], values[4], values[7]]
        },
        &[3.7103, 2.5114, 1.9930],
        2e-4,
    );
}

fn thompson() -> AdaptiveDesignDeclaration {
    let assigned_arm: Vec<u32> = (0..12).map(|unit| unit % 2).collect();
    AdaptiveDesignDeclaration {
        label: "thompson_trial".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::ThompsonBetaBernoulli,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::FixedInterimLooks,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["a".to_owned(), "b".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([3; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; 12]),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: (0..12).map(|unit| Some(u32::from(unit >= 6))).collect(),
            delay: DelayMechanism::Immediate,
        }),
        outcomes: (0..12).map(|unit| vec![f64::from(unit % 2)]).collect(),
        interim_analyses: Some(vec![
            InterimAnalysis { units_enrolled: 6, information_fraction: 0.5 },
            InterimAnalysis { units_enrolled: 12, information_fraction: 1.0 },
        ]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    }
}

fn decision_thompson() -> AdaptiveDesignDeclaration {
    let mut declaration = thompson();
    declaration.cell.stopping = StoppingRuleKind::DecisionTheoretic;
    declaration.stopping_rule = Some(StoppingRuleDeclaration {
        kind: StoppingRuleKind::DecisionTheoretic,
        spec: StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.05 },
        ended_by_rule: false,
    });
    declaration
}

fn weighted() -> AdaptiveDesignDeclaration {
    let assigned_arm = vec![0, 1, 1, 0];
    AdaptiveDesignDeclaration {
        label: "epsilon_greedy_trial".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::EpsilonGreedy,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::FixedInterimLooks,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["a".to_owned(), "b".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([4; 32]),
        }]),
        assignment_probabilities: Some(vec![
            vec![0.5, 0.5],
            vec![0.5, 0.5],
            vec![0.3, 0.7],
            vec![0.2, 0.8],
        ]),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: vec![Some(0), Some(0), Some(1), Some(1)],
            delay: DelayMechanism::Immediate,
        }),
        outcomes: vec![vec![1.0], vec![0.0], vec![1.0], vec![0.0]],
        interim_analyses: Some(vec![
            InterimAnalysis { units_enrolled: 2, information_fraction: 0.5 },
            InterimAnalysis { units_enrolled: 4, information_fraction: 1.0 },
        ]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    }
}

/// Two hundred outcomes on arm 0, one hundred fifty ones then fifty zeros, and one outcome on
/// arm 1 so the contract has two arms. The scored sequence is arm 0.
fn sequence_trial() -> AdaptiveDesignDeclaration {
    let mut assigned_arm = vec![0; 200];
    assigned_arm.push(1);
    let mut outcomes = vec![vec![1.0]; 150];
    outcomes.extend(vec![vec![0.0]; 50]);
    outcomes.push(vec![0.0]);
    AdaptiveDesignDeclaration {
        label: "sequence_trial".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::ThompsonBetaBernoulli,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::FixedInterimLooks,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["a".to_owned(), "b".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([5; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; 201]),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: (0..201).map(|unit| Some(u32::from(unit >= 100))).collect(),
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(vec![
            InterimAnalysis { units_enrolled: 100, information_fraction: 0.5 },
            InterimAnalysis { units_enrolled: 201, information_fraction: 1.0 },
        ]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    }
}

/// Three equal looks, alpha 0.025, one-sided O'Brien-Fleming. Four units at each look, two per arm.
fn group_trial() -> AdaptiveDesignDeclaration {
    let assigned_arm: Vec<u32> = (0..12).map(|unit| unit % 2).collect();
    AdaptiveDesignDeclaration {
        label: "group_trial".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::FixedRandomization,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::GroupSequential,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["a".to_owned(), "b".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([6; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; 12]),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: (0..12).map(|unit| Some(u32::try_from(unit / 4).unwrap())).collect(),
            delay: DelayMechanism::Immediate,
        }),
        outcomes: (0..12).map(|unit| vec![f64::from((unit / 2) % 2)]).collect(),
        interim_analyses: Some(vec![
            InterimAnalysis { units_enrolled: 4, information_fraction: 1.0 / 3.0 },
            InterimAnalysis { units_enrolled: 8, information_fraction: 2.0 / 3.0 },
            InterimAnalysis { units_enrolled: 12, information_fraction: 1.0 },
        ]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::AlphaSpending {
                spending: SpendingKind::OBrienFlemingType,
                total_alpha: 0.025,
                sidedness: BoundarySidedness::OneSidedUpper,
            },
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    }
}
