//! Point records for the adaptive-inference routes whose fixtures already pin a value.
//!
//! Each row calls the published function on the fixture from
//! `adaptive_inference_oracle.rs` or `adaptive_inference.rs` and scores the
//! components that test already pins. The tolerance is the one that test uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::AdaptiveInferenceSession;
use antecedent_contract::adaptive_design::{
    AdaptiveDesignDeclaration, AssignmentFamily, BoundarySidedness, DelayMechanism,
    InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch,
    ProcedureCell, SpendingKind, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::adaptive_inference_result_artifact::AdaptiveResultSpec;
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const TEST: &str = "adaptive_point_matches_the_fixture";

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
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
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, want)| (got - want).abs() <= tolerance);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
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

#[doc = "antecedent-measurement-group 1987 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_bayesian_posterior adaptive_inference.bayesian_posterior.point.1 cov.bayesian_posterior.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.bayesian"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_stopping adaptive_inference.decision_theoretic_stopping.point.1 cov.expected_loss_stop.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.stopping"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_weighting adaptive_inference.adaptive_weighting.point.1 cov.adaptive_weight.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.weighting"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_confidence_sequence adaptive_inference.anytime_valid_sequence.point.1 cov.anytime_sequence.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.sequence"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_group_sequential adaptive_inference.group_sequential.point.1 cov.group_sequential.not_applicable.frequentist.none.l95.adaptive_point_matches_the_fixture.v2_validation_not_applicable.boundaries"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn adaptive_point_matches_the_fixture() {
    let variance = 7.0 / (64.0 * 9.0);
    let best_b = 0.999_708_624_708_624_8;
    let posterior =
        AdaptiveResultSpec::BayesianPosterior { look: 1, prior_alpha: 1.0, prior_beta: 1.0 };
    score_components(
        "bayesian",
        "propagation_chain.adaptive_live_bayesian_posterior",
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
        "propagation_chain.adaptive_live_stopping",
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
        "propagation_chain.adaptive_live_weighting",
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
        "propagation_chain.adaptive_live_confidence_sequence",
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
        "propagation_chain.adaptive_live_group_sequential",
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

// -- group-sequential repeated confidence intervals -------------------------------------------

/// The planned three-look schedule of the repeated-interval design.
const GROUP_FRACTIONS: [f64; 3] = [1.0 / 3.0, 2.0 / 3.0, 1.0];

/// A fixed 1:1 randomized two-arm trial with normal outcomes, truncated at `look`: the units
/// enrolled by that look, the looks performed so far on the planned three-look schedule, and the
/// two-sided O'Brien-Fleming alpha-spending rule, `ended_by_rule` when it stopped the trial.
fn repeated_interval_trial(
    outcomes: &[f64],
    sizes: &[usize; 3],
    look: usize,
    ended_by_rule: bool,
) -> AdaptiveDesignDeclaration {
    let enrolled = sizes[look];
    let assigned_arm: Vec<u32> = (0..enrolled).map(|unit| u32::from(unit % 2 == 1)).collect();
    AdaptiveDesignDeclaration {
        label: "group_sequential_repeated_interval".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::FixedRandomization,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::GroupSequential,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([7; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; enrolled]),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: (0..enrolled)
                .map(|unit| {
                    let at = sizes.iter().position(|&size| unit < size).unwrap_or(look);
                    Some(u32::try_from(at).unwrap())
                })
                .collect(),
            delay: DelayMechanism::Immediate,
        }),
        outcomes: outcomes[..enrolled].iter().map(|&value| vec![value]).collect(),
        interim_analyses: Some(
            sizes[..=look]
                .iter()
                .zip(GROUP_FRACTIONS)
                .map(|(&size, information_fraction)| InterimAnalysis {
                    units_enrolled: u32::try_from(size).unwrap(),
                    information_fraction,
                })
                .collect(),
        ),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::AlphaSpending {
                spending: SpendingKind::OBrienFlemingType,
                total_alpha: 0.05,
                sidedness: BoundarySidedness::TwoSidedSymmetric,
            },
            ended_by_rule,
        }),
        probability_floor: 0.5,
    }
}

/// The published repeated interval of the trial truncated at `look`, with its basis.
fn published_repeated_interval(
    outcomes: &[f64],
    sizes: &[usize; 3],
    look: usize,
    ended_by_rule: bool,
) -> Option<((f64, f64), antecedent_io_core::calibration::CalibrationBasisWire)> {
    let session = AdaptiveInferenceSession::prepare(repeated_interval_trial(
        outcomes,
        sizes,
        look,
        ended_by_rule,
    ))
    .ok()?;
    let request = AdaptiveResultSpec::GroupSequential {
        look: u32::try_from(look).ok()?,
        control_arm: 0,
        treatment_arm: 1,
    };
    let run = antecedent::Study::compile_adaptive_interval(&session, request, "group_sequential")
        .ok()?
        .execute(&ctx())
        .ok()?;
    let scalar = run.measured.report().scalars.first()?;
    Some(((scalar.lower, scalar.upper), scalar.calibration.basis.clone()?))
}

/// The repeated interval the route publishes at the look the rule stopped at (the last look
/// when no boundary was crossed). The interval excludes zero exactly when the look's statistic
/// crosses its boundary, so the first excluding look is the stopping look; the trial is then
/// declared as stopped there by the rule and read again. A one-look trial that was not stopped
/// is not a valid group-sequential declaration, so the first look is read as stopped there.
fn group_sequential_repeated_interval(
    effect: f64,
    n: usize,
    seed: u64,
) -> Option<((f64, f64), antecedent_io_core::calibration::CalibrationBasisWire)> {
    let mut normal = common::measurement::gaussian(seed);
    let outcomes: Vec<f64> =
        (0..n).map(|unit| if unit % 2 == 0 { normal() } else { effect + normal() }).collect();
    let sizes = [n / 3, 2 * n / 3, n];
    for look in 0..sizes.len() {
        let first = look == 0;
        let read = published_repeated_interval(&outcomes, &sizes, look, first)?;
        let ((lower, upper), _) = read;
        let crossed = lower >= 0.0 || upper <= 0.0;
        if look + 1 == sizes.len() || (first && crossed) {
            return Some(read);
        }
        if crossed {
            return published_repeated_interval(&outcomes, &sizes, look, true);
        }
    }
    None
}

fn repeated_interval_design(test: &'static str, dgp: &'static str, effect: f64) {
    let unit = "propagation_chain.adaptive_live_group_sequential";
    let n = common::measurement::grid_n(240);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "repeated_confidence_interval" },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("adaptive_inference.group_sequential.repeated_interval");
    let results = common::measurement::map_replicates(common::measurement::n_sim(), |replicate| {
        group_sequential_repeated_interval(
            effect,
            n,
            common::measurement::grid_seed(0x7f_0000 + replicate),
        )
    });
    for result in results {
        let Some((interval, basis)) = result else {
            tally.skip();
            continue;
        };
        let key = basis.key;
        tally.bind_validation(
            &Construction {
                query: key.query,
                graph_class: key.graph_class,
                structure: key.structure,
                modality: key.modality,
                inference: key.inference,
                estimator: key.estimator,
                interval_method: key.interval_method,
                se_kind: key.se_kind,
                dependence: key.dependence,
                posterior: key.posterior,
                functional: key.functional,
                identification: key.identification,
                reported_level: key.level,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: basis.scope.row_count,
                replicates_ok: basis.scope.replicates_ok,
                posterior_draws: basis.scope.posterior_draws,
                unidentified_mass: basis.scope.unidentified_mass,
            },
            if key.validation.is_empty() { "unknown" } else { &key.validation },
        );
        tally.record(Some(interval), effect);
    }
    tally.assert_one_sided(
        common::measurement::CoverageSide::Upper,
        "the true effect covered by the repeated confidence interval read at the stopping look",
    );
}

#[doc = "antecedent-measurement-group 54 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_group_sequential adaptive_inference.group_sequential.repeated_interval cov.adaptive_experiment_contrast.not_applicable.frequentist.repeated_confidence_interval.l95.group_sequential_repeated_interval_null_effect_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn group_sequential_repeated_interval_null_effect_l95() {
    repeated_interval_design(
        "group_sequential_repeated_interval_null_effect_l95",
        "fixed_randomization_three_looks_obrien_fleming_two_sided_effect_0.0",
        0.0,
    );
}

#[doc = "antecedent-measurement-group 55 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_group_sequential adaptive_inference.group_sequential.repeated_interval cov.adaptive_experiment_contrast.not_applicable.frequentist.repeated_confidence_interval.l95.group_sequential_repeated_interval_moderate_effect_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn group_sequential_repeated_interval_moderate_effect_l95() {
    repeated_interval_design(
        "group_sequential_repeated_interval_moderate_effect_l95",
        "fixed_randomization_three_looks_obrien_fleming_two_sided_effect_0.3",
        0.3,
    );
}

#[doc = "antecedent-measurement-group 56 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_group_sequential adaptive_inference.group_sequential.repeated_interval cov.adaptive_experiment_contrast.not_applicable.frequentist.repeated_confidence_interval.l95.group_sequential_repeated_interval_large_effect_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn group_sequential_repeated_interval_large_effect_l95() {
    repeated_interval_design(
        "group_sequential_repeated_interval_large_effect_l95",
        "fixed_randomization_three_looks_obrien_fleming_two_sided_effect_0.8",
        0.8,
    );
}
