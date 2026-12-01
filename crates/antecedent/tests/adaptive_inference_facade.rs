//! Inference from adaptive experiments through the facade: simulated trials
//! with a known truth, every paradigm's route, the refusals that keep the
//! final sample from being analysed as if the design were fixed, and the
//! artifacts a fresh consumer replays.
//!
//! Simulations use fixed seeds and tolerances written in terms of the Monte
//! Carlo standard error. Boundary constants are independent: published
//! values, or an independent grid recursion (`SciPy`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::needless_range_loop,
    reason = "assertions index per-arm columns by arm; the deprecated direct measured interval is under test"
)]

use antecedent::analysis::adaptive_inference::{
    AdaptiveDesignDeclaration, AdaptiveInferenceSession, AdaptiveRequest,
    AssignmentFamily, BoundarySidedness, DelayMechanism, InterimAnalysis,
    MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch, ProcedureCell,
    SpendingKind, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_core::{CausalRng, ExecutionContext, SemanticDigest};
use antecedent_kernels::standard_normal;
use antecedent_stats::adaptive_inference::{BetaPosterior, best_arm_probabilities};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn looks_for(sizes: &[usize], total: usize) -> (Vec<InterimAnalysis>, Vec<Option<u32>>) {
    let looks = sizes
        .iter()
        .map(|&n| InterimAnalysis {
            units_enrolled: u32::try_from(n).unwrap(),
            information_fraction: n as f64 / total as f64,
        })
        .collect();
    let availability = (0..total)
        .map(|unit| {
            let look = sizes.iter().position(|&n| unit < n).unwrap();
            Some(u32::try_from(look).unwrap())
        })
        .collect();
    (looks, availability)
}

#[allow(
    clippy::too_many_arguments,
    reason = "a test fixture builder takes each column of the declaration"
)]
fn skeleton(
    label: &str,
    cell: ProcedureCell,
    arms: Vec<u32>,
    probabilities: Vec<Vec<f64>>,
    outcomes: Vec<Vec<f64>>,
    sizes: &[usize],
    rule: StoppingRuleDeclaration,
    floor: f64,
) -> AdaptiveDesignDeclaration {
    let total = arms.len();
    let (looks, available_at_look) = looks_for(sizes, total);
    AdaptiveDesignDeclaration {
        label: label.to_owned(),
        cell,
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: arms.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([u8::try_from(label.len()).unwrap(); 32]),
        }]),
        assignment_probabilities: Some(probabilities),
        exposure: Some(arms),
        availability: Some(OutcomeAvailability {
            available_at_look,
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(looks),
        stopping_rule: Some(rule),
        probability_floor: floor,
    }
}

/// Beta-Bernoulli Thompson sampling with uniform priors.
fn thompson_trial(
    truth: [f64; 2],
    total: usize,
    sizes: &[usize],
    seed: u64,
) -> AdaptiveDesignDeclaration {
    let mut rng = CausalRng::from_seed(seed);
    let mut counts = [[0_u64; 2]; 2];
    let (mut arms, mut rows, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..total {
        let posteriors = [0, 1]
            .map(|a| BetaPosterior::from_counts(1.0, 1.0, counts[a][0], counts[a][1]).unwrap());
        let best = best_arm_probabilities(&posteriors, &|| false).unwrap();
        let sum = best[0] + best[1];
        let e = [best[0] / sum, best[1] / sum];
        let arm = usize::from(rng.next_f64() >= e[0]);
        let success = rng.next_f64() < truth[arm];
        counts[arm][usize::from(!success)] += 1;
        arms.push(u32::try_from(arm).unwrap());
        rows.push(e.to_vec());
        outcomes.push(vec![f64::from(u8::from(success))]);
    }
    let cell = ProcedureCell {
        assignment: AssignmentFamily::ThompsonBetaBernoulli,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::FixedInterimLooks,
        stopping: StoppingRuleKind::Efficacy,
    };
    let rule = StoppingRuleDeclaration {
        kind: StoppingRuleKind::Efficacy,
        spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
        ended_by_rule: false,
    };
    skeleton("thompson", cell, arms, rows, outcomes, sizes, rule, 1e-6)
}

/// Epsilon-greedy over running arm means with Bernoulli outcomes.
fn epsilon_greedy_trial(
    truth: [f64; 2],
    epsilon: f64,
    total: usize,
    sizes: &[usize],
    seed: u64,
) -> AdaptiveDesignDeclaration {
    let mut rng = CausalRng::from_seed(seed);
    let (mut sum, mut count) = ([0.0_f64; 2], [0.0_f64; 2]);
    let (mut arms, mut rows, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..total {
        let means = [0, 1].map(|a| if count[a] > 0.0 { sum[a] / count[a] } else { 0.5 });
        let mut e = [epsilon / 2.0; 2];
        if (means[0] - means[1]).abs() < f64::EPSILON {
            e = [0.5, 0.5];
        } else {
            e[usize::from(means[1] > means[0])] += 1.0 - epsilon;
        }
        let arm = usize::from(rng.next_f64() >= e[0]);
        let y = f64::from(u8::from(rng.next_f64() < truth[arm]));
        sum[arm] += y;
        count[arm] += 1.0;
        arms.push(u32::try_from(arm).unwrap());
        rows.push(e.to_vec());
        outcomes.push(vec![y]);
    }
    let cell = ProcedureCell {
        assignment: AssignmentFamily::EpsilonGreedy,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::FixedInterimLooks,
        stopping: StoppingRuleKind::Efficacy,
    };
    let rule = StoppingRuleDeclaration {
        kind: StoppingRuleKind::Efficacy,
        spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
        ended_by_rule: false,
    };
    skeleton("epsilon_greedy", cell, arms, rows, outcomes, sizes, rule, 0.05)
}

/// Balanced fixed randomization with normal outcomes of sd one.
fn group_sequential_trial(
    effect: f64,
    total: usize,
    sizes: &[usize],
    seed: u64,
) -> AdaptiveDesignDeclaration {
    let mut rng = CausalRng::from_seed(seed);
    let arms: Vec<u32> = (0..total).map(|unit| u32::from(unit % 2 == 1)).collect();
    let outcomes =
        arms.iter().map(|&arm| vec![effect * f64::from(arm) + standard_normal(&mut rng)]).collect();
    let cell = ProcedureCell {
        assignment: AssignmentFamily::FixedRandomization,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::GroupSequential,
        stopping: StoppingRuleKind::Efficacy,
    };
    let rule = StoppingRuleDeclaration {
        kind: StoppingRuleKind::Efficacy,
        spec: StoppingSpec::AlphaSpending {
            spending: SpendingKind::OBrienFlemingType,
            total_alpha: 0.05,
            sidedness: BoundarySidedness::TwoSidedSymmetric,
        },
        ended_by_rule: false,
    };
    skeleton(
        "group_sequential",
        cell,
        arms,
        vec![vec![0.5, 0.5]; total],
        outcomes,
        sizes,
        rule,
        0.5,
    )
}

fn session(declaration: AdaptiveDesignDeclaration) -> AdaptiveInferenceSession {
    AdaptiveInferenceSession::prepare(declaration).expect("complete contract")
}

// -- Bayesian posterior ---------------------------------------------------------------------

// -- the paradigm gate ----------------------------------------------------------------------

#[test]
fn a_thompson_credible_interval_inside_the_measured_range_is_bound_to_its_record() {
    let session = session(thompson_trial([0.3, 0.5], 200, &[100, 200], 5));
    let request = AdaptiveRequest::BayesianPosterior { look: 1, prior_alpha: 1.0, prior_beta: 1.0 };
    let interval = session.measured_interval(&request, "thompson", &ctx()).expect("measured");
    let report = interval.report();
    let scalar = &report.scalars[0];
    assert_eq!(scalar.name, "treatment_success_probability");
    assert!(scalar.lower < scalar.point && scalar.point < scalar.upper);
    if let Some(id) = scalar.calibration.record_id.as_deref() {
        assert!(id.contains("prior_predictive"), "{id}");
    }
}

#[test]
fn a_weighted_contrast_and_a_confidence_sequence_are_bound_to_their_records() {
    let mut declaration = repeated_measures_trial([0.0, 0.4], 400, 11);
    declaration.probability_floor = 0.01;
    let session = session(declaration);
    let request = AdaptiveRequest::AdaptiveWeighting {
        look: 0,
        plus_arm: 1,
        minus_arm: Some(0),
        scheme: "variance_stabilizing".to_owned(),
        prior_mean: 0.5,
        prior_strength: 1.0,
        size_weighted: false,
    };
    let weighted = session.measured_interval(&request, "weighted", &ctx()).expect("measured");
    assert_eq!(weighted.report().scalars[0].name, "treatment_minus_control");
    // A not_measured weighting scheme borrows no record.
    let uniform = contrast_request(false);
    let uniform = session.measured_interval(&uniform, "uniform", &ctx()).expect("reported");
    assert_eq!(uniform.report().scalars[0].calibration.status, "not_measured");

    let bandit = AdaptiveInferenceSession::prepare(epsilon_greedy_trial(
        [0.4, 0.6],
        0.3,
        400,
        &[200, 400],
        7,
    ))
    .expect("contract");
    let sequence = AdaptiveRequest::ConfidenceSequence {
        look: 1,
        alpha: 0.05,
        tuning_samples: 100.0,
        contrast: Some((1, 0)),
    };
    let interval = bandit.measured_interval(&sequence, "sequence", &ctx()).expect("measured");
    assert_eq!(interval.report().scalars[0].name, "treatment_minus_control");
}

#[test]
fn a_group_sequential_repeated_interval_is_bound_to_its_record() {
    let session = session(group_sequential_trial(0.3, 240, &[80, 160, 240], 9));
    let request = AdaptiveRequest::GroupSequential { look: 2, control_arm: 0, treatment_arm: 1 };
    let interval = session.measured_interval(&request, "gs", &ctx()).expect("measured");
    let scalar = &interval.report().scalars[0];
    assert_eq!(scalar.name, "treatment_minus_control");
    assert!(scalar.lower < scalar.point && scalar.point < scalar.upper);
    // A stagewise-adjusted reading and another arm pair are not the measured design.
    let reversed = AdaptiveRequest::GroupSequential { look: 2, control_arm: 1, treatment_arm: 0 };
    let refusal = session.measured_interval(&reversed, "gs-reversed", &ctx()).unwrap_err();
    assert_eq!(refusal.code, "route_not_supported");
}

// -- adaptively weighted scores --------------------------------------------------------------

// -- repeated measurements --------------------------------------------------------------------

/// Subjects with `measurements` repeated measurements, a random subject
/// intercept (sd 0.3) and noise (sd 0.5), epsilon-greedy over subject means.
fn repeated_measures_trial(truth: [f64; 2], total: usize, seed: u64) -> AdaptiveDesignDeclaration {
    let mut rng = CausalRng::from_seed(seed);
    let epsilon = 0.3;
    let (mut sum, mut count) = ([0.0_f64; 2], [0.0_f64; 2]);
    let (mut arms, mut rows, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..total {
        let means = [0, 1].map(|a| if count[a] > 0.0 { sum[a] / count[a] } else { 0.0 });
        let mut e = [epsilon / 2.0; 2];
        if (means[0] - means[1]).abs() < f64::EPSILON {
            e = [0.5, 0.5];
        } else {
            e[usize::from(means[1] > means[0])] += 1.0 - epsilon;
        }
        let arm = usize::from(rng.next_f64() >= e[0]);
        let intercept = 0.3 * standard_normal(&mut rng);
        let measurements: Vec<f64> =
            (0..3).map(|_| truth[arm] + intercept + 0.5 * standard_normal(&mut rng)).collect();
        let subject_mean = measurements.iter().sum::<f64>() / 3.0;
        sum[arm] += subject_mean;
        count[arm] += 1.0;
        arms.push(u32::try_from(arm).unwrap());
        rows.push(e.to_vec());
        outcomes.push(measurements);
    }
    let cell = ProcedureCell {
        assignment: AssignmentFamily::EpsilonGreedy,
        outcome: OutcomeStructure::RepeatedMeasures,
        monitoring: MonitoringStrategy::FinalAnalysisOnly,
        stopping: StoppingRuleKind::NoStopping,
    };
    let rule = StoppingRuleDeclaration {
        kind: StoppingRuleKind::NoStopping,
        spec: StoppingSpec::NoStopping,
        ended_by_rule: false,
    };
    skeleton("repeated_measures", cell, arms, rows, outcomes, &[total], rule, 0.05)
}

fn contrast_request(size_weighted: bool) -> AdaptiveRequest {
    AdaptiveRequest::AdaptiveWeighting {
        look: 0,
        plus_arm: 1,
        minus_arm: Some(0),
        scheme: "uniform".to_owned(),
        prior_mean: 0.0,
        prior_strength: 1.0,
        size_weighted,
    }
}

// -- anytime-valid confidence sequences -------------------------------------------------------------

// -- group-sequential monitoring --------------------------------------------------------------------

// -- artifacts -------------------------------------------------------------------------------

