//! Adaptive-inference publishers through the facade, against the independent truths their
//! lower-crate kernel checks use.
//!
//! Each test builds a declaration or procedure, calls the public route a user reaches
//! (`AdaptiveInferenceSession::analyse`, `AdaptiveProcedure`, `RepeatedMeasuresProcedure`,
//! `ParticipantProcedure`) and compares the published numbers with an oracle written here:
//! the Beta-Bernoulli conjugate update and the integer-shape superiority sum, hand-integrated
//! expected losses, the exact-fraction augmented-inverse-probability scores of
//! `antecedent-stats/tests/adaptive_inference_oracle.rs`, the closed-form mixture-Hoeffding
//! radius and its running intersection, the Lan-DeMets spending closed form with the published
//! and grid-recursion boundaries, enumerated procedure trees, the binomial exclusion sum, the
//! UCB1 inversion oracle of `adaptive_inversion_oracle.rs`, and the autoregressive closed forms
//! of `adaptive_repeated_measures_oracle.rs`.
//!
//! The routes hand back plain numbers, not a result carrying its unit, so every test declares
//! the one unit it executes and asserts about.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "oracles index per-arm arrays by arm and count small enumerated histories"
)]

use std::collections::BTreeMap;

use antecedent::analysis::adaptive_inference::{
    AdaptiveDesignDeclaration, AdaptiveInferenceSession, AdaptiveRequest, AssignmentFamily,
    BoundarySidedness, DelayMechanism, InterimAnalysis, MonitoringStrategy, OutcomeAvailability,
    OutcomeStructure, PolicyEpoch, ProcedureCell, SpendingKind, StoppingRuleDeclaration,
    StoppingRuleKind, StoppingSpec,
};
use antecedent::analysis::adaptive_participant_procedure::ParticipantProcedure;
use antecedent::analysis::adaptive_procedure_declaration::AdaptiveProcedure;
use antecedent::analysis::adaptive_procedure_report::{
    ProcedureReportBody, ProcedureReportRequest, RepeatedMeasuresProcedure,
    RepeatedMeasuresReportBody, RepeatedMeasuresReportRequest,
};
use antecedent_core::{CausalRng, ExecutionContext, SemanticDigest};
use antecedent_kernels::standard_normal;
use antecedent_stats::adaptive_inference::{
    AnalysisEstimator, AnytimeSettings, AssignmentRule, BetaPrior, BorrowingPlan, DecisionRules,
    Estimand, ExposureModel, FinalAnalysis, FinalSelection, InversionGrid, ObservedTerminal,
    OutcomeModelPrior, OutcomeObservation, ParticipantDeclaration, ProcedureDeclaration,
    RepeatedMeasuresDeclaration, Sidedness, SimulationRequest, StoppingRule, UnitAssignment,
    UnitSummary, WeightScheme, WithinUnitCorrelation,
};
use antecedent_stats::ln_gamma;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

/// `P(theta_b > theta_a)` for integer Beta shapes (Evan Miller's finite sum).
fn miller_b_exceeds_a(a: (u32, u32), b: (u32, u32)) -> f64 {
    let ln_b = |x: f64, y: f64| ln_gamma(x) + ln_gamma(y) - ln_gamma(x + y);
    let (aa, ba) = (f64::from(a.0), f64::from(a.1));
    let bb = f64::from(b.1);
    (0..b.0)
        .map(|i| {
            let i = f64::from(i);
            (ln_b(aa + i, ba + bb) - ln_b(1.0 + i, bb) - ln_b(aa, ba)).exp() / (bb + i)
        })
        .sum()
}

// -- retained adaptive declarations ------------------------------------------------------------

/// Looks at the cumulative `sizes`, each outcome available at the look that enrolled its unit.
fn looks_for(sizes: &[usize], total: usize) -> (Vec<InterimAnalysis>, Vec<Option<u32>>) {
    let looks = sizes
        .iter()
        .map(|&n| InterimAnalysis {
            units_enrolled: u32::try_from(n).unwrap(),
            information_fraction: n as f64 / total as f64,
        })
        .collect();
    let availability = (0..total)
        .map(|unit| Some(u32::try_from(sizes.iter().position(|&n| unit < n).unwrap()).unwrap()))
        .collect();
    (looks, availability)
}

#[allow(
    clippy::too_many_arguments,
    reason = "a fixture builder takes each column of the declaration"
)]
fn session_of(
    label: &str,
    cell: ProcedureCell,
    arms: Vec<u32>,
    probabilities: Vec<Vec<f64>>,
    outcomes: Vec<Vec<f64>>,
    sizes: &[usize],
    rule: StoppingRuleDeclaration,
    floor: f64,
) -> AdaptiveInferenceSession {
    let total = arms.len();
    let (looks, available_at_look) = looks_for(sizes, total);
    AdaptiveInferenceSession::prepare(AdaptiveDesignDeclaration {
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
    })
    .expect("a complete contract")
}

/// A Thompson-sampling trial whose units are `(arm, outcome)` in enrolment order.
fn thompson(
    label: &str,
    units: &[(u32, f64)],
    sizes: &[usize],
    stopping: StoppingRuleKind,
    spec: StoppingSpec,
) -> AdaptiveInferenceSession {
    let cell = ProcedureCell {
        assignment: AssignmentFamily::ThompsonBetaBernoulli,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::FixedInterimLooks,
        stopping,
    };
    session_of(
        label,
        cell,
        units.iter().map(|u| u.0).collect(),
        vec![vec![0.5, 0.5]; units.len()],
        units.iter().map(|u| vec![u.1]).collect(),
        sizes,
        StoppingRuleDeclaration { kind: stopping, spec, ended_by_rule: false },
        1e-6,
    )
}

/// `successes` ones then `failures` zeros on `arm`.
fn counts(arm: u32, successes: usize, failures: usize) -> Vec<(u32, f64)> {
    std::iter::repeat_n((arm, 1.0), successes)
        .chain(std::iter::repeat_n((arm, 0.0), failures))
        .collect()
}

fn efficacy() -> (StoppingRuleKind, StoppingSpec) {
    (StoppingRuleKind::Efficacy, StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 })
}

// -- adaptive_inference.bayesian_posterior ------------------------------------------------------

#[test]
fn the_published_posterior_superiority_matches_the_closed_forms_and_the_integer_sum() {
    // Uniform priors. Arm 0: 2 successes, 1 failure -> Beta(3, 2); arm 1: 1 and 3 -> Beta(2, 4):
    // P(theta_0 > theta_1) = 5/6 exactly. Arm 0: 7 and 3 -> Beta(8, 4); arm 1: 4 and 6 ->
    // Beta(5, 7): SciPy quadrature 0.9008097165991901.
    let cases: [((usize, usize), (usize, usize), f64, f64); 2] =
        [((2, 1), (1, 3), 5.0 / 6.0, 1e-10), ((7, 3), (4, 6), 0.900_809_716_599_190_1, 1e-9)];
    for ((s0, f0), (s1, f1), superiority, tolerance) in cases {
        let mut units = counts(0, s0, f0);
        units.extend(counts(1, s1, f1));
        let total = units.len();
        let (kind, spec) = efficacy();
        let session = thompson("posterior", &units, &[total / 2, total], kind, spec);
        let request =
            AdaptiveRequest::BayesianPosterior { look: 1, prior_alpha: 1.0, prior_beta: 1.0 };
        let outcome = session.analyse(&request, &ctx()).expect("the posterior is published");
        antecedent::evidence_unit!("capability", "adaptive_inference.bayesian_posterior");
        let v = &outcome.result.values;
        assert_eq!(v.len(), 12, "six values per arm");
        for (arm, (s, f)) in [(s0, f0), (s1, f1)].into_iter().enumerate() {
            let (alpha, beta) = (1.0 + s as f64, 1.0 + f as f64);
            close(v[arm * 6], alpha, 0.0, "conjugate alpha");
            close(v[arm * 6 + 1], beta, 0.0, "conjugate beta");
            close(v[arm * 6 + 2], alpha / (alpha + beta), 1e-15, "posterior mean");
            close(
                v[arm * 6 + 3],
                alpha * beta / ((alpha + beta).powi(2) * (alpha + beta + 1.0)),
                1e-15,
                "posterior variance",
            );
        }
        close(v[4], superiority, tolerance, "probability arm 0 is best");
        close(v[10], 1.0 - superiority, tolerance, "probability arm 1 is best");
        let shape = |s: usize, f: usize| (1 + s as u32, 1 + f as u32);
        let integer_sum = 1.0 - miller_b_exceeds_a(shape(s0, f0), shape(s1, f1));
        close(v[4], integer_sum, 1e-9, "integer-shape sum");
    }
}

// -- adaptive_inference.decision_theoretic_stopping ---------------------------------------------

#[test]
fn the_published_stopping_decision_uses_the_hand_integrated_expected_losses() {
    // Uniform priors. Look 0: arm 0 one success -> Beta(2, 1), arm 1 uniform: losses 1/12 and
    // 1/4, P(arm 0 best) = E[theta_0] = 2/3. Look 1 adds a failure on arm 1 -> Beta(1, 2):
    // E[(theta_1 - theta_0)+] = int_0^1 (y^3 / 3) 2 (1 - y) dy = 1/30, so arm 0's loss is 1/30
    // and P(theta_1 > theta_0) = int_0^1 2 (1 - y) y^2 dy = 1/6.
    let units = [(0_u32, 1.0), (1_u32, 0.0)];
    let session = thompson(
        "expected_loss",
        &units,
        &[1, 2],
        StoppingRuleKind::DecisionTheoretic,
        StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.05 },
    );
    for (look, best, loss, stop) in
        [(0_u32, 2.0 / 3.0, 1.0 / 12.0, 0.0), (1, 5.0 / 6.0, 1.0 / 30.0, 1.0)]
    {
        let request =
            AdaptiveRequest::PosteriorStopping { look, prior_alpha: 1.0, prior_beta: 1.0 };
        let outcome = session.analyse(&request, &ctx()).expect("the decision is published");
        antecedent::evidence_unit!("capability", "adaptive_inference.decision_theoretic_stopping");
        let v = &outcome.result.values;
        close(v[0], 0.0, 0.0, "best arm");
        close(v[1], best, 1e-10, "probability best");
        close(v[2], loss, 1e-10, "expected loss of the best arm");
        close(v[3], stop, 0.0, "stop against the declared 0.05");
    }
}

// -- adaptive_inference.adaptive_weighting ------------------------------------------------------

#[test]
fn the_published_weighted_estimates_match_the_exact_fraction_scores() {
    // The hand history of the stats oracle: arms (0, 1, 1, 0), probabilities (1/2, 1/2),
    // (1/2, 1/2), (3/10, 7/10), (1/5, 4/5), outcomes (1, 0, 1, 0), prior mean 1/2 and strength
    // 1. Exact fractions give arm-0 scores (3/2, 3/4, 3/4, -3) and arm-1 scores
    // (1/2, -1/2, 37/28, 1/2), hence the values below.
    let cell = ProcedureCell {
        assignment: AssignmentFamily::EpsilonGreedy,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::FixedInterimLooks,
        stopping: StoppingRuleKind::Efficacy,
    };
    let (kind, spec) = efficacy();
    let session = session_of(
        "hand_weighting",
        cell,
        vec![0, 1, 1, 0],
        vec![vec![0.5, 0.5], vec![0.5, 0.5], vec![0.3, 0.7], vec![0.2, 0.8]],
        vec![vec![1.0], vec![0.0], vec![1.0], vec![0.0]],
        &[2, 4],
        StoppingRuleDeclaration { kind, spec, ended_by_rule: false },
        0.05,
    );
    // (plus, minus, scheme, estimate, its tolerance, variance and its tolerance)
    #[allow(clippy::type_complexity, reason = "one row per hand-computed estimand")]
    let cases: [(u32, Option<u32>, &str, f64, f64, Option<(f64, f64)>); 6] = [
        (0, None, "uniform", 0.0, 1e-14, Some((0.773_437_5, 1e-14))),
        (
            1,
            None,
            "uniform",
            0.455_357_142_857_142_85,
            1e-14,
            Some((0.104_173_309_948_979_58, 1e-14)),
        ),
        (
            1,
            Some(0),
            "uniform",
            0.455_357_142_857_142_85,
            1e-14,
            Some((0.894_351_881_377_551, 1e-14)),
        ),
        (
            0,
            None,
            "variance_stabilizing",
            0.274_014_265_317_294_7,
            1e-12,
            Some((0.530_083_232_621_941_3, 1e-12)),
        ),
        (1, None, "variance_stabilizing", 0.493_688_892_666_138_7, 1e-12, None),
        (
            1,
            Some(0),
            "variance_stabilizing",
            0.288_905_842_277_246_64,
            1e-12,
            Some((0.774_348_577_567_450_3, 1e-9)),
        ),
    ];
    for (plus_arm, minus_arm, scheme, estimate, tolerance, variance) in cases {
        let request = AdaptiveRequest::AdaptiveWeighting {
            look: 1,
            plus_arm,
            minus_arm,
            scheme: scheme.to_owned(),
            prior_mean: 0.5,
            prior_strength: 1.0,
            size_weighted: false,
        };
        let outcome = session.analyse(&request, &ctx()).expect("the estimate is published");
        antecedent::evidence_unit!("capability", "adaptive_inference.adaptive_weighting");
        let v = &outcome.result.values;
        let what = format!("{scheme} {plus_arm} - {minus_arm:?}");
        close(v[0], estimate, tolerance, &format!("{what}: estimate"));
        if let Some((variance, tolerance)) = variance {
            close(v[1], variance, tolerance, &format!("{what}: variance"));
        }
    }
}

// -- adaptive_inference.repeated_measures_weighting ---------------------------------------------

#[test]
fn the_published_subject_weighting_reweights_the_hand_scores_by_measurements() {
    // Four subjects at probabilities (1/2, 1/2), arms (0, 1, 0, 1), subject means (0, 1, 0, 1)
    // with 1, 3, 1 and 1 measurements. Arm-1 scores under the prior-shrunk running mean are
    // 0.5, 1.5, 0.75 and 1.25: the uniform arm-1 mean is 4 / 4 = 1 and the measurement-weighted
    // one (0.5 + 3 * 1.5 + 0.75 + 1.25) / 6 = 7 / 6.
    let cell = ProcedureCell {
        assignment: AssignmentFamily::EpsilonGreedy,
        outcome: OutcomeStructure::RepeatedMeasures,
        monitoring: MonitoringStrategy::FinalAnalysisOnly,
        stopping: StoppingRuleKind::NoStopping,
    };
    let session = session_of(
        "subject_sizes",
        cell,
        vec![0, 1, 0, 1],
        vec![vec![0.5, 0.5]; 4],
        vec![vec![0.0], vec![1.0, 1.0, 1.0], vec![0.0], vec![1.0]],
        &[4],
        StoppingRuleDeclaration {
            kind: StoppingRuleKind::NoStopping,
            spec: StoppingSpec::NoStopping,
            ended_by_rule: false,
        },
        0.1,
    );
    for (size_weighted, estimate) in [(false, 1.0), (true, 7.0 / 6.0)] {
        let request = AdaptiveRequest::AdaptiveWeighting {
            look: 0,
            plus_arm: 1,
            minus_arm: None,
            scheme: "uniform".to_owned(),
            prior_mean: 0.5,
            prior_strength: 1.0,
            size_weighted,
        };
        let outcome = session.analyse(&request, &ctx()).expect("the estimate is published");
        antecedent::evidence_unit!("capability", "adaptive_inference.repeated_measures_weighting");
        close(outcome.result.values[0], estimate, 1e-12, "arm-1 subject mean");
    }
}

// -- adaptive_inference.anytime_valid_sequence --------------------------------------------------

/// The mixture-Hoeffding radius of the `[0, 1]` mean, `0.5 sqrt((m + n0) ln((m + n0) /
/// (n0 alpha^2))) / m`.
fn radius(count: f64, alpha: f64, tuning: f64) -> f64 {
    0.5 * ((count + tuning) * ((count + tuning) / (tuning * alpha * alpha)).ln()).sqrt() / count
}

/// The running intersection of the closed-form intervals after every pull.
fn running_intersection(values: &[f64], alpha: f64, tuning: f64) -> (f64, f64, f64) {
    let (mut lower, mut upper, mut sum) = (f64::NEG_INFINITY, f64::INFINITY, 0.0);
    for (index, value) in values.iter().enumerate() {
        sum += value;
        let m = (index + 1) as f64;
        let r = radius(m, alpha, tuning);
        lower = lower.max(sum / m - r);
        upper = upper.min(sum / m + r);
    }
    (sum / values.len() as f64, lower, upper)
}

/// Arm 0 pulls 150 ones then 50 zeros; arm 1 pulls 0, 1, 0, 1, ... 100 times; the first 100
/// pulls of each arm alternate.
fn sequence_session() -> (AdaptiveInferenceSession, Vec<f64>, Vec<f64>) {
    let arm_a: Vec<f64> = (0..200).map(|i| if i < 150 { 1.0 } else { 0.0 }).collect();
    let arm_b: Vec<f64> = (0..100).map(|i| f64::from(i % 2)).collect();
    let mut units = Vec::new();
    for i in 0..100 {
        units.push((0_u32, arm_a[i]));
        units.push((1_u32, arm_b[i]));
    }
    units.extend(arm_a[100..].iter().map(|&y| (0_u32, y)));
    let cell = ProcedureCell {
        assignment: AssignmentFamily::EpsilonGreedy,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::FixedInterimLooks,
        stopping: StoppingRuleKind::Efficacy,
    };
    let (kind, spec) = efficacy();
    let session = session_of(
        "sequence",
        cell,
        units.iter().map(|u| u.0).collect(),
        vec![vec![0.5, 0.5]; units.len()],
        units.iter().map(|u| vec![u.1]).collect(),
        &[150, 300],
        StoppingRuleDeclaration { kind, spec, ended_by_rule: false },
        0.05,
    );
    (session, arm_a, arm_b)
}

#[test]
fn the_published_confidence_sequences_match_the_closed_form_radius() {
    // The radius in closed form: 100 u_100 = 18.281974356819244 at (0.05, 100).
    close(radius(100.0, 0.05, 100.0) * 100.0, 18.281_974_356_819_244, 1e-9, "u_100");
    let (session, arm_a, arm_b) = sequence_session();

    let single = AdaptiveRequest::ConfidenceSequence {
        look: 1,
        alpha: 0.05,
        tuning_samples: 100.0,
        contrast: None,
    };
    let outcome = session.analyse(&single, &ctx()).expect("the sequences are published");
    antecedent::evidence_unit!("capability", "adaptive_inference.anytime_valid_sequence");
    let v = &outcome.result.values;
    assert_eq!(v.len(), 8, "count, mean, lower, upper per arm");
    // The frozen running intersection of arm 0 (150 ones then 50 zeros).
    close(v[0], 200.0, 0.0, "arm 0 count");
    close(v[1], 0.75, 1e-15, "arm 0 mean");
    close(v[2], 0.861_478_488_644_240_8, 1e-12, "arm 0 lower");
    close(v[3], 0.865_299_150_331_128_5, 1e-12, "arm 0 upper");
    for (arm, values) in [&arm_a, &arm_b].into_iter().enumerate() {
        let (mean, lower, upper) = running_intersection(values, 0.05, 100.0);
        close(v[arm * 4], values.len() as f64, 0.0, "count");
        close(v[arm * 4 + 1], mean, 1e-15, "mean");
        close(v[arm * 4 + 2], lower, 1e-12, "running lower");
        close(v[arm * 4 + 3], upper, 1e-12, "running upper");
    }

    // A contrast constructs each arm at alpha / 2 and takes the union-bound difference.
    let contrast = AdaptiveRequest::ConfidenceSequence {
        look: 1,
        alpha: 0.05,
        tuning_samples: 100.0,
        contrast: Some((0, 1)),
    };
    let outcome = session.analyse(&contrast, &ctx()).expect("the contrast is published");
    let v = &outcome.result.values;
    assert_eq!(v.len(), 10);
    let (_, lower_a, upper_a) = running_intersection(&arm_a, 0.025, 100.0);
    let (_, lower_b, upper_b) = running_intersection(&arm_b, 0.025, 100.0);
    close(v[8], lower_a - upper_b, 1e-12, "contrast lower");
    close(v[9], upper_a - lower_b, 1e-12, "contrast upper");
    close(v[8], 0.150_921_659_878_689_55, 1e-12, "frozen contrast lower");
    close(v[9], 0.576_952_590_434_661_8, 1e-12, "frozen contrast upper");
}

// -- adaptive_inference.group_sequential --------------------------------------------------------

/// Balanced fixed randomization with normal outcomes of sd one, looks at 80, 160 and 240.
fn group_sequential(
    effect: f64,
    seed: u64,
    total_alpha: f64,
    sidedness: BoundarySidedness,
) -> (AdaptiveInferenceSession, Vec<u32>, Vec<f64>) {
    let mut rng = CausalRng::from_seed(seed);
    let arms: Vec<u32> = (0..240).map(|unit| u32::from(unit % 2 == 1)).collect();
    let outcomes: Vec<f64> =
        arms.iter().map(|&arm| effect * f64::from(arm) + standard_normal(&mut rng)).collect();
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
            total_alpha,
            sidedness,
        },
        ended_by_rule: false,
    };
    let session = session_of(
        "group_sequential",
        cell,
        arms.clone(),
        vec![vec![0.5, 0.5]; 240],
        outcomes.iter().map(|&y| vec![y]).collect(),
        &[80, 160, 240],
        rule,
        0.5,
    );
    (session, arms, outcomes)
}

/// The Welch standardized difference of the first `enrolled` units, treatment minus control.
fn welch(arms: &[u32], outcomes: &[f64], enrolled: usize) -> f64 {
    let moments = |arm: u32| {
        let ys: Vec<f64> = (0..enrolled).filter(|&u| arms[u] == arm).map(|u| outcomes[u]).collect();
        let n = ys.len() as f64;
        let mean = ys.iter().sum::<f64>() / n;
        (n, mean, ys.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (n - 1.0))
    };
    let (nc, mc, vc) = moments(0);
    let (nt, mt, vt) = moments(1);
    (mt - mc) / (vc / nc + vt / nt).sqrt()
}

#[test]
fn the_published_boundaries_reproduce_the_spending_closed_form_and_published_values() {
    // Two-sided 0.05, O'Brien-Fleming-type spending 2 - 2 Phi(z_{0.025} / sqrt(t)) at
    // t = 1/3, 2/3, 1: increments from the closed form, boundaries from an independent grid
    // recursion (SciPy, 5e-5).
    let (session, arms, outcomes) =
        group_sequential(0.3, 9, 0.05, BoundarySidedness::TwoSidedSymmetric);
    let request = AdaptiveRequest::GroupSequential { look: 2, control_arm: 0, treatment_arm: 1 };
    let outcome = session.analyse(&request, &ctx()).expect("the decision is published");
    antecedent::evidence_unit!("capability", "adaptive_inference.group_sequential");
    let v = &outcome.result.values;
    assert_eq!(v.len(), 1 + 3 * 3);
    let spend = [0.000_686_894_868_224_039_7, 0.015_687_771_581_824_175, 0.033_625_333_549_951_83];
    let grid = [3.394_757_2, 2.406_732_9, 2.015_246_9];
    let mut crossed = None;
    for look in 0..3 {
        let (critical, statistic, spent) = (v[1 + 3 * look], v[2 + 3 * look], v[3 + 3 * look]);
        close(critical, grid[look], 5e-5, "two-sided boundary");
        close(spent, spend[look], 1e-12, "alpha spent at the look");
        let z = welch(&arms, &outcomes, 80 * (look + 1));
        close(statistic, z, 1e-12, "Welch statistic");
        assert!((z.abs() - grid[look]).abs() > 1e-3, "the fixture must not sit on a boundary");
        if crossed.is_none() && z.abs() >= grid[look] {
            crossed = Some(look);
        }
    }
    close(spend.iter().sum::<f64>(), 0.05, 1e-12, "total alpha");
    close(v[0], crossed.map_or(-1.0, |k| k as f64), 0.0, "first crossing");

    // One-sided 0.025: gsDesign sfLDOF boundaries for three equally spaced looks.
    let (session, _, _) = group_sequential(0.3, 9, 0.025, BoundarySidedness::OneSidedUpper);
    let outcome = session.analyse(&request, &ctx()).expect("the decision is published");
    for (look, published) in [3.7103, 2.5114, 1.9930].into_iter().enumerate() {
        close(outcome.result.values[1 + 3 * look], published, 2e-4, "published boundary");
    }
}

// -- adaptive procedures ------------------------------------------------------------------------

fn procedure(
    assignment: AssignmentRule,
    enrolment: Vec<u32>,
    observation: OutcomeObservation,
    stopping: StoppingRule,
    selection: FinalSelection,
) -> AdaptiveProcedure {
    AdaptiveProcedure::declare(ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        observation: Some(observation),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(stopping),
        selection: Some(selection),
    })
    .expect("a valid declaration")
}

fn fixed_half() -> AssignmentRule {
    AssignmentRule::Fixed { probabilities: vec![0.5, 0.5] }
}

fn thompson_rule() -> AssignmentRule {
    AssignmentRule::ThompsonBeta { prior: BetaPrior::UNIFORM }
}

type Counts = [(u32, u32); 2];
type TerminalMap = BTreeMap<(usize, bool, Vec<u16>), f64>;

fn observed_vector(c: &Counts) -> Vec<u16> {
    let narrow = |x: u32| u16::try_from(x).expect("a small count");
    vec![narrow(c[0].0), narrow(c[0].1), narrow(c[1].0), narrow(c[1].1)]
}

/// Every history of the immediate one-unit-per-look procedure: `arm_zero` gives the probability
/// of pulling arm 0, `stop` whether the counts stop the rule.
#[allow(clippy::too_many_arguments, reason = "one recursion carries its whole state explicitly")]
fn tree(
    unit: usize,
    units: usize,
    counts: Counts,
    probability: f64,
    theta: [f64; 2],
    arm_zero: &dyn Fn(&Counts) -> f64,
    stop: &dyn Fn(&Counts) -> bool,
    out: &mut TerminalMap,
) {
    let q = arm_zero(&counts);
    for (arm, chosen) in [(0_usize, q), (1, 1.0 - q)] {
        if chosen <= 0.0 {
            continue;
        }
        for (success, outcome) in [(true, theta[arm]), (false, 1.0 - theta[arm])] {
            let mut next = counts;
            if success {
                next[arm].0 += 1;
            } else {
                next[arm].1 += 1;
            }
            let weight = probability * chosen * outcome;
            let stopped = stop(&next);
            if stopped || unit + 1 == units {
                *out.entry((unit, stopped, observed_vector(&next))).or_insert(0.0) += weight;
            } else {
                tree(unit + 1, units, next, weight, theta, arm_zero, stop, out);
            }
        }
    }
}

// -- adaptive_inference.procedure_law -----------------------------------------------------------

#[test]
fn the_published_epsilon_greedy_law_matches_the_integer_arithmetic_enumeration() {
    let epsilon = 0.3;
    let declared = procedure(
        AssignmentRule::EpsilonGreedy { epsilon, prior: BetaPrior::UNIFORM },
        vec![1, 1, 1, 1],
        OutcomeObservation::COMPLETE,
        StoppingRule::NoStopping,
        FinalSelection::NoSelection,
    );
    let theta = [0.4, 0.6];
    let report = declared.law(&theta, &ctx()).expect("the law is published");
    antecedent::evidence_unit!("capability", "adaptive_inference.procedure_law");
    // Running mean (1 + s) / (2 + n), compared by integer cross-multiplication; tied arms
    // share the greedy mass.
    let arm_zero = |c: &Counts| -> f64 {
        let (n0, n1) = (2 + c[0].0 + c[0].1, 2 + c[1].0 + c[1].1);
        let (m0, m1) = ((1 + c[0].0) * n1, (1 + c[1].0) * n0);
        let greedy_zero = match m0.cmp(&m1) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => 0.5,
        };
        epsilon / 2.0 + (1.0 - epsilon) * greedy_zero
    };
    let mut expected = TerminalMap::new();
    tree(0, 4, [(0, 0); 2], 1.0, theta, &arm_zero, &|_| false, &mut expected);
    let mut actual = TerminalMap::new();
    for atom in &report.law.atoms {
        *actual.entry((atom.look, atom.rule_stopped, atom.observed.clone())).or_insert(0.0) +=
            atom.probability;
    }
    for (key, &p) in &expected {
        let got = actual.get(key).copied().unwrap_or(0.0);
        close(got, p, 1e-12, &format!("state {key:?}"));
    }
    for (key, &p) in &actual {
        assert!(expected.contains_key(key) || p <= 1e-12, "unexpected state {key:?} ({p})");
    }
}

// -- adaptive_inference.procedure_decision_report -----------------------------------------------

#[test]
fn the_published_decision_report_matches_the_closed_form_regret() {
    // After one unit the smaller expected loss is B(2, 3) = 1/12 < 0.1 for either arm and
    // outcome, so the rule stops at look 0 and decides arm 0 after (arm 0, success) or
    // (arm 1, failure): probability 0.5 theta_0 + 0.5 (1 - theta_1); arm 0 is the wrong arm.
    let declared = procedure(
        fixed_half(),
        vec![1, 1],
        OutcomeObservation::COMPLETE,
        StoppingRule::PosteriorExpectedLoss { loss_threshold: 0.1, prior: BetaPrior::UNIFORM },
        FinalSelection::NoSelection,
    );
    let truth = [0.4, 0.7];
    let report = declared
        .report(&ProcedureReportRequest::DecisionTheoretic { truth: truth.to_vec() }, &ctx())
        .expect("the decision report is published");
    antecedent::evidence_unit!("capability", "adaptive_inference.procedure_decision_report");
    let ProcedureReportBody::DecisionTheoretic(d) = &report.body else {
        panic!("a decision-theoretic body")
    };
    let decide_zero = 0.5 * truth[0] + 0.5 * (1.0 - truth[1]);
    close(d.stop_probabilities[0], 1.0, 1e-9, "stop at look 0");
    close(d.horizon_probability, 0.0, 1e-9, "no horizon");
    close(d.expected_enrolled, 1.0, 1e-9, "one unit");
    close(d.decision_probabilities[0], decide_zero, 1e-9, "decide arm 0");
    close(d.decision_probabilities[1], 1.0 - decide_zero, 1e-9, "decide arm 1");
    close(d.wrong_decision_probability, decide_zero, 1e-9, "wrong decision");
    close(d.expected_regret, decide_zero * (truth[1] - truth[0]), 1e-9, "regret");
}

// -- adaptive_inference.procedure_bayesian_martingale_gap ---------------------------------------

#[test]
fn the_published_bayesian_report_matches_the_conjugate_closed_forms() {
    // Arm 0: 3 successes and 1 failure -> Beta(4, 2); arm 1: Beta(2, 2). The posterior mean
    // of every cell is a martingale of the prior predictive, so the gaps vanish.
    let declared = procedure(
        thompson_rule(),
        vec![1, 1],
        OutcomeObservation::COMPLETE,
        StoppingRule::NoStopping,
        FinalSelection::NoSelection,
    );
    let report = declared
        .report(
            &ProcedureReportRequest::BayesianPosterior {
                prior: BetaPrior::UNIFORM,
                observed: Some(vec![3, 1, 1, 1]),
            },
            &ctx(),
        )
        .expect("the Bayesian report is published");
    antecedent::evidence_unit!(
        "capability",
        "adaptive_inference.procedure_bayesian_martingale_gap"
    );
    let ProcedureReportBody::Bayesian { posterior, mean_gaps } = &report.body else {
        panic!("a Bayesian body")
    };
    let posterior = posterior.as_ref().expect("a posterior at the observed counts");
    close(posterior.posteriors[0].mean(), 4.0 / 6.0, 1e-15, "arm 0 mean");
    close(posterior.posteriors[1].mean(), 2.0 / 4.0, 1e-15, "arm 1 mean");
    let best_zero = 1.0 - miller_b_exceeds_a((4, 2), (2, 2));
    close(posterior.probability_best[0], best_zero, 1e-9, "probability best");
    close(posterior.probability_best[1], 1.0 - best_zero, 1e-9, "complement");
    assert!(!mean_gaps.is_empty());
    for gap in mean_gaps {
        close(gap.prior_mean, 0.5, 1e-12, "uniform prior mean");
        close(gap.gap, 0.0, 1e-9, "martingale gap");
    }
}

// -- adaptive_inference.procedure_anytime_exclusion ---------------------------------------------

#[test]
fn the_published_exclusion_probability_matches_the_binomial_enumeration() {
    // Fixed design, one look, four units; each arm's bound is the mixture-Hoeffding radius at
    // alpha / 2 around its observed mean.
    let declared = procedure(
        fixed_half(),
        vec![4],
        OutcomeObservation::COMPLETE,
        StoppingRule::NoStopping,
        FinalSelection::NoSelection,
    );
    let (alpha, tuning) = (0.5, 2.0);
    let report = declared
        .report(
            &ProcedureReportRequest::AnytimeValid {
                alpha,
                tuning_samples: tuning,
                observed: None,
                truth: Some(vec![0.5, 0.5]),
            },
            &ctx(),
        )
        .expect("the exclusion probability is published");
    antecedent::evidence_unit!("capability", "adaptive_inference.procedure_anytime_exclusion");
    let ProcedureReportBody::AnytimeValid { exclusion_probability, .. } = &report.body else {
        panic!("an anytime body")
    };
    let choose = |n: u32, k: u32| -> f64 {
        (0..k).fold(1.0, |acc, i| acc * f64::from(n - i) / f64::from(i + 1))
    };
    let per_cell = alpha / 2.0;
    let misses = |s: u32, n: u32| -> bool {
        if n == 0 {
            return false;
        }
        let mean = f64::from(s) / f64::from(n);
        let r = radius(f64::from(n), per_cell, tuning);
        (mean - r).max(0.0) > 0.5 || (mean + r).min(1.0) < 0.5
    };
    let mut expected = 0.0;
    for k in 0..=4_u32 {
        for s0 in 0..=k {
            for s1 in 0..=(4 - k) {
                let probability = choose(4, k) / 16.0
                    * choose(k, s0)
                    * 0.5_f64.powi(k as i32)
                    * choose(4 - k, s1)
                    * 0.5_f64.powi((4 - k) as i32);
                if misses(s0, k) || misses(s1, 4 - k) {
                    expected += probability;
                }
            }
        }
    }
    close(exclusion_probability.expect("a truth was given"), expected, 1e-12, "exclusion");
}

#[test]
fn the_published_anytime_bound_holds_at_the_stopping_time_and_has_the_closed_form_radius() {
    // Thompson sampling stopped by a posterior-probability rule over ten looks: the
    // time-uniform theorem bounds the exclusion probability at the stopping time by alpha.
    let declared = procedure(
        thompson_rule(),
        vec![1; 10],
        OutcomeObservation::COMPLETE,
        StoppingRule::PosteriorProbabilityBest { threshold: 0.85, prior: BetaPrior::UNIFORM },
        FinalSelection::NoSelection,
    );
    let alpha = 0.2;
    for truth in [[0.5, 0.5], [0.2, 0.8], [0.0, 1.0], [0.9, 0.1], [0.45, 0.55]] {
        let report = declared
            .report(
                &ProcedureReportRequest::AnytimeValid {
                    alpha,
                    tuning_samples: 5.0,
                    observed: Some(vec![3, 1, 0, 0]),
                    truth: Some(truth.to_vec()),
                },
                &ctx(),
            )
            .expect("the anytime report is published");
        antecedent::evidence_unit!("capability", "adaptive_inference.procedure_anytime_exclusion");
        let ProcedureReportBody::AnytimeValid { report: bounds, exclusion_probability } =
            &report.body
        else {
            panic!("an anytime body")
        };
        let value = exclusion_probability.expect("a truth was given");
        assert!(value <= alpha + 1e-12, "exclusion {value} at {truth:?} exceeds {alpha}");
        let bounds = bounds.as_ref().expect("bounds at the observed counts");
        close(bounds.alpha_per_cell, 0.1, 1e-12, "alpha per cell");
        assert_eq!((bounds.bounds[1].lower, bounds.bounds[1].upper), (0.0, 1.0));
        close(bounds.bounds[0].upper, (0.75 + radius(4.0, 0.1, 5.0)).min(1.0), 1e-15, "upper");
    }
}

// -- adaptive_inference.procedure_ordered_p_value -----------------------------------------------

const UCB_UNITS: usize = 6;
/// Not a value any small-count statistic hits exactly, so no boundary tie depends on rounding.
const UCB_CRITICAL: f64 = 1.37;
const UCB_EXPLORATION: f64 = 2.0;
const TIE: f64 = 1e-12;

/// UCB1: the untried arm with the lowest index, else the arm with the larger
/// `mean + sqrt(2 ln t / n)`, ties to arm 0.
fn ucb_arm(c: &Counts) -> usize {
    let n = [c[0].0 + c[0].1, c[1].0 + c[1].1];
    if n[0] == 0 {
        return 0;
    }
    if n[1] == 0 {
        return 1;
    }
    let t = f64::from(n[0] + n[1]);
    let score = |a: usize| {
        f64::from(c[a].0) / f64::from(n[a]) + (UCB_EXPLORATION * t.ln() / f64::from(n[a])).sqrt()
    };
    usize::from(score(1) > score(0))
}

/// The one-sided upper Wald rule: the standardized contrast reaches the critical value.
fn wald_stop(c: &Counts) -> bool {
    let (n0, n1) = (f64::from(c[0].0 + c[0].1), f64::from(c[1].0 + c[1].1));
    if n0 == 0.0 || n1 == 0.0 {
        return false;
    }
    let (p0, p1) = (f64::from(c[0].0) / n0, f64::from(c[1].0) / n1);
    let variance = p0 * (1.0 - p0) / n0 + p1 * (1.0 - p1) / n1;
    if variance <= 0.0 {
        return false;
    }
    (p1 - p0) / variance.sqrt() >= UCB_CRITICAL
}

/// Arm decided at a stop (arm 1 under the upper boundary) or selected at the horizon (higher
/// observed mean, arm 0 on a tie).
fn decision(c: &Counts, stopped: bool) -> usize {
    if stopped {
        return 1;
    }
    let (n0, n1) = (c[0].0 + c[0].1, c[1].0 + c[1].1);
    usize::from(c[1].0 * n0 > c[0].0 * n1)
}

#[derive(Clone, Copy)]
struct State {
    look: usize,
    stopped: bool,
    counts: Counts,
}

fn walk(
    unit: usize,
    counts: Counts,
    probability: f64,
    theta: [f64; 2],
    out: &mut BTreeMap<(usize, bool, [u32; 4]), (State, f64)>,
) {
    let arm = ucb_arm(&counts);
    for (success, outcome) in [(true, theta[arm]), (false, 1.0 - theta[arm])] {
        let weight = probability * outcome;
        if weight <= 0.0 {
            continue;
        }
        let mut next = counts;
        if success {
            next[arm].0 += 1;
        } else {
            next[arm].1 += 1;
        }
        let stopped = wald_stop(&next);
        if stopped || unit + 1 == UCB_UNITS {
            let state = State { look: unit, stopped, counts: next };
            let key = (unit, stopped, [next[0].0, next[0].1, next[1].0, next[1].1]);
            out.entry(key).or_insert((state, 0.0)).1 += weight;
        } else {
            walk(unit + 1, next, weight, theta, out);
        }
    }
}

type Rank = (u8, i64, f64);

/// Stagewise rank of the contrast of arm 1 against arm 0: class 2 for a stop for arm 1
/// (earlier higher), class 0 for a stop for arm 0 (later higher), class 1 otherwise; ties in a
/// class are broken by the estimate.
fn rank(state: &State) -> Rank {
    let c = state.counts;
    let (n0, n1) = (c[0].0 + c[0].1, c[1].0 + c[1].1);
    let estimate = f64::from(c[1].0) / f64::from(n1) - f64::from(c[0].0) / f64::from(n0);
    let look = i64::try_from(state.look).unwrap();
    match (state.stopped, decision(&c, state.stopped)) {
        (true, 1) => (2, -look, estimate),
        (true, 0) => (0, look, estimate),
        _ => (1, 0, estimate),
    }
}

fn compare(a: Rank, b: Rank) -> i32 {
    if a.0 != b.0 {
        return if a.0 > b.0 { 1 } else { -1 };
    }
    if a.1 != b.1 {
        return if a.1 > b.1 { 1 } else { -1 };
    }
    if (a.2 - b.2).abs() <= TIE {
        0
    } else if a.2 > b.2 {
        1
    } else {
        -1
    }
}

/// `(upper, lower)` tail masses of `target` under `theta`.
fn tails(theta: [f64; 2], target: Rank) -> (f64, f64) {
    let mut law = BTreeMap::new();
    walk(0, [(0, 0); 2], 1.0, theta, &mut law);
    let (mut upper, mut lower) = (0.0, 0.0);
    for (state, p) in law.into_values() {
        match compare(rank(&state), target) {
            1 => upper += p,
            -1 => lower += p,
            _ => {
                upper += p;
                lower += p;
            }
        }
    }
    (upper, lower)
}

#[test]
fn the_published_inversion_interval_matches_the_enumerated_ordering_tails() {
    let declared = procedure(
        AssignmentRule::UpperConfidenceBound { exploration: UCB_EXPLORATION },
        vec![1; UCB_UNITS],
        OutcomeObservation::COMPLETE,
        StoppingRule::WaldBoundaries {
            critical: vec![UCB_CRITICAL; UCB_UNITS],
            sidedness: Sidedness::OneSidedUpper,
        },
        FinalSelection::HighestObservedMean,
    );
    let grid = || InversionGrid {
        contrasts: vec![-0.6, -0.3, 0.0, 0.3, 0.6],
        baselines: vec![0.2, 0.4, 0.6],
    };
    let alpha = 0.3;
    let observed = [
        (
            ObservedTerminal { look: 3, rule_stopped: true, decision: Some(1), estimate: 0.5 },
            (2, -3, 0.5),
        ),
        (
            ObservedTerminal { look: 5, rule_stopped: false, decision: Some(0), estimate: -0.4 },
            (1, 0, -0.4),
        ),
    ];
    for (terminal, target) in observed {
        let report = declared
            .report(
                &ProcedureReportRequest::WholeProcedureInversion {
                    observed: terminal,
                    grid: grid(),
                    alpha,
                },
                &ctx(),
            )
            .expect("the inversion is published");
        antecedent::evidence_unit!("capability", "adaptive_inference.procedure_ordered_p_value");
        let ProcedureReportBody::WholeProcedureInversion(interval) = &report.body else {
            panic!("an inversion body")
        };
        // The accepted contrasts from the definitions: a contrast is kept when both tails'
        // suprema over the admissible baselines reach alpha / 2.
        let mut accepted = Vec::new();
        let mut evaluated = 0;
        let grid = grid();
        for &delta in &grid.contrasts {
            let (mut upper_sup, mut lower_sup) = (0.0_f64, 0.0_f64);
            for &baseline in &grid.baselines {
                let other = baseline + delta;
                if !(0.0..=1.0).contains(&other) {
                    continue;
                }
                evaluated += 1;
                let (upper, lower) = tails([baseline, other], target);
                upper_sup = upper_sup.max(upper);
                lower_sup = lower_sup.max(lower);
            }
            if upper_sup >= alpha / 2.0 && lower_sup >= alpha / 2.0 {
                accepted.push(delta);
            }
        }
        assert_eq!(interval.accepted, accepted);
        assert_eq!(interval.lower, accepted.first().copied());
        assert_eq!(interval.upper, accepted.last().copied());
        assert_eq!(interval.laws_evaluated, evaluated);
    }
}

// -- adaptive_inference.procedure_weighting_simulation ------------------------------------------

#[test]
fn the_published_simulation_reports_the_estimator_stopped_by_the_rule() {
    let declared = procedure(
        thompson_rule(),
        vec![5; 8],
        OutcomeObservation::delayed(1),
        StoppingRule::PosteriorProbabilityBest { threshold: 0.9, prior: BetaPrior::UNIFORM },
        FinalSelection::NoSelection,
    );
    let request = SimulationRequest {
        replications: 200,
        seed: 0x5EED_0001,
        estimand: Estimand::Contrast { plus: 1, minus: 0 },
        scheme: WeightScheme::Uniform,
        outcome_prior: OutcomeModelPrior { mean: 0.5, strength: 2.0 },
        probability_floor: 0.01,
    };
    let report =
        declared.simulate(&[0.2, 0.8], &request, &ctx()).expect("the simulation is published");
    antecedent::evidence_unit!("capability", "adaptive_inference.procedure_weighting_simulation");
    let law = &report.law;
    assert_eq!(law.replicates.len(), 200);
    // Recounted from the replicates, independently of the law's own summaries.
    let stopped = law.replicates.iter().filter(|r| r.rule_stopped).count() as f64 / 200.0;
    let enrolled = law.replicates.iter().map(|r| f64::from(r.enrolled)).sum::<f64>() / 200.0;
    close(law.rule_stop_fraction(), stopped, 1e-15, "rule-stop fraction");
    close(law.mean_enrolled(), enrolled, 1e-12, "mean enrolled");
    assert!(stopped > 0.5, "the rule stops early at a large contrast");
    assert!(enrolled < 40.0);
    // Batches of five: a stop happens at a look boundary.
    assert!(law.replicates.iter().all(|r| r.enrolled % 5 == 0 && r.enrolled <= 40));
    // A delayed outcome is not analysed before it is observed: at a stop the most recent batch
    // has not entered the estimator.
    assert!(
        law.replicates.iter().all(|r| r.analysed_units < r.enrolled as usize || !r.rule_stopped)
    );
}

// -- adaptive_inference.procedure_repeated_measures ---------------------------------------------

fn autoregressive_report(measurements: u32, rho: f64, summary: UnitSummary) -> f64 {
    let declared = RepeatedMeasuresProcedure::declare(RepeatedMeasuresDeclaration {
        arms: 2,
        assignment: Some(UnitAssignment::Fixed { probabilities: vec![0.5, 0.5] }),
        enrolment: Some(vec![10]),
        lag_looks: 0,
        structure: Some(antecedent_stats::adaptive_inference::OutcomeStructure::RepeatedMeasures {
            measurements,
            variance: 1.0,
            correlation: Some(WithinUnitCorrelation::Autoregressive { rho }),
        }),
        analysis: Some(FinalAnalysis {
            estimator: AnalysisEstimator::ClusterRobust { summary },
            plus: 1,
            minus: 0,
        }),
        stopping: Some(StoppingRule::NoStopping),
    })
    .expect("a valid declaration");
    let report = declared
        .report(&RepeatedMeasuresReportRequest::ClosedForm { arm_means: vec![0.0, 0.5] }, &ctx())
        .expect("the closed forms are published");
    antecedent::evidence_unit!("capability", "adaptive_inference.procedure_repeated_measures");
    let RepeatedMeasuresReportBody::ClosedForm { unit_summary_variance, measurements: m, .. } =
        report.body
    else {
        panic!("a closed-form body")
    };
    assert_eq!(m, measurements as usize);
    unit_summary_variance
}

#[test]
fn the_published_autoregressive_variances_match_the_hand_summed_matrix_and_gls_form() {
    // m = 3, rho = 0.5: the correlation matrix sums to 3 + 2 (2 * 0.5 + 0.25) = 5.5, so the
    // mean has variance 5.5 / 9.
    let mean = autoregressive_report(3, 0.5, UnitSummary::Mean);
    close(mean, 5.5 / 9.0, 1e-12, "AR(1) mean variance");
    // GLS: sigma^2 (1 + rho) / (2 + (m - 2) (1 - rho)) = 1.5 / 2.5 = 0.6.
    let gls = autoregressive_report(3, 0.5, UnitSummary::Gls);
    close(gls, 0.6, 1e-12, "AR(1) GLS variance");
    assert!(gls < mean);
    // m = 2: equal GLS weights, so GLS is the mean: (1 + rho) / 2.
    close(autoregressive_report(2, 0.4, UnitSummary::Gls), 0.7, 1e-12, "AR(1) m = 2");
}

// -- adaptive_inference.participant_family ------------------------------------------------------

#[test]
fn at_zero_correlation_the_published_readings_are_the_conjugate_beta_of_the_history() {
    // Independent responses (correlation zero) under a Beta(2.5, 4) prior: the posterior of an
    // arm after s successes in f failures over its completed participants is
    // Beta(2.5 + s, 4 + f).
    let (prior_alpha, prior_beta, responses) = (2.5_f64, 4.0_f64, 3_u32);
    let declared = ParticipantProcedure::declare(ParticipantDeclaration {
        arms: 2,
        responses: Some(responses),
        correlation: Some(0.0),
        correlation_prior: None,
        borrowing: Some(BorrowingPlan::uniform(
            2,
            BetaPrior { alpha: prior_alpha, beta: prior_beta },
        )),
        enrolment: Some(vec![12, 12, 12]),
        lag_looks: 0,
        min_exploration: Some(0.1),
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 30.0 }),
    })
    .expect("a complete declaration");
    let history =
        declared.simulate_history(&[0.3, 0.5], None, 7, &ctx()).expect("the history is published");
    antecedent::evidence_unit!("capability", "adaptive_inference.participant_family");
    let report = declared.read_history(&history, &ctx()).expect("the history replays");
    assert!(!report.readings.is_empty());
    let mut through = 0_usize;
    for (reading, &size) in report.readings.iter().zip(&history.batches) {
        // With no lag, a look completes every participant enrolled through it.
        through += size as usize;
        let mut tallies = [(0_u32, 0_u32, 0_u32); 2];
        for unit in 0..through {
            let successes = history.successes[unit].expect("a completed participant");
            let t = &mut tallies[history.arms[unit]];
            t.0 += 1;
            t.1 += successes;
            t.2 += responses - successes;
        }
        for arm in 0..2 {
            let (completed, s, f) = tallies[arm];
            assert_eq!(reading.completed[arm], completed, "look {}: completed", reading.look);
            let (a, b) = (prior_alpha + f64::from(s), prior_beta + f64::from(f));
            let what = format!("look {} arm {arm}", reading.look);
            close(reading.posterior.mean[arm], a / (a + b), 1e-9, &format!("{what}: mean"));
            close(
                reading.posterior.sd[arm],
                (a * b / ((a + b).powi(2) * (a + b + 1.0))).sqrt(),
                1e-9,
                &format!("{what}: sd"),
            );
        }
    }
}
