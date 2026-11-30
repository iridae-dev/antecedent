//! Numerical agreement of the adaptive-procedure fixtures with their closed forms.
//!
//! Each record is the cited case in `adaptive_procedure_uncertainty_oracle.rs`: a hand
//! probability, an enumerated binomial tail, or a Monte Carlo band on one seeded design.
//! These are not coverage studies over a range of procedures.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::{AdaptiveProcedure, ProcedureReportBody, ProcedureReportRequest};
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AssignmentRule, BetaPrior, Estimand, ExposureModel, FinalSelection, ObservedTerminal,
    OutcomeModelPrior, OutcomeObservation, ProcedureDeclaration, SimulationRequest, StoppingRule,
    WeightScheme,
};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const TEST: &str = "adaptive_procedure_matches_the_fixture";

fn score(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
    criterion: &'static str,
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
        row_count: 1,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(n_sim(), |_| compute()) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance(criterion);
}

fn declared(
    assignment: AssignmentRule,
    enrolment: Vec<u32>,
    observation: OutcomeObservation,
    stopping: StoppingRule,
) -> AdaptiveProcedure {
    AdaptiveProcedure::declare(ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        observation: Some(observation),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(stopping),
        selection: Some(FinalSelection::NoSelection),
    })
    .unwrap()
}

fn fixed_half() -> AssignmentRule {
    AssignmentRule::Fixed { probabilities: vec![0.5, 0.5] }
}

fn choose(n: u32, k: u32) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * f64::from(n - i) / f64::from(i + 1))
}

fn radius(count: f64, alpha: f64, tuning: f64) -> f64 {
    0.5 * ((count + tuning) * ((count + tuning) / (tuning * alpha * alpha)).ln()).sqrt() / count
}

#[doc = "antecedent-calibration-group 1998 once"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_bayesian_martingale_gap adaptive_inference.procedure_bayesian_martingale_gap.values.1 cov.martingale_gap.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.gap"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_decision_report adaptive_inference.procedure_decision_report.values.1 cov.decision_report.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.decision"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_anytime_exclusion adaptive_inference.procedure_anytime_exclusion.values.1 cov.anytime_exclusion.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.exclusion"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_ordered_p_value adaptive_inference.procedure_ordered_p_value.values.1 cov.ordered_p_value.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.ordering"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_weighting_simulation adaptive_inference.procedure_weighting_simulation.values.1 cov.weighting_simulation.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.weighting"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn adaptive_procedure_matches_the_fixture() {
    let ctx = ExecutionContext::for_tests(7);
    let ignorable = declared(
        AssignmentRule::ThompsonBeta { prior: BetaPrior::UNIFORM },
        vec![1, 1, 1, 1],
        OutcomeObservation { lag_looks: 1, retain_success: 0.8, retain_failure: 0.8 },
        StoppingRule::PosteriorProbabilityBest { threshold: 0.7, prior: BetaPrior::UNIFORM },
    );
    score(
        "gap",
        "adaptive_inference.procedure_bayesian_martingale_gap",
        "adaptive_inference.procedure_bayesian_martingale_gap.values.1",
        "ignorable_loss_and_delay",
        "MartingaleGap",
        || {
            let ProcedureReportBody::Bayesian { mean_gaps, .. } = ignorable
                .report(
                    &ProcedureReportRequest::BayesianPosterior {
                        prior: BetaPrior::UNIFORM,
                        observed: None,
                    },
                    &ctx,
                )
                .unwrap()
                .body
            else {
                panic!("bayesian report");
            };
            vec![mean_gaps.iter().fold(0.0, |acc, gap| acc.max(gap.gap.abs()))]
        },
        &[(0.0, 1e-9)],
        "posterior_mean_gap_within_1e-9_of_zero_under_ignorable_loss",
    );

    let stopping = declared(
        fixed_half(),
        vec![1, 1],
        OutcomeObservation::COMPLETE,
        StoppingRule::PosteriorExpectedLoss { loss_threshold: 0.1, prior: BetaPrior::UNIFORM },
    );
    let decide_zero = 0.5 * 0.4 + 0.5 * (1.0 - 0.7);
    score(
        "decision",
        "adaptive_inference.procedure_decision_report",
        "adaptive_inference.procedure_decision_report.values.1",
        "expected_loss_threshold_0_1_truth_0_4_0_7",
        "DecisionReport",
        || {
            let ProcedureReportBody::DecisionTheoretic(report) = stopping
                .report(&ProcedureReportRequest::DecisionTheoretic { truth: vec![0.4, 0.7] }, &ctx)
                .unwrap()
                .body
            else {
                panic!("decision report");
            };
            vec![
                report.stop_probabilities[0],
                report.expected_enrolled,
                report.decision_probabilities[0],
                report.wrong_decision_probability,
                report.expected_regret,
            ]
        },
        &[
            (1.0, 1e-9),
            (1.0, 1e-9),
            (decide_zero, 1e-9),
            (decide_zero, 1e-9),
            (decide_zero * 0.3, 1e-9),
        ],
        "decision_report_within_1e-9_of_the_closed_form",
    );

    let four =
        declared(fixed_half(), vec![4], OutcomeObservation::COMPLETE, StoppingRule::NoStopping);
    let (alpha, tuning) = (0.5, 2.0);
    let per_cell = alpha / 2.0;
    let mut expected = 0.0;
    for k in 0..=4_u32 {
        for s0 in 0..=k {
            for s1 in 0..=(4 - k) {
                let probability = choose(4, k) / 16.0
                    * choose(k, s0)
                    * 0.5_f64.powi(k as i32)
                    * choose(4 - k, s1)
                    * 0.5_f64.powi((4 - k) as i32);
                let misses = |s: u32, n: u32| {
                    if n == 0 {
                        return false;
                    }
                    let mean = f64::from(s) / f64::from(n);
                    let r = radius(f64::from(n), per_cell, tuning);
                    (mean - r).max(0.0) > 0.5 || (mean + r).min(1.0) < 0.5
                };
                if misses(s0, k) || misses(s1, 4 - k) {
                    expected += probability;
                }
            }
        }
    }
    score(
        "exclusion",
        "adaptive_inference.procedure_anytime_exclusion",
        "adaptive_inference.procedure_anytime_exclusion.values.1",
        "four_units_fixed_half_alpha_0_5",
        "AnytimeExclusion",
        || {
            let ProcedureReportBody::AnytimeValid { exclusion_probability, .. } = four
                .report(
                    &ProcedureReportRequest::AnytimeValid {
                        alpha,
                        tuning_samples: tuning,
                        observed: None,
                        truth: Some(vec![0.5, 0.5]),
                    },
                    &ctx,
                )
                .unwrap()
                .body
            else {
                panic!("anytime exclusion");
            };
            let ProcedureReportBody::AnytimeValid { report, .. } = four
                .report(
                    &ProcedureReportRequest::AnytimeValid {
                        alpha: 0.2,
                        tuning_samples: 5.0,
                        observed: Some(vec![3, 1, 0, 0]),
                        truth: None,
                    },
                    &ctx,
                )
                .unwrap()
                .body
            else {
                panic!("anytime bound");
            };
            vec![exclusion_probability.unwrap(), report.unwrap().bounds[0].upper]
        },
        &[(expected, 1e-12), ((0.75 + radius(4.0, 0.1, 5.0)).min(1.0), 1e-15)],
        "exclusion_probability_and_bound_within_the_fixture_tolerance",
    );

    let theta: [f64; 2] = [0.4, 0.6];
    let (mut upper, mut lower, mut undefined) = (0.0, 0.0, 0.0);
    for k in 0..=4_u32 {
        for s0 in 0..=k {
            for s1 in 0..=(4 - k) {
                let probability = choose(4, k) / 16.0
                    * choose(k, s0)
                    * theta[0].powi(s0 as i32)
                    * (1.0 - theta[0]).powi((k - s0) as i32)
                    * choose(4 - k, s1)
                    * theta[1].powi(s1 as i32)
                    * (1.0 - theta[1]).powi((4 - k - s1) as i32);
                if k == 0 || k == 4 {
                    undefined += probability;
                    continue;
                }
                let estimate = f64::from(s1) / f64::from(4 - k) - f64::from(s0) / f64::from(k);
                if estimate >= 0.5 - 1e-12 {
                    upper += probability;
                }
                if estimate <= 0.5 + 1e-12 {
                    lower += probability;
                }
            }
        }
    }
    score(
        "ordering",
        "adaptive_inference.procedure_ordered_p_value",
        "adaptive_inference.procedure_ordered_p_value.values.1",
        "four_units_contrast_0_2",
        "OrderedPValue",
        || {
            let ProcedureReportBody::FixedSample { ordering, .. } = four
                .report(
                    &ProcedureReportRequest::FixedSample {
                        truth: theta.to_vec(),
                        plus: 1,
                        minus: 0,
                        observed: Some(ObservedTerminal {
                            look: 0,
                            rule_stopped: false,
                            decision: None,
                            estimate: 0.5,
                        }),
                    },
                    &ctx,
                )
                .unwrap()
                .body
            else {
                panic!("ordering report");
            };
            let ordering = ordering.unwrap();
            vec![ordering.upper, ordering.lower, ordering.undefined_mass]
        },
        &[(upper + undefined, 1e-12), (lower + undefined, 1e-12), (undefined, 1e-12)],
        "ordering_tails_within_1e-12_of_the_binomial_enumeration",
    );

    let greedy = declared(
        AssignmentRule::EpsilonGreedy { epsilon: 0.4, prior: BetaPrior::UNIFORM },
        vec![2; 15],
        OutcomeObservation::COMPLETE,
        StoppingRule::NoStopping,
    );
    let request = SimulationRequest {
        replications: 600,
        seed: 0x5EED_0001,
        estimand: Estimand::Contrast { plus: 1, minus: 0 },
        scheme: WeightScheme::Uniform,
        outcome_prior: OutcomeModelPrior { mean: 0.5, strength: 2.0 },
        probability_floor: 0.01,
    };
    score(
        "weighting",
        "adaptive_inference.procedure_weighting_simulation",
        "adaptive_inference.procedure_weighting_simulation.values.1",
        "epsilon_greedy_0_4_contrast_0_2_seed_5eed0001",
        "WeightingSimulation",
        || {
            let report = greedy.simulate(&[0.4, 0.6], &request, &ctx).unwrap();
            let summary = report.law.summarize(0.2, 1.96).unwrap();
            vec![
                report.law.mean_enrolled(),
                summary.bias.abs() / summary.monte_carlo_standard_error,
            ]
        },
        &[(30.0, 1e-12), (0.0, 4.0)],
        "enrolled_horizon_and_bias_within_four_monte_carlo_standard_errors",
    );
}
