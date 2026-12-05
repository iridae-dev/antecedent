//! Numerical agreement of the adaptive-procedure fixtures with their closed forms.
//!
//! Each record is the cited case in `adaptive_procedure_uncertainty_oracle.rs`: a hand
//! probability, an enumerated binomial tail, or a Monte Carlo band on one seeded design.
//! These are not coverage studies over a range of procedures.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::{AdaptiveProcedure, ProcedureReportBody, ProcedureReportRequest};
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AssignmentRule, BetaPrior, Estimand, ExposureModel, FinalSelection, ObservedTerminal,
    OutcomeModelPrior, OutcomeObservation, ProcedureDeclaration, SimulationRequest, StoppingRule,
    WeightScheme,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const TEST: &str = "adaptive_procedure_matches_the_fixture";

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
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
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture(criterion);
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

#[allow(
    clippy::cast_possible_wrap,
    reason = "The reference counts and exponents are bounded by the generated fixture."
)]
#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 1998 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_bayesian_martingale_gap adaptive_inference.procedure_bayesian_martingale_gap.values.1 cov.martingale_gap.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.gap"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_decision_report adaptive_inference.procedure_decision_report.values.1 cov.decision_report.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.decision"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_anytime_exclusion adaptive_inference.procedure_anytime_exclusion.values.1 cov.anytime_exclusion.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.exclusion"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_ordered_p_value adaptive_inference.procedure_ordered_p_value.values.1 cov.ordered_p_value.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.ordering"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_weighting_simulation adaptive_inference.procedure_weighting_simulation.values.1 cov.weighting_simulation.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.weighting"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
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
        "propagation_chain.adaptive_bayesian_martingale_gap",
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
        "propagation_chain.adaptive_decision_report",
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
        "propagation_chain.adaptive_anytime_exclusion",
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
        "propagation_chain.adaptive_ordered_p_value",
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
        "propagation_chain.adaptive_weighting_simulation",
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

// ---------------------------------------------------------------------------------------------
// Simulation-based calibration of the adaptive-procedure posterior report.
//
// The derived whole-procedure report for a Beta-Bernoulli procedure states a credible interval
// whose reading is "calibrated under the prior predictive of the whole procedure, stopping rule
// included": the truth is drawn from the prior, the data are generated by two-arm Beta-Bernoulli
// Thompson sampling run to its data-dependent end (looks at half and at all of `n`, stopping when
// the posterior probability that an arm is best exceeds the threshold), and the equal-tailed
// credible interval of the treatment arm at the stopping look is scored against the drawn truth.
// ---------------------------------------------------------------------------------------------

/// Two-arm Beta-Bernoulli Thompson sampling run to its data-dependent end against `truth`,
/// declared as the adaptive experiment it produced: looks at half and at all of `n`, stopping when
/// the posterior probability that an arm is best exceeds `stop_probability`.
fn thompson_declaration(
    truth: [f64; 2],
    n: usize,
    stop_probability: f64,
    seed: u64,
) -> antecedent::analysis::adaptive_inference::AdaptiveDesignDeclaration {
    use antecedent::analysis::adaptive_inference::{
        AdaptiveDesignDeclaration, AssignmentFamily, DelayMechanism, InterimAnalysis,
        MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch, ProcedureCell,
        StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
    };
    use antecedent_core::{CausalRng, SemanticDigest};
    use antecedent_stats::adaptive_inference::{BetaPosterior, best_arm_probabilities};
    let mut rng = CausalRng::from_seed(seed);
    let mut counts = [[0_u64; 2]; 2];
    let (mut arms, mut rows, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    let (mut reached, mut stopped) = (Vec::new(), false);
    let posteriors = |counts: &[[u64; 2]; 2]| {
        [0, 1].map(|a| BetaPosterior::from_counts(1.0, 1.0, counts[a][0], counts[a][1]).unwrap())
    };
    for unit in 0..n {
        let best = best_arm_probabilities(&posteriors(&counts), &|| false).unwrap();
        let sum = best[0] + best[1];
        let e = [best[0] / sum, best[1] / sum];
        let arm = usize::from(rng.next_f64() >= e[0]);
        let success = rng.next_f64() < truth[arm];
        counts[arm][usize::from(!success)] += 1;
        arms.push(u32::try_from(arm).unwrap());
        rows.push(e.to_vec());
        outcomes.push(vec![f64::from(u8::from(success))]);
        if [n / 2, n].contains(&(unit + 1)) {
            reached.push(unit + 1);
            let at_look = best_arm_probabilities(&posteriors(&counts), &|| false).unwrap();
            if at_look.iter().copied().fold(0.0, f64::max) > stop_probability {
                stopped = true;
                break;
            }
        }
    }
    let looks = reached
        .iter()
        .map(|&size| InterimAnalysis {
            units_enrolled: u32::try_from(size).unwrap(),
            information_fraction: size as f64 / n as f64,
        })
        .collect();
    let available_at_look = (0..arms.len())
        .map(|unit| {
            Some(u32::try_from(reached.iter().position(|&size| unit < size).unwrap()).unwrap())
        })
        .collect();
    AdaptiveDesignDeclaration {
        label: "thompson".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::ThompsonBetaBernoulli,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::FixedInterimLooks,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: arms.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([8; 32]),
        }]),
        assignment_probabilities: Some(rows),
        exposure: Some(arms),
        availability: Some(OutcomeAvailability {
            available_at_look,
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(looks),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::PosteriorProbabilityBest { threshold: stop_probability },
            ended_by_rule: stopped,
        }),
        probability_floor: 1e-6,
    }
}

/// One design: the truth of each replicate is a draw from the uniform prior, the procedure runs to
/// its stopping look, and the compiled adaptive interval of the treatment arm is scored against it.
fn prior_predictive_design(test: &'static str, dgp: &'static str, stop_probability: f64) {
    use antecedent::Study;
    use antecedent::analysis::adaptive_inference::{AdaptiveInferenceSession, AdaptiveRequest};
    let unit = "design_based.adaptive_result_interval";
    let n = common::measurement::grid_n(200);
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "posterior_quantile" }, LEVEL)
            .measures("capability", unit)
            .for_product("adaptive_inference.unsupported_guarantees.thompson_credible_interval");
    let runs = common::measurement::map_replicates(common::measurement::n_sim(), |replicate| {
        let seed = common::measurement::grid_seed(0x7b_0000 + replicate);
        // The truth stream is its own tagged stream: it never shares a coordinate with the
        // assignment or outcome stream of the procedure.
        let mut prior = common::measurement::uniform(seed, 2);
        let truth = [prior(), prior()];
        let declaration = thompson_declaration(truth, n, stop_probability, seed);
        let look = u32::try_from(declaration.interim_analyses.as_ref()?.len() - 1).ok()?;
        let session = AdaptiveInferenceSession::prepare(declaration).ok()?;
        let request =
            AdaptiveRequest::BayesianPosterior { look, prior_alpha: 1.0, prior_beta: 1.0 };
        let ctx = ExecutionContext::for_tests(seed);
        let run = Study::compile_adaptive_interval(&session, request, "thompson")
            .ok()?
            .execute(&ctx)
            .ok()?;
        let scalar = run.measured.report().scalars.first()?;
        Some((scalar.lower, scalar.upper, truth[1], scalar.calibration.basis.clone()?))
    });
    for run in runs {
        let Some((lower, upper, truth, basis)) = run else {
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
            // The claim's sample size is the planned horizon, not the realized stopping count.
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: basis.scope.replicates_ok,
                posterior_draws: basis.scope.posterior_draws,
                unidentified_mass: basis.scope.unidentified_mass,
            },
            if key.validation.is_empty() { "unknown" } else { &key.validation },
        );
        tally.record(Some((lower, upper)), truth);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2354 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_prior_predictive_stop_090_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn thompson_posterior_prior_predictive_stop_090_l95() {
    prior_predictive_design(
        "thompson_posterior_prior_predictive_stop_090_l95",
        "two_bernoulli_arms_truth_from_uniform_prior_thompson_posterior_probability_stop_0.90",
        0.90,
    );
}

#[doc = "antecedent-measurement-group 2355 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_prior_predictive_stop_095_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn thompson_posterior_prior_predictive_stop_095_l95() {
    prior_predictive_design(
        "thompson_posterior_prior_predictive_stop_095_l95",
        "two_bernoulli_arms_truth_from_uniform_prior_thompson_posterior_probability_stop_0.95",
        0.95,
    );
}

#[doc = "antecedent-measurement-group 2356 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_prior_predictive_stop_099_boundary_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn thompson_posterior_prior_predictive_stop_099_boundary_l95() {
    prior_predictive_design(
        "thompson_posterior_prior_predictive_stop_099_boundary_l95",
        "two_bernoulli_arms_truth_from_uniform_prior_thompson_posterior_probability_stop_0.99",
        0.99,
    );
}

// ---------------------------------------------------------------------------------------------
// Whole-procedure coverage of the compiled adaptive intervals at fixed truths.
//
// Each design runs one adaptive procedure to its data-dependent end against a fixed true value,
// declares the experiment it produced, and scores the interval the compiled adaptive route
// publishes against that truth. The truth is the design's own: never the estimator under test.
// The record's construction is the one the fixed-truth design measures: the fixed-truth
// functional of the credible interval, and the stopped or time-uniform dependence of the
// weighted and sequence intervals, whatever protocol tag the route's key carries.
// ---------------------------------------------------------------------------------------------

use antecedent::analysis::adaptive_inference::{
    AdaptiveDesignDeclaration as FixedTruthDeclaration, AdaptiveInferenceSession as FixedSession,
    AdaptiveRequest as FixedRequest, AssignmentFamily as FixedFamily, DelayMechanism as FixedDelay,
    InterimAnalysis as FixedLook, MonitoringStrategy as FixedMonitoring,
    OutcomeAvailability as FixedAvailability, OutcomeStructure as FixedOutcome,
    PolicyEpoch as FixedEpoch, ProcedureCell as FixedCell, StoppingRuleDeclaration as FixedRule,
    StoppingRuleKind as FixedRuleKind, StoppingSpec as FixedSpec,
};

const FIXED_TRUTH_UNIT: &str = "design_based.adaptive_result_interval";
const STOP_PROBABILITY: f64 = 0.95;
const WEIGHTED_FLOOR: f64 = 0.01;
const THOMPSON_ESTIMATOR: &str = "adaptive.thompson_beta_bernoulli.posterior";
const THOMPSON_FIXED_TRUTH_FUNCTIONAL: &str = "arm_success_probability:treatment@fixed_truth";
const WEIGHTED_ESTIMATOR: &str = "adaptive.epsilon_greedy.weighted_aipw";
const SEQUENCE_ESTIMATOR: &str = "adaptive.epsilon_greedy.confidence_sequence";
const CONTRAST_FUNCTIONAL: &str = "arm_contrast:treatment_minus_control";
const ARM_MEAN_FUNCTIONAL: &str = "arm_mean:treatment";
const STOPPED_DEPENDENCE: &str = "adaptive_assignment_stopped_by_posterior_rule";
const FINAL_DEPENDENCE: &str = "adaptive_assignment_final_analysis_repeated_measures";
const TIME_UNIFORM_DEPENDENCE: &str = "adaptive_assignment_time_uniform_all_looks";

/// Bind the route's key to the record's construction: the key as the route published it, with the
/// estimator, functional and dependence of the design that was measured.
macro_rules! bind_fixed_truth {
    ($tally:expr, $basis:ident, $n:expr, $estimator:expr, $functional:expr, $dependence:expr) => {{
        let key = $basis.key;
        $tally.bind_validation(
            &Construction {
                query: key.query,
                graph_class: key.graph_class,
                structure: key.structure,
                modality: key.modality,
                inference: key.inference,
                estimator: $estimator.into(),
                interval_method: key.interval_method,
                se_kind: key.se_kind,
                dependence: $dependence.into(),
                posterior: key.posterior,
                functional: $functional.into(),
                identification: key.identification,
                reported_level: key.level,
                unit: Some(format!("capability\t{FIXED_TRUTH_UNIT}")),
            },
            // The claim's sample size is the planned horizon, not the realized stopping count.
            ScopeFacts {
                row_count: $n as u64,
                replicates_ok: $basis.scope.replicates_ok,
                posterior_draws: $basis.scope.posterior_draws,
                unidentified_mass: $basis.scope.unidentified_mass,
            },
            if key.validation.is_empty() { "unknown" } else { &key.validation },
        );
    }};
}

/// Posterior probability that each arm is best, from the visible outcomes of a Bernoulli trial.
fn best_arm_after(assigned: &[usize], outcomes: &[Vec<f64>], visible: usize) -> Vec<f64> {
    use antecedent_stats::adaptive_inference::{BetaPosterior, best_arm_probabilities};
    let mut counts = [[0_u64; 2]; 2];
    for (arm, y) in assigned[..visible].iter().zip(&outcomes[..visible]) {
        counts[*arm][usize::from(y[0] <= 0.5)] += 1;
    }
    let posteriors =
        [0, 1].map(|a| BetaPosterior::from_counts(1.0, 1.0, counts[a][0], counts[a][1]).unwrap());
    best_arm_probabilities(&posteriors, &|| false).unwrap()
}

/// One epsilon-greedy trial run to its data-dependent end.
struct EpsilonTrial {
    assigned: Vec<usize>,
    probabilities: Vec<Vec<f64>>,
    outcomes: Vec<Vec<f64>>,
    reached: Vec<usize>,
    stopped: bool,
}

/// Epsilon-greedy whole procedure with a posterior-probability stopping rule evaluated at looks
/// at half and all of `n`. `lag` units must pass before an outcome is visible to the policy and
/// to the looks. `measurements > 1` makes each unit a subject with that many repeated
/// measurements and a random intercept, analysed once at the end.
fn epsilon_greedy_trial(
    truth: [f64; 2],
    epsilon: f64,
    n: usize,
    lag: usize,
    measurements: usize,
    seed: u64,
) -> EpsilonTrial {
    let mut next = common::measurement::uniform(seed, 2);
    let mut normal = common::measurement::gaussian(seed ^ 0x5eed);
    let mut trial = EpsilonTrial {
        assigned: Vec::new(),
        probabilities: Vec::new(),
        outcomes: Vec::new(),
        reached: Vec::new(),
        stopped: false,
    };
    for unit in 0..n {
        // Only outcomes `lag` units old are visible to the policy.
        let visible = unit.saturating_sub(lag);
        let (mut sum, mut count) = ([0.0_f64; 2], [0.0_f64; 2]);
        for (arm, y) in trial.assigned[..visible].iter().zip(&trial.outcomes[..visible]) {
            sum[*arm] += y.iter().sum::<f64>() / y.len() as f64;
            count[*arm] += 1.0;
        }
        let means = [0, 1].map(|a| if count[a] > 0.0 { sum[a] / count[a] } else { 0.5 });
        let mut e = [epsilon / 2.0; 2];
        if (means[0] - means[1]).abs() < f64::EPSILON {
            e = [0.5, 0.5];
        } else {
            e[usize::from(means[1] > means[0])] += 1.0 - epsilon;
        }
        let arm = usize::from(next() >= e[0]);
        let outcome: Vec<f64> = if measurements > 1 {
            let intercept = 0.3 * normal();
            (0..measurements).map(|_| truth[arm] + intercept + 0.5 * normal()).collect()
        } else {
            vec![f64::from(u8::from(next() < truth[arm]))]
        };
        trial.assigned.push(arm);
        trial.probabilities.push(e.to_vec());
        trial.outcomes.push(outcome);
        if [n / 2, n].contains(&(unit + 1)) && measurements == 1 {
            trial.reached.push(unit + 1);
            // Stop when the visible data make the posterior probability that an arm is best
            // exceed the rule's threshold (Bernoulli outcomes).
            let visible_now = (unit + 1).saturating_sub(lag);
            let best = best_arm_after(&trial.assigned, &trial.outcomes, visible_now);
            if best.iter().copied().fold(0.0, f64::max) > STOP_PROBABILITY {
                trial.stopped = true;
                break;
            }
        }
    }
    if measurements > 1 {
        trial.reached.push(n);
    }
    trial
}

/// The experiment an epsilon-greedy trial produced, read at `looks` (units enrolled at each
/// analysis), with each outcome available from the first look at which `lag` further units had
/// been enrolled.
fn epsilon_declaration(
    trial: &EpsilonTrial,
    n: usize,
    looks: &[usize],
    lag: usize,
    repeated: bool,
) -> FixedTruthDeclaration {
    use antecedent_core::SemanticDigest;
    let arms: Vec<u32> = trial.assigned.iter().map(|&a| u32::try_from(a).unwrap()).collect();
    let mut available_at_look = Vec::new();
    let mut outcomes = Vec::new();
    for (unit, outcome) in trial.outcomes.iter().enumerate() {
        let first = looks.iter().position(|&size| unit + lag < size);
        available_at_look.push(first.map(|look| u32::try_from(look).unwrap()));
        outcomes.push(if first.is_some() { outcome.clone() } else { Vec::new() });
    }
    let (cell, rule) = if repeated {
        (
            FixedCell {
                assignment: FixedFamily::EpsilonGreedy,
                outcome: FixedOutcome::RepeatedMeasures,
                monitoring: FixedMonitoring::FinalAnalysisOnly,
                stopping: FixedRuleKind::NoStopping,
            },
            FixedRule {
                kind: FixedRuleKind::NoStopping,
                spec: FixedSpec::NoStopping,
                ended_by_rule: false,
            },
        )
    } else {
        (
            FixedCell {
                assignment: FixedFamily::EpsilonGreedy,
                outcome: FixedOutcome::SingleOutcome,
                monitoring: FixedMonitoring::FixedInterimLooks,
                stopping: FixedRuleKind::Efficacy,
            },
            FixedRule {
                kind: FixedRuleKind::Efficacy,
                spec: FixedSpec::PosteriorProbabilityBest { threshold: STOP_PROBABILITY },
                ended_by_rule: trial.stopped,
            },
        )
    };
    FixedTruthDeclaration {
        label: "epsilon_greedy".to_owned(),
        cell,
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: arms.clone(),
        policy_history: Some(vec![FixedEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([9; 32]),
        }]),
        assignment_probabilities: Some(trial.probabilities.clone()),
        exposure: Some(arms),
        availability: Some(FixedAvailability {
            available_at_look,
            delay: if lag > 0 {
                FixedDelay::IgnorableAdministrative
            } else {
                FixedDelay::Immediate
            },
        }),
        outcomes,
        interim_analyses: Some(
            looks
                .iter()
                .map(|&size| FixedLook {
                    units_enrolled: u32::try_from(size).unwrap(),
                    information_fraction: size as f64 / n as f64,
                })
                .collect(),
        ),
        stopping_rule: Some(rule),
        probability_floor: WEIGHTED_FLOOR,
    }
}

/// One Thompson design at a fixed truth: the compiled credible interval of the treatment arm at
/// the stopping look, scored against the fixed true success probability.
fn thompson_fixed_truth_design(
    test: &'static str,
    dgp: &'static str,
    truth: [f64; 2],
    measured: [Option<f64>; 3],
) {
    use antecedent::Study;
    let n = common::measurement::grid_n(200);
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "posterior_quantile" }, LEVEL)
            .measures("capability", FIXED_TRUTH_UNIT)
            .for_product("adaptive_inference.unsupported_guarantees.thompson_credible_interval");
    let runs = common::measurement::map_replicates(common::measurement::n_sim(), |replicate| {
        let seed = common::measurement::grid_seed(0x7a_0000 + replicate);
        let declaration = thompson_declaration(truth, n, STOP_PROBABILITY, seed);
        let look = u32::try_from(declaration.interim_analyses.as_ref()?.len() - 1).ok()?;
        let session = FixedSession::prepare(declaration).ok()?;
        let request = FixedRequest::BayesianPosterior { look, prior_alpha: 1.0, prior_beta: 1.0 };
        let ctx = ExecutionContext::for_tests(seed);
        let run = Study::compile_adaptive_interval(&session, request, "thompson")
            .ok()?
            .execute(&ctx)
            .ok()?;
        let scalar = run.measured.report().scalars.first()?;
        Some((scalar.lower, scalar.upper, scalar.calibration.basis.clone()?))
    });
    for run in runs {
        let Some((lower, upper, basis)) = run else {
            tally.skip();
            continue;
        };
        // A fixed-truth design is not the public interval's key: the credible interval is
        // supported by its prior-predictive records, and the equal-arms boundary stays off it.
        bind_fixed_truth!(
            tally,
            basis,
            n,
            THOMPSON_ESTIMATOR,
            THOMPSON_FIXED_TRUTH_FUNCTIONAL,
            STOPPED_DEPENDENCE
        );
        tally.record(Some((lower, upper)), truth[1]);
    }
    tally.assert_boundary_at(measured);
}

#[doc = "antecedent-measurement-group 2369 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_whole_procedure_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn thompson_posterior_whole_procedure_l95() {
    thompson_fixed_truth_design(
        "thompson_posterior_whole_procedure_l95",
        "two_bernoulli_arms_0.3_0.5_thompson_uniform_prior_posterior_probability_stop",
        [0.3, 0.5],
        [None; 3],
    );
}

#[doc = "antecedent-measurement-group 2370 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_equal_arms_boundary_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn thompson_posterior_equal_arms_boundary_l95() {
    thompson_fixed_truth_design(
        "thompson_posterior_equal_arms_boundary_l95",
        "two_bernoulli_arms_0.5_0.5_thompson_uniform_prior_posterior_probability_stop",
        [0.5, 0.5],
        // The posterior is exact under its prior, and the prior-predictive suite measures
        // that; at the fixed true value 0.5 the posterior-probability stopping rule selects
        // on the arm-1 mean, which a pointwise frequentist level does not cover.
        [None, Some(0.921), Some(0.912)],
    );
}

#[doc = "antecedent-measurement-group 2371 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_large_gap_boundary_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn thompson_posterior_large_gap_boundary_l95() {
    thompson_fixed_truth_design(
        "thompson_posterior_large_gap_boundary_l95",
        "two_bernoulli_arms_0.05_0.95_thompson_uniform_prior_posterior_probability_stop",
        [0.05, 0.95],
        [None; 3],
    );
}

/// One epsilon-greedy design: the compiled adaptively weighted contrast of the treatment arm
/// against the control at the last look the procedure reached, scored against the true contrast.
#[allow(
    clippy::too_many_arguments,
    reason = "one weighted design per call: truth, exploration, lag, measurements, size and measured levels"
)]
fn weighted_fixed_truth_design(
    test: &'static str,
    dgp: &'static str,
    truth: [f64; 2],
    epsilon: f64,
    lag: usize,
    measurements: usize,
    base: usize,
    measured: [Option<f64>; 3],
) {
    use antecedent::Study;
    let n = common::measurement::grid_n(base);
    let repeated = measurements > 1;
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "analytic_se" }, LEVEL)
            .measures("capability", FIXED_TRUTH_UNIT)
            .for_product("adaptive_inference.unsupported_guarantees.weighted_contrast_interval");
    let runs = common::measurement::map_replicates(common::measurement::n_sim(), |replicate| {
        let seed = common::measurement::grid_seed(0x7b_0000 + replicate);
        let trial = epsilon_greedy_trial(truth, epsilon, n, lag, measurements, seed);
        // The analysis sees the outcomes visible at the stopping look.
        let visible = trial.assigned.len().saturating_sub(lag);
        if visible < 2 {
            return None;
        }
        let declaration = epsilon_declaration(&trial, n, &trial.reached, lag, repeated);
        let look = u32::try_from(declaration.interim_analyses.as_ref()?.len() - 1).ok()?;
        let session = FixedSession::prepare(declaration).ok()?;
        let request = FixedRequest::AdaptiveWeighting {
            look,
            plus_arm: 1,
            minus_arm: Some(0),
            scheme: "variance_stabilizing".to_owned(),
            prior_mean: 0.5,
            prior_strength: 1.0,
            size_weighted: false,
        };
        let ctx = ExecutionContext::for_tests(seed);
        let run = Study::compile_adaptive_interval(&session, request, "epsilon_greedy")
            .ok()?
            .execute(&ctx)
            .ok()?;
        let scalar = run.measured.report().scalars.first()?;
        Some((scalar.lower, scalar.upper, scalar.calibration.basis.clone()?))
    });
    for run in runs {
        let Some((lower, upper, basis)) = run else {
            tally.skip();
            continue;
        };
        // Repeated measures with a final analysis never stops, so it must not share a key with
        // the stopped designs.
        bind_fixed_truth!(
            tally,
            basis,
            n,
            WEIGHTED_ESTIMATOR,
            CONTRAST_FUNCTIONAL,
            if repeated { FINAL_DEPENDENCE } else { STOPPED_DEPENDENCE }
        );
        tally.record(Some((lower, upper)), truth[1] - truth[0]);
    }
    tally.assert_boundary_at(measured);
}

#[doc = "antecedent-measurement-group 2372 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.stopped_wald_interval cov.adaptive_experiment_contrast.not_applicable.frequentist.analytic_se.l95.epsilon_greedy_weighted_contrast_whole_procedure_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn epsilon_greedy_weighted_contrast_whole_procedure_l95() {
    weighted_fixed_truth_design(
        "epsilon_greedy_weighted_contrast_whole_procedure_l95",
        "two_bernoulli_arms_0.4_0.6_epsilon_greedy_0.3_posterior_probability_stop",
        [0.4, 0.6],
        0.3,
        0,
        1,
        200,
        // The Wald interval is read at a data-dependent stopping look.
        [Some(0.901), Some(0.927), None],
    );
}

#[doc = "antecedent-measurement-group 2373 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.stopped_wald_interval cov.adaptive_experiment_contrast.not_applicable.frequentist.analytic_se.l95.epsilon_greedy_weighted_contrast_thin_exploration_boundary_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn epsilon_greedy_weighted_contrast_thin_exploration_boundary_l95() {
    weighted_fixed_truth_design(
        "epsilon_greedy_weighted_contrast_thin_exploration_boundary_l95",
        "two_bernoulli_arms_0.4_0.6_epsilon_greedy_0.05_posterior_probability_stop",
        [0.4, 0.6],
        0.05,
        0,
        1,
        200,
        // The minority arm explores a handful of units, so the weighted scores are heavy-tailed.
        [Some(0.739), Some(0.808), Some(0.885)],
    );
}

#[doc = "antecedent-measurement-group 2374 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.stopped_wald_interval cov.adaptive_experiment_contrast.not_applicable.frequentist.analytic_se.l95.epsilon_greedy_weighted_contrast_delayed_outcomes_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn epsilon_greedy_weighted_contrast_delayed_outcomes_l95() {
    weighted_fixed_truth_design(
        "epsilon_greedy_weighted_contrast_delayed_outcomes_l95",
        "two_bernoulli_arms_0.4_0.6_epsilon_greedy_0.3_lag_10_posterior_probability_stop",
        [0.4, 0.6],
        0.3,
        10,
        1,
        200,
        [Some(0.906), Some(0.935), None],
    );
}

#[doc = "antecedent-measurement-group 2375 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.weighted_contrast cov.adaptive_experiment_contrast.not_applicable.frequentist.analytic_se.l95.epsilon_greedy_repeated_measures_weighted_contrast_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn epsilon_greedy_repeated_measures_weighted_contrast_l95() {
    weighted_fixed_truth_design(
        "epsilon_greedy_repeated_measures_weighted_contrast_l95",
        "three_measurements_per_subject_random_intercept_sd_0.3_noise_sd_0.5_epsilon_greedy_0.3",
        [0.0, 0.4],
        0.3,
        0,
        3,
        600,
        [None; 3],
    );
}

/// The time-uniform interval of the second arm's mean or of the contrast, read through the
/// compiled route at every look of the trial (about ten, and the end): a replicate that misses at
/// any look reports an interval that excludes the truth, otherwise the interval of the last
/// look. The claim is a floor: the sequence is conservative by construction.
fn sequence_fixed_truth_design(test: &'static str, dgp: &'static str, contrast: bool) {
    use antecedent::Study;
    let n = common::measurement::grid_n(400);
    let truth = [0.4, 0.6];
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "confidence_sequence" }, LEVEL)
            .measures("capability", FIXED_TRUTH_UNIT)
            .for_product("adaptive_inference.unsupported_guarantees.confidence_sequence");
    let target = if contrast { truth[1] - truth[0] } else { truth[1] };
    let runs = common::measurement::map_replicates(common::measurement::n_sim(), |replicate| {
        let seed = common::measurement::grid_seed(0x7e_0000 + replicate);
        let trial = epsilon_greedy_trial(truth, 0.3, n, 0, 1, seed);
        let total = trial.assigned.len();
        let step = (total / 10).max(1);
        let looks: Vec<usize> = (1..=total).filter(|at| at % step == 0 || *at == total).collect();
        let declaration = epsilon_declaration(&trial, n, &looks, 0, false);
        let session = FixedSession::prepare(declaration).ok()?;
        let mut missed = false;
        let mut last: Option<(f64, f64)> = None;
        let mut last_basis = None;
        for look in 0..looks.len() {
            let request = FixedRequest::ConfidenceSequence {
                look: u32::try_from(look).ok()?,
                alpha: 0.05,
                tuning_samples: 100.0,
                contrast: contrast.then_some((1, 0)),
            };
            let ctx = ExecutionContext::for_tests(seed);
            // An empty or unbounded sequence refutes the bounded premise: it is a miss.
            let Some(run) = Study::compile_adaptive_interval(&session, request, "sequence")
                .ok()
                .and_then(|compiled| compiled.execute(&ctx).ok())
            else {
                missed = true;
                continue;
            };
            let Some(scalar) = run.measured.report().scalars.first() else {
                missed = true;
                continue;
            };
            if !(scalar.lower <= target && target <= scalar.upper) {
                missed = true;
            }
            last = Some((scalar.lower, scalar.upper));
            last_basis.clone_from(&scalar.calibration.basis);
        }
        let interval = if missed { Some((target + 1.0, target + 2.0)) } else { last };
        Some((interval, last_basis?))
    });
    for run in runs {
        let Some((interval, basis)) = run else {
            tally.skip();
            continue;
        };
        bind_fixed_truth!(
            tally,
            basis,
            n,
            SEQUENCE_ESTIMATOR,
            if contrast { CONTRAST_FUNCTIONAL } else { ARM_MEAN_FUNCTIONAL },
            TIME_UNIFORM_DEPENDENCE
        );
        tally.record(interval, target);
    }
    tally.assert_one_sided(
        common::measurement::CoverageSide::Upper,
        "the true value covered by the time-uniform interval at every one of ten looks and at the end",
    );
}

#[doc = "antecedent-measurement-group 2376 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.confidence_sequence cov.adaptive_experiment_contrast.not_applicable.frequentist.confidence_sequence.l95.anytime_valid_sequence_arm_mean_record_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn anytime_valid_sequence_arm_mean_record_l95() {
    sequence_fixed_truth_design(
        "anytime_valid_sequence_arm_mean_record_l95",
        "two_bernoulli_arms_0.4_0.6_epsilon_greedy_0.3_confidence_sequence_every_look",
        false,
    );
}

#[doc = "antecedent-measurement-group 2377 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_result_interval adaptive_inference.unsupported_guarantees.confidence_sequence cov.adaptive_experiment_contrast.not_applicable.frequentist.confidence_sequence.l95.anytime_valid_sequence_contrast_record_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn anytime_valid_sequence_contrast_record_l95() {
    sequence_fixed_truth_design(
        "anytime_valid_sequence_contrast_record_l95",
        "two_bernoulli_arms_0.4_0.6_epsilon_greedy_0.3_confidence_sequence_contrast_every_look",
        true,
    );
}
