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
use common::calibration::{Construction, CoverageTally, RecordKey, ScopeFacts};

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
    for returned in [compute()] {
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

#[doc = "antecedent-calibration-group 1998 once"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_bayesian_martingale_gap adaptive_inference.procedure_bayesian_martingale_gap.values.1 cov.martingale_gap.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.gap"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_decision_report adaptive_inference.procedure_decision_report.values.1 cov.decision_report.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.decision"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_anytime_exclusion adaptive_inference.procedure_anytime_exclusion.values.1 cov.anytime_exclusion.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.exclusion"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_ordered_p_value adaptive_inference.procedure_ordered_p_value.values.1 cov.ordered_p_value.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.ordering"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.procedure_weighting_simulation adaptive_inference.procedure_weighting_simulation.values.1 cov.weighting_simulation.not_applicable.frequentist.none.l95.adaptive_procedure_matches_the_fixture.v2_validation_not_applicable.weighting"]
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
    let unit = "adaptive_inference.unsupported_guarantees";
    let n = common::calibration::grid_n(200);
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "posterior_quantile" }, LEVEL)
            .measures("capability", unit)
            .for_product("adaptive_inference.unsupported_guarantees.thompson_credible_interval");
    let runs = common::calibration::map_replicates(common::calibration::n_sim(), |replicate| {
        let seed = common::calibration::grid_seed(0x7b_0000 + replicate);
        // The truth stream is its own tagged stream: it never shares a coordinate with the
        // assignment or outcome stream of the procedure.
        let mut prior = common::calibration::uniform(seed, 2);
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

#[doc = "antecedent-calibration-group 2354 grid"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.unsupported_guarantees adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_prior_predictive_stop_090_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn thompson_posterior_prior_predictive_stop_090_l95() {
    prior_predictive_design(
        "thompson_posterior_prior_predictive_stop_090_l95",
        "two_bernoulli_arms_truth_from_uniform_prior_thompson_posterior_probability_stop_0.90",
        0.90,
    );
}

#[doc = "antecedent-calibration-group 2355 grid"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.unsupported_guarantees adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_prior_predictive_stop_095_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn thompson_posterior_prior_predictive_stop_095_l95() {
    prior_predictive_design(
        "thompson_posterior_prior_predictive_stop_095_l95",
        "two_bernoulli_arms_truth_from_uniform_prior_thompson_posterior_probability_stop_0.95",
        0.95,
    );
}

#[doc = "antecedent-calibration-group 2356 grid"]
#[doc = "antecedent-calibration-assay capability:adaptive_inference.unsupported_guarantees adaptive_inference.unsupported_guarantees.thompson_credible_interval cov.adaptive_experiment_contrast.not_applicable.bayesian.posterior_quantile.l95.thompson_posterior_prior_predictive_stop_099_boundary_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn thompson_posterior_prior_predictive_stop_099_boundary_l95() {
    prior_predictive_design(
        "thompson_posterior_prior_predictive_stop_099_boundary_l95",
        "two_bernoulli_arms_truth_from_uniform_prior_thompson_posterior_probability_stop_0.99",
        0.99,
    );
}
