//! Numerical agreement of the adaptive-procedure fixtures with their closed forms.
//!
//! Each record is the cited case in `adaptive_procedure_uncertainty_oracle.rs`: a hand
//! probability, an enumerated binomial tail, or a Monte Carlo band on one seeded design.
//! These are not coverage studies over a range of procedures.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_kernels::{norm_pdf, norm_sf};
use antecedent_stats::adaptive_inference::{
    AssignmentRule, BetaPrior, Estimand, ExposureModel, FinalSelection, ObservedTerminal,
    OutcomeKernel, OutcomeModelPrior, OutcomeObservation, ProcedureDeclaration, ProcedureSpec,
    Sidedness, SimulationRequest, StagewiseLook, StoppingRule, WeightScheme,
    anytime_exclusion_probability, anytime_valid_report, decision_report, enumerate_law,
    ordering_p_values, posterior_mean_gaps, simulate_procedure, stagewise_upper_p_value,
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
    returned: &[f64],
    truth: &[(f64, f64)],
    criterion: &'static str,
) {
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
    assert!(matched, "{label}: {returned:?} vs {truth:?}");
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
        unit: None,
    };
    let scope = ScopeFacts {
        row_count: 1,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let digest: Vec<f64> = returned.to_vec();
    for _ in map_replicates(n_sim(), |_| ()) {
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&digest, matched);
    }
    tally.assert_performance(criterion);
}

fn never() -> bool {
    false
}

fn declaration(assignment: AssignmentRule, enrolment: Vec<u32>) -> ProcedureSpec {
    ProcedureSpec::new(ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        observation: Some(OutcomeObservation::COMPLETE),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(StoppingRule::NoStopping),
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
    let one = ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(fixed_half()),
        enrolment: Some(vec![1]),
        observation: Some(OutcomeObservation {
            lag_looks: 0,
            retain_success: 1.0,
            retain_failure: 0.5,
        }),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(StoppingRule::NoStopping),
        selection: Some(FinalSelection::NoSelection),
    };
    let spec = ProcedureSpec::new(one).unwrap();
    let gaps = posterior_mean_gaps(&spec, &[BetaPrior::UNIFORM; 2], &never).unwrap();
    score(
        "gap",
        "adaptive_inference.procedure_bayesian_martingale_gap",
        "adaptive_inference.procedure_bayesian_martingale_gap.values.1",
        "one_unit_failures_retained_at_one_half",
        "MartingaleGap",
        &[gaps[0].expected_posterior_mean, gaps[0].gap],
        &[(25.0 / 48.0, 1e-12), (1.0 / 48.0, 1e-12)],
        "posterior_mean_and_gap_within_1e-12_of_the_hand_values",
    );

    let stopping = ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(fixed_half()),
        enrolment: Some(vec![1, 1]),
        observation: Some(OutcomeObservation::COMPLETE),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(StoppingRule::PosteriorExpectedLoss {
            loss_threshold: 0.1,
            prior: BetaPrior::UNIFORM,
        }),
        selection: Some(FinalSelection::NoSelection),
    };
    let spec = ProcedureSpec::new(stopping).unwrap();
    let report = decision_report(&spec, &[0.4, 0.7], &never).unwrap();
    let decide_zero = 0.5 * 0.4 + 0.5 * (1.0 - 0.7);
    score(
        "decision",
        "adaptive_inference.procedure_decision_report",
        "adaptive_inference.procedure_decision_report.values.1",
        "expected_loss_threshold_0_1_truth_0_4_0_7",
        "DecisionReport",
        &[
            report.stop_probabilities[0],
            report.expected_enrolled,
            report.decision_probabilities[0],
            report.wrong_decision_probability,
            report.expected_regret,
        ],
        &[
            (1.0, 1e-9),
            (1.0, 1e-9),
            (decide_zero, 1e-9),
            (decide_zero, 1e-9),
            (decide_zero * 0.3, 1e-9),
        ],
        "decision_report_within_1e-9_of_the_closed_form",
    );

    let spec = declaration(fixed_half(), vec![4]);
    let (alpha, tuning) = (0.5, 2.0);
    let value = anytime_exclusion_probability(&spec, &[0.5, 0.5], alpha, tuning, &never).unwrap();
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
    let report =
        anytime_valid_report(&declaration(fixed_half(), vec![4]), &[3, 1, 0, 0], 0.2, 5.0).unwrap();
    score(
        "exclusion",
        "adaptive_inference.procedure_anytime_exclusion",
        "adaptive_inference.procedure_anytime_exclusion.values.1",
        "four_units_fixed_half_alpha_0_5",
        "AnytimeExclusion",
        &[value, report.bounds[0].upper],
        &[(expected, 1e-12), ((0.75 + radius(4.0, 0.1, 5.0)).min(1.0), 1e-15)],
        "exclusion_probability_and_bound_within_the_fixture_tolerance",
    );

    let spec = declaration(fixed_half(), vec![4]);
    let theta = [0.4, 0.6];
    let law = enumerate_law(
        &spec,
        &OutcomeKernel::Fixed { success_probabilities: theta.to_vec() },
        &never,
    )
    .unwrap();
    let observed = ObservedTerminal { look: 0, rule_stopped: false, decision: None, estimate: 0.5 };
    let p = ordering_p_values(&law, 1, 0, &observed).unwrap();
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
    let (c1, z2, drift) = (2.5_f64, 1.5_f64, 0.7_f64);
    let stagewise = stagewise_upper_p_value(
        &[0.5, 1.0],
        &[c1, 1.9],
        Sidedness::OneSidedUpper,
        StagewiseLook { look: 1, statistic: z2 },
        drift,
        &never,
    )
    .unwrap();
    let mean1 = drift * 0.5_f64.sqrt();
    let (lo, steps) = (-9.0_f64, 200_000_usize);
    let width = (c1 - lo) / steps as f64;
    let mut integral = 0.0;
    for i in 0..steps {
        let z1 = lo + (i as f64 + 0.5) * width;
        let conditional = norm_sf((z2 - (z1 * 0.5_f64.sqrt() + drift * 0.5)) / 0.5_f64.sqrt());
        integral += norm_pdf(z1 - mean1) * conditional * width;
    }
    score(
        "ordering",
        "adaptive_inference.procedure_ordered_p_value",
        "adaptive_inference.procedure_ordered_p_value.values.1",
        "four_units_contrast_0_2_and_two_look_drift_0_7",
        "OrderedPValue",
        &[p.upper, p.lower, p.undefined_mass, stagewise],
        &[
            (upper + undefined, 1e-12),
            (lower + undefined, 1e-12),
            (undefined, 1e-12),
            (norm_sf(c1 - mean1) + integral, 1e-8),
        ],
        "ordering_tails_and_stagewise_p_value_within_the_fixture_tolerance",
    );

    let spec = declaration(
        AssignmentRule::EpsilonGreedy { epsilon: 0.4, prior: BetaPrior::UNIFORM },
        vec![2; 15],
    );
    let law = simulate_procedure(
        &spec,
        &[0.4, 0.6],
        &SimulationRequest {
            replications: 600,
            seed: 0x5EED_0001,
            estimand: Estimand::Contrast { plus: 1, minus: 0 },
            scheme: WeightScheme::Uniform,
            outcome_prior: OutcomeModelPrior { mean: 0.5, strength: 2.0 },
            probability_floor: 0.01,
        },
        &never,
    )
    .unwrap();
    let summary = law.summarize(0.2, 1.96).unwrap();
    score(
        "weighting",
        "adaptive_inference.procedure_weighting_simulation",
        "adaptive_inference.procedure_weighting_simulation.values.1",
        "epsilon_greedy_0_4_contrast_0_2_seed_5eed0001",
        "WeightingSimulation",
        &[law.mean_enrolled(), summary.bias.abs()],
        &[(30.0, 1e-12), (0.0, 4.0 * summary.monte_carlo_standard_error)],
        "enrolled_horizon_and_bias_within_four_monte_carlo_standard_errors",
    );
}
