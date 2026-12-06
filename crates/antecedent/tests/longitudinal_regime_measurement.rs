//! Repeated-sampling coverage and publication for four randomized decisions.
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::{CausalError, PreparedStudy, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, LongitudinalCalibrationDesign, LongitudinalRegimeMethod,
    LongitudinalRegimeQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::error::EstimationError;
use antecedent_stats::StatsError;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, gaussian, grid_n, map_replicates,
    n_sim, uniform,
};
use common::measurement_bind::{bind_reported, constructions, graphless_publisher};
use std::sync::Arc;

const PERIODS: usize = 4;
const TRUTH: f64 = 6.0;

fn draw(
    periods: usize,
    subjects: usize,
    p: f64,
    c: f64,
    seed: u64,
) -> (TabularData, LongitudinalRegimeQuery, usize) {
    let mut action_draw = uniform(seed, 101);
    let mut censor_draw = uniform(seed, 102);
    let mut noise_draw = gaussian(seed ^ 0x67);
    let cells = subjects * periods;
    let mut outcomes = Vec::with_capacity(subjects);
    let mut treatment = Vec::with_capacity(cells);
    let mut observation = Vec::with_capacity(cells);
    let mut outcome_observed = Vec::with_capacity(subjects);
    let mut predictions = Vec::with_capacity(cells);
    let mut matches = 0;
    let folds: Arc<[u32]> = (0..subjects).map(|i| u32::try_from(i % 5).unwrap()).collect();
    for &fold in &folds[..] {
        let mut at_risk = true;
        let mut treated_periods = 0;
        for t in 0..periods {
            let treated = action_draw() < p;
            treated_periods += u32::from(treated);
            let retained = censor_draw() < c;
            at_risk &= retained;
            treatment.push(treated);
            observation.push(at_risk);
            // Frozen external predictions indexed by fold. Small deterministic offsets
            // give misspecified Q values without learning from any evaluation outcomes.
            predictions.push(TRUTH + (f64::from(fold) - 2.0) / 16.0 + (t as f64 - 1.5) / 32.0);
        }
        outcomes.push(2.0 + f64::from(treated_periods) + noise_draw());
        outcome_observed.push(at_risk);
        matches += usize::from(at_risk && treated_periods == 4);
    }
    let query = LongitudinalRegimeQuery {
        calibration_design: None,
        outcome: VariableId::from_raw(0),
        method: LongitudinalRegimeMethod::SequentialDoublyRobust,
        period_outcome_predictions: None,
        known_fixed_outcome_predictions: false,
        stabilizing_numerator_probabilities: None,
        q_predictions: Some(predictions.into()),
        observation_history: Some(observation.into()),
        prediction_fold_ids: Some(folds.clone()),
        periods,
        treatment_history: treatment.into(),
        regime_actions: vec![true; cells].into(),
        treatment_probabilities: vec![p; cells].into(),
        censoring_probabilities: vec![c; cells].into(),
        outcome_observed: outcome_observed.into(),
        subject_ids: (0..subjects).map(|i| Arc::from(format!("subject-{i}"))).collect(),
        fold_ids: folds,
        excluded_fold_predictions: true,
        probabilities_known_by_design: true,
        minimum_probability: 0.01,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    };
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    (data, query, matches)
}

fn run(
    data: &TabularData,
    query: LongitudinalRegimeQuery,
    seed: u64,
) -> Result<(PreparedStudy, StudyResult), CausalError> {
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(query))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let result = prepared.estimate(data, &ctx)?;
    Ok((prepared, result))
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn four_period_sequential_dr_coverage() {
    let subjects = grid_n(4_800);
    let datasets = map_replicates(n_sim(), |seed| {
        let (data, mut query, _) = draw(PERIODS, subjects, 0.5, 0.95, seed ^ 0x4911_0000);
        query.calibration_design = Some(LongitudinalCalibrationDesign::FourPeriodSequentialDr);
        let (prepared, result) = run(&data, query, seed).unwrap();
        let bounds = result.longitudinal_regime().unwrap().value_interval_95;
        let reported = bounds.map(|_| {
            let contract = prepared.contract_for_result(&result).unwrap();
            common::measurement_bind::constructions(&contract, &result)
        });
        (bounds, reported)
    });
    let mut coverage = CoverageTally::for_record(
        RecordKey {
            test: "four_period_sequential_dr_coverage",
            dgp: "four_randomized_fair_coin_decisions_monotone_censoring_additive_gaussian_value",
            interval: "analytic_se",
        },
        REPORTED_LEVEL,
    );
    let attempted = datasets.len();
    let mut published = 0;
    for (bounds, reported) in datasets {
        if let Some(reported) = &reported {
            bind_reported(&mut coverage, reported);
            published += 1;
        }
        coverage.record(bounds.map(|[lo, hi]| (lo, hi)), TRUTH);
    }
    eprintln!("four-period DR publication: {published}/{attempted}, subjects={subjects}");
    coverage.assert();
}

/// The public estimator's publication matches the trajectory gate across five fixed combinations of
/// sequential overlap and censoring, with a full-history match-count boundary that varies across
/// draws. It prints conditional-on-publication coverage against the population value of six. The
/// formal coverage record scores the measured fair-coin censoring design at its declared
/// sample-size grid.
#[test]
fn four_period_sequential_dr_coverage_and_publication() {
    // Separate from the calibration key, these draws measure selective publication
    // and conditional-on-publication coverage across the lower support boundary.
    let subjects = 2_400;
    let replicates = 128;
    for (p, c, publication_range) in [
        (0.5, 1.0, 125..=128),
        (0.5, 0.95, 125..=128),
        (0.45, 0.95, 65..=120),
        (0.44, 0.95, 0..=0),
        (0.5, 0.94, 0..=0),
    ] {
        let mut published = 0;
        let mut covered = 0;
        let mut min_matches = subjects;
        let mut max_matches = 0;
        for replicate in 0..replicates {
            let seed = replicate ^ 0x4912_0000;
            let (data, query, matches) = draw(PERIODS, subjects, p, c, seed);
            let observed = query.outcome_observed.iter().filter(|&&on| on).count();
            let (_, result) = run(&data, query, seed).unwrap();
            let bounds = result.longitudinal_regime().unwrap().value_interval_95;
            min_matches = min_matches.min(matches);
            max_matches = max_matches.max(matches);
            assert_eq!(
                bounds.is_some(),
                p >= 0.45 && c >= 0.95 && matches >= 75 && observed >= 1_800
            );
            if let Some([lo, hi]) = bounds {
                published += 1;
                covered += usize::from(lo <= TRUTH && TRUTH <= hi);
            }
        }
        eprintln!(
            "p={p}, censoring survival={c}, observed regime matches={min_matches}..={max_matches}, published={published}/{replicates}, covered among published={covered}/{published}"
        );
        assert!(
            publication_range.contains(&published),
            "unexpected publication at p={p}, c={c}: {published}"
        );
        if published > 0 {
            assert!(
                covered * 100 >= 85 * published,
                "low coverage at p={p}, c={c}: {covered}/{published}"
            );
        }
    }
}

fn fitted_q_coverage(
    test: &'static str,
    external_training_fold: Option<u32>,
    label: Option<&'static str>,
) {
    // The registered products both require at least 800 subjects. Keep the
    // standalone study's grid, and keep every point of the formal grid in scope.
    let subjects = grid_n(if label.is_some() { 1_600 } else { 800 });
    let datasets = map_replicates(n_sim(), |seed| {
        let seed = seed ^ 0x4913_0000;
        let mut assignment = uniform(seed, 121);
        let mut baseline_draw = uniform(seed, 122);
        let mut noise = gaussian(seed ^ 0x7b);
        let mut baseline = Vec::with_capacity(subjects);
        let mut actions = Vec::with_capacity(subjects * 2);
        let mut outcomes = Vec::with_capacity(subjects);
        for _ in 0..subjects {
            let x = f64::from(baseline_draw() < 0.5);
            let a0 = assignment() < 0.5;
            let a1 = assignment() < 0.5;
            baseline.push(x);
            actions.extend([a0, a1]);
            outcomes.push(2.0 + 0.5 * f64::from(a0) + 0.75 * f64::from(a1) + x + noise());
        }
        let data = TabularData::from_f64_columns([
            ("outcome", outcomes.as_slice()),
            ("baseline", baseline.as_slice()),
        ])
        .unwrap();
        let query = LongitudinalRegimeQuery {
            calibration_design: Some(if external_training_fold.is_some() {
                LongitudinalCalibrationDesign::FittedQExternalSplit
            } else {
                LongitudinalCalibrationDesign::FittedQInternalCrossfit
            }),
            outcome: VariableId::from_raw(0),
            method: LongitudinalRegimeMethod::FittedGFormula(antecedent_core::FittedRegimeQ {
                baseline: VariableId::from_raw(1),
                external_training_fold,
                bootstrap_replicates: 199,
            }),
            period_outcome_predictions: None,
            known_fixed_outcome_predictions: false,
            stabilizing_numerator_probabilities: None,
            q_predictions: None,
            observation_history: None,
            prediction_fold_ids: None,
            periods: 2,
            treatment_history: actions.into(),
            regime_actions: vec![true; subjects * 2].into(),
            treatment_probabilities: vec![0.5; subjects * 2].into(),
            censoring_probabilities: vec![1.0; subjects * 2].into(),
            outcome_observed: vec![true; subjects].into(),
            subject_ids: (0..subjects).map(|i| Arc::from(format!("fitted-{i}"))).collect(),
            fold_ids: (0..subjects).map(|i| u32::try_from(i % 2).unwrap()).collect(),
            excluded_fold_predictions: false,
            probabilities_known_by_design: true,
            minimum_probability: 0.01,
            rule_id: None,
            rule_version: None,
            rule_provenance: None,
        };
        let (prepared, result) = match run(&data, query, seed) {
            Ok(fit) => fit,
            Err(CausalError::Estimate(EstimationError::Stats(StatsError::Unsupported {
                ..
            }))) => {
                return None;
            }
            Err(error) => panic!("unexpected fitted-Q calibration failure: {error}"),
        };
        let fit = result.longitudinal_regime().unwrap();
        // Only a full 199-refit interval is eligible for this coverage record.
        // Incomplete procedures still count against repeated-study coverage.
        if fit.fitted_q_bootstrap_replicates_ok != Some(199) {
            return None;
        }
        let contract = prepared.contract_for_result(&result).unwrap();
        Some((fit.value_interval_95, common::measurement_bind::constructions(&contract, &result)))
    });
    let mut coverage = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "two_fair_coin_decisions_binary_baseline_additive_normal_terminal_reward",
            interval: "percentile_bootstrap",
        },
        REPORTED_LEVEL,
    );
    if let Some(label) = label {
        coverage = coverage.labelled(label);
    }
    for dataset in datasets {
        if let Some((bounds, reported)) = dataset {
            bind_reported(&mut coverage, &reported);
            coverage.record(bounds.map(|[lo, hi]| (lo, hi)), 3.75);
        } else {
            coverage.skip();
        }
    }
    coverage.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn two_period_fitted_q_internal_crossfit_coverage() {
    fitted_q_coverage("two_period_fitted_q_internal_crossfit_coverage", None, None);
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn two_period_fitted_q_external_split_coverage() {
    fitted_q_coverage("two_period_fitted_q_external_split_coverage", Some(0), None);
}

/// These section intervals have a named 95% construction and a returned graphless unit.
/// The generic claim basis leaves their interval fields empty.
fn analytic_section_construction(
    mut construction: Construction,
    result: &StudyResult,
    expected_uncertainty: &str,
    se_kind: &str,
) -> Option<Construction> {
    assert_eq!(result.longitudinal_regime()?.uncertainty.as_ref(), expected_uncertainty);
    construction.unit = Some(graphless_publisher(result)?);
    construction.query = "LongitudinalRegime".into();
    construction.structure = "design".into();
    construction.interval_method = "analytic_se".into();
    construction.se_kind = se_kind.into();
    construction.reported_level = REPORTED_LEVEL;
    Some(construction)
}

fn score_sequential(
    test: &'static str,
    label: &'static str,
    periods: usize,
    truth: f64,
    subjects: usize,
    four_period_design: bool,
) {
    let runs = map_replicates(n_sim(), |seed| {
        let (data, mut query, _) = draw(periods, subjects, 0.5, 0.95, seed ^ 0x4914_0000);
        if four_period_design {
            query.calibration_design = Some(LongitudinalCalibrationDesign::FourPeriodSequentialDr);
        }
        let (prepared, result) = run(&data, query, seed).ok()?;
        let bounds = result.longitudinal_regime()?.value_interval_95?;
        let contract = prepared.contract_for_result(&result).ok()?;
        let (construction, scope, _) = constructions(&contract, &result).into_iter().next()?;
        let construction = if four_period_design {
            construction
        } else {
            analytic_section_construction(
                construction,
                &result,
                "pointwise_subject_score_conditional_excluded_fold_q_95",
                "subject_score",
            )?
        };
        Some((bounds, construction, scope))
    });
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "always_treat_additive_gaussian_regime", interval: "analytic_se" },
        REPORTED_LEVEL,
    )
    .labelled(label);
    for run in runs {
        if let Some(([lo, hi], construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some((lo, hi)), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

/// Fixed known Q `(2 + 0.3 x, 3 + 0.2 x)` over independently sampled subjects with a fair
/// `x = -1 / +1`: the paired period rewards sum to `5 + 0.5 x`, so the population regime value
/// is exactly 5 (the law of
/// `fixed_known_q_g_formula_value_standard_error_and_interval_match_the_hand_computation`).
/// Each replicate draws a fresh subject sample at the claim's 400 subjects.
fn g_formula_five(test: &'static str) {
    let subjects = 400;
    let runs = map_replicates(n_sim(), |seed| {
        let mut coin = uniform(seed ^ 0x4915_0000, 131);
        let predictions = (0..subjects)
            .flat_map(|_| {
                let x = if coin() < 0.5 { -1.0 } else { 1.0 };
                [2.0 + 0.3 * x, 3.0 + 0.2 * x]
            })
            .collect::<Vec<_>>();
        let query = LongitudinalRegimeQuery {
            calibration_design: None,
            outcome: VariableId::from_raw(0),
            method: LongitudinalRegimeMethod::GFormula,
            period_outcome_predictions: Some(predictions.into()),
            known_fixed_outcome_predictions: true,
            stabilizing_numerator_probabilities: None,
            q_predictions: None,
            observation_history: None,
            prediction_fold_ids: None,
            periods: 2,
            treatment_history: vec![false; subjects * 2].into(),
            regime_actions: vec![true; subjects * 2].into(),
            treatment_probabilities: vec![0.5; subjects * 2].into(),
            censoring_probabilities: vec![1.0; subjects * 2].into(),
            outcome_observed: vec![true; subjects].into(),
            subject_ids: (0..subjects).map(|i| Arc::from(format!("gf-{i}"))).collect(),
            fold_ids: vec![0; subjects].into(),
            excluded_fold_predictions: false,
            probabilities_known_by_design: true,
            minimum_probability: 0.01,
            rule_id: None,
            rule_version: None,
            rule_provenance: None,
        };
        let outcome = vec![0.0; subjects];
        let data = TabularData::from_f64_columns([("y", outcome.as_slice())]).unwrap();
        let (prepared, result) = run(&data, query, seed).ok()?;
        let fit = result.longitudinal_regime()?;
        let bounds = fit.value_interval_95?;
        let contract = prepared.contract_for_result(&result).ok()?;
        let (construction, scope, _) = constructions(&contract, &result).into_iter().next()?;
        let construction = analytic_section_construction(
            construction,
            &result,
            "pointwise_subject_score_conditional_fixed_known_q_95",
            "subject_score",
        )?;
        Some((bounds, construction, scope))
    });
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "fair_binary_subjects_fixed_known_q_regime_value_5",
            interval: "analytic_se",
        },
        REPORTED_LEVEL,
    )
    .labelled("g_formula");
    for run in runs {
        if let Some((bounds, construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some((bounds[0], bounds[1])), 5.0);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

/// The additive specification of the retained MSM test, intercept 1 and period effects 2 and 3,
/// over independently sampled subjects: fair-coin actions in both periods (known probability
/// 0.5) and a standard normal outcome error, at the claim's 300 subjects.
fn msm_coefficients(test: &'static str) {
    let n = 300;
    let runs = map_replicates(n_sim(), |seed| {
        let mut coin = uniform(seed ^ 0x4916_0000, 141);
        let mut noise = gaussian(seed ^ 0x4916_0001);
        let treatment = (0..2 * n).map(|_| coin() < 0.5).collect::<Vec<_>>();
        let y = (0..n)
            .map(|i| {
                1.0 + 2.0 * f64::from(treatment[2 * i])
                    + 3.0 * f64::from(treatment[2 * i + 1])
                    + noise()
            })
            .collect::<Vec<_>>();
        let query = LongitudinalRegimeQuery {
            calibration_design: None,
            outcome: VariableId::from_raw(0),
            method: LongitudinalRegimeMethod::MarginalStructuralModel,
            period_outcome_predictions: None,
            known_fixed_outcome_predictions: false,
            stabilizing_numerator_probabilities: Some(Arc::from([0.5; 2])),
            q_predictions: None,
            observation_history: None,
            prediction_fold_ids: None,
            periods: 2,
            treatment_history: treatment.into(),
            regime_actions: vec![false; n * 2].into(),
            treatment_probabilities: vec![0.5; n * 2].into(),
            censoring_probabilities: vec![1.0; n * 2].into(),
            outcome_observed: vec![true; n].into(),
            subject_ids: (0..n).map(|i| Arc::from(format!("msm-{i}"))).collect(),
            fold_ids: (0..n).map(|i| u32::try_from(i % 5).unwrap()).collect(),
            excluded_fold_predictions: false,
            probabilities_known_by_design: true,
            minimum_probability: 0.01,
            rule_id: None,
            rule_version: None,
            rule_provenance: None,
        };
        let data = TabularData::from_f64_columns([("outcome", y.as_slice())]).unwrap();
        let (prepared, result) = run(&data, query, seed).ok()?;
        let fit = result.longitudinal_regime()?;
        let intercept = fit.value_interval_95?;
        let periods = fit.period_intervals_95.as_ref()?;
        let contract = prepared.contract_for_result(&result).ok()?;
        let (construction, scope, _) = constructions(&contract, &result).into_iter().next()?;
        let construction = analytic_section_construction(
            construction,
            &result,
            "pointwise_subject_clustered_cr1_95",
            "subject_clustered_cr1",
        )?;
        Some((intercept, [periods[0], periods[1]], construction, scope))
    });
    for (label, truth, pick) in
        [("intercept", 1.0, 0_u8), ("period_1", 2.0, 1_u8), ("period_2", 3.0, 2_u8)]
    {
        let mut tally = CoverageTally::for_record(
            RecordKey {
                test,
                dgp: "fair_coin_actions_additive_msm_gaussian_error",
                interval: "analytic_se",
            },
            REPORTED_LEVEL,
        )
        .labelled(label);
        for run in &runs {
            if let Some((intercept, periods, construction, scope)) = run {
                tally.bind_validation(construction, *scope, "not_applicable");
                let bounds = match pick {
                    0 => *intercept,
                    1 => periods[0],
                    _ => periods[1],
                };
                tally.record(Some((bounds[0], bounds[1])), truth);
            } else {
                tally.skip();
            }
        }
        tally.assert();
    }
}

#[doc = "antecedent-measurement-group 1974 grid"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_four_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval fixed_all_treated_h4_fair_coin_censor_survival_095_external_q_gaussian_v1 cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_regime_known_values.v2_validation_not_applicable.four_period"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_three_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval ~ cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_regime_known_values.v2_validation_not_applicable.three_period"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_two_period:fixed_known_q_g_formula_scores:conditional_q_pointwise_95_normal_interval ~ cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_regime_known_values.v2_validation_not_applicable.g_formula"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_additive_msm:stabilized_ipw_cr1_scores:intercept_and_period_effects_pointwise_95_normal_intervals ~ cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_regime_known_values.v2_validation_not_applicable.intercept"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_additive_msm:stabilized_ipw_cr1_scores:intercept_and_period_effects_pointwise_95_normal_intervals ~ cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_regime_known_values.v2_validation_not_applicable.period_1"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_additive_msm:stabilized_ipw_cr1_scores:intercept_and_period_effects_pointwise_95_normal_intervals ~ cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_regime_known_values.v2_validation_not_applicable.period_2"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1:fold_owned_subject_refit_percentile:fixed_regime_value_pointwise_95_percentile_interval fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1 cov.longitudinal_regime.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_regime_known_values.v2_validation_not_applicable.fitted_internal"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:fitted_q_binary_baseline_h2_external_split_gaussian_v1:fold_owned_subject_refit_percentile:fixed_regime_value_pointwise_95_percentile_interval fitted_q_binary_baseline_h2_external_split_gaussian_v1 cov.longitudinal_regime.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_regime_known_values.v2_validation_not_applicable.fitted_external"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graphless_regime_known_values() {
    score_sequential("graphless_regime_known_values", "four_period", 4, TRUTH, grid_n(4_800), true);
    // The three-period interval is published from 800 subjects (600 observed), so the base
    // puts the smallest grid point at that floor.
    score_sequential("graphless_regime_known_values", "three_period", 3, 5.0, grid_n(1_600), false);
    g_formula_five("graphless_regime_known_values");
    msm_coefficients("graphless_regime_known_values");
    fitted_q_coverage("graphless_regime_known_values", None, Some("fitted_internal"));
    fitted_q_coverage("graphless_regime_known_values", Some(0), Some("fitted_external"));
}
