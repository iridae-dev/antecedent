//! Facade truth for the longitudinal-regime graphless rows: each test runs the public
//! `Study` route on a design that meets the row and checks the published value, standard error
//! and interval against an independent hand computation (ordinary least squares from the normal
//! equations, the telescoped sequential doubly robust score, the fixed-Q g-formula score
//! sum, and the exact Dirichlet-weighted score law for the Bayesian bootstrap).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "integration test builds fixtures from small nonnegative counts and compares closed forms"
)]

use antecedent::prelude::ExecutionContext;
use antecedent::{BayesianConfig, InferenceMode, Study, StudyResult};
use antecedent_core::{CausalQuery, LongitudinalRegimeMethod, LongitudinalRegimeQuery, VariableId};
use antecedent_data::TabularData;
use std::sync::Arc;

/// Two-sided 95% normal quantile.
const Z95: f64 = 1.959_963_984_540_054;

const MSM_UNIT: &str = "longitudinal_regime:known_sequential_randomized_additive_msm:stabilized_ipw_cr1_scores:intercept_and_period_effects_pointwise_95_normal_intervals";
const DR2_UNIT: &str = "longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval";
const DR3_UNIT: &str = "longitudinal_regime:known_sequential_randomized_three_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval";
const GFORMULA_UNIT: &str = "longitudinal_regime:known_sequential_randomized_two_period:fixed_known_q_g_formula_scores:conditional_q_pointwise_95_normal_interval";
const BAYES_UNIT: &str = "longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_bayesian_bootstrap:conditional_q_pointwise_95_posterior_quantiles";

fn base_query() -> LongitudinalRegimeQuery {
    LongitudinalRegimeQuery {
        calibration_design: None,
        outcome: VariableId::from_raw(0),
        method: LongitudinalRegimeMethod::Ipw,
        period_outcome_predictions: None,
        known_fixed_outcome_predictions: false,
        stabilizing_numerator_probabilities: None,
        q_predictions: None,
        observation_history: None,
        prediction_fold_ids: None,
        periods: 2,
        treatment_history: Arc::from([true, true, true, false, false, true, false, false]),
        regime_actions: Arc::from([true; 8]),
        treatment_probabilities: Arc::from([0.5; 8]),
        censoring_probabilities: Arc::from([1.0; 8]),
        outcome_observed: Arc::from([true; 4]),
        subject_ids: Arc::from(["a", "b", "c", "d"].map(Arc::<str>::from)),
        fold_ids: Arc::from([0; 4]),
        excluded_fold_predictions: false,
        probabilities_known_by_design: true,
        minimum_probability: 0.01,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    }
}

fn assert_close(got: f64, want: f64, relative: f64, what: &str) {
    assert!(
        (got - want).abs() <= relative * want.abs().max(1e-12),
        "{what}: got {got}, want {want}"
    );
}

fn unit_id(result: &StudyResult) -> Option<String> {
    result.unit().map(antecedent::support::UnitRef::record_id)
}

fn run(data: &TabularData, query: LongitudinalRegimeQuery, seed: u64) -> StudyResult {
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(query))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    prepared.estimate(data, &ctx).unwrap()
}

/// Mean of independent subject scores, with `sqrt(sum (s - mean)^2 / (n (n - 1)))`.
fn mean_and_standard_error(scores: &[f64]) -> (f64, f64) {
    let n = scores.len() as f64;
    let mean = scores.iter().sum::<f64>() / n;
    let ss = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>();
    (mean, (ss / (n * (n - 1.0))).sqrt())
}

/// Telescoped sequential doubly robust score
/// `Q_0 + sum_{t>=1} G_{t-1} (Q_t - Q_{t-1}) + G_{T-1} (Y - Q_{T-1})` with
/// `G_t = prod_{s<=t} 1[a_s = d_s] / (pi_s c_s)` under an always-treat regime.
fn telescoped_scores(
    treatment: &[bool],
    outcomes: &[f64],
    q: &[f64],
    periods: usize,
    pi: f64,
    c: f64,
) -> Vec<f64> {
    (0..outcomes.len())
        .map(|i| {
            let mut g = 1.0;
            let mut value = q[i * periods];
            for t in 0..periods {
                let j = i * periods + t;
                g = if treatment[j] { g / (pi * c) } else { 0.0 };
                value +=
                    if t + 1 < periods { g * (q[j + 1] - q[j]) } else { g * (outcomes[i] - q[j]) };
            }
            value
        })
        .collect()
}

fn assert_published_normal_interval(result: &StudyResult, scores: &[f64], what: &str) {
    let fit = result.longitudinal_regime().unwrap();
    let (value, se) = mean_and_standard_error(scores);
    assert_close(fit.value, value, 1e-9, &format!("{what} value"));
    assert_close(fit.value_standard_error.unwrap(), se, 1e-8, &format!("{what} se"));
    let interval = fit.value_interval_95.expect("the supported design publishes its interval");
    assert_close(interval[0], value - Z95 * se, 1e-9, &format!("{what} lower"));
    assert_close(interval[1], value + Z95 * se, 1e-9, &format!("{what} upper"));
}

/// Ordinary least squares of `y` on `(1, t1, t2)` for a design whose four `(t1, t2)` cells have
/// equal counts, from the normal equations; coefficients and HC1 standard errors
/// `sqrt(n / (n - 3) * sum_i psi_i^2 e_i^2)`.
fn orthogonal_two_period_ols(y: &[f64], t1: &[f64], t2: &[f64]) -> ([f64; 3], [f64; 3]) {
    let n = y.len() as f64;
    let quarter = n / 4.0;
    let group_mean = |t: &[f64], on: bool| {
        let (sum, count) = y
            .iter()
            .zip(t)
            .filter(|(_, v)| (**v == 1.0) == on)
            .fold((0.0, 0.0), |(s, c), (value, _)| (s + value, c + 1.0));
        sum / count
    };
    let b1 = group_mean(t1, true) - group_mean(t1, false);
    let b2 = group_mean(t2, true) - group_mean(t2, false);
    let b0 = y.iter().sum::<f64>() / n - 0.5 * b1 - 0.5 * b2;
    let mut sums = [0.0; 3];
    for i in 0..y.len() {
        let e = y[i] - b0 - b1 * t1[i] - b2 * t2[i];
        let psi1 = (t1[i] - 0.5) / quarter;
        let psi2 = (t2[i] - 0.5) / quarter;
        let psi0 = 1.0 / n - 0.5 * psi1 - 0.5 * psi2;
        for (sum, psi) in sums.iter_mut().zip([psi0, psi1, psi2]) {
            *sum += (psi * e).powi(2);
        }
    }
    let scale = n / (n - 3.0);
    ([b0, b1, b2], sums.map(|sum| (scale * sum).sqrt()))
}

/// Orthogonal design; coefficients, HC1 `SEs` and intervals against hand OLS.
#[test]
fn additive_msm_facade_coefficients_errors_and_intervals_match_least_squares() {
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:known_sequential_randomized_additive_msm:stabilized_ipw_cr1_scores:intercept_and_period_effects_pointwise_95_normal_intervals"
    );
    let n = 300;
    let treatment = (0..n)
        .flat_map(|i| match i % 4 {
            0 => [false, false],
            1 => [false, true],
            2 => [true, false],
            _ => [true, true],
        })
        .collect::<Vec<_>>();
    let y = (0..n)
        .map(|i| {
            1.0 + 2.0 * f64::from(treatment[2 * i])
                + 3.0 * f64::from(treatment[2 * i + 1])
                + (i % 7) as f64 / 10.0
        })
        .collect::<Vec<_>>();
    let (t1, t2): (Vec<f64>, Vec<f64>) =
        (0..n).map(|i| (f64::from(treatment[2 * i]), f64::from(treatment[2 * i + 1]))).unzip();
    let data = TabularData::from_f64_columns([("outcome", y.as_slice())]).unwrap();
    let mut q = base_query();
    q.method = LongitudinalRegimeMethod::MarginalStructuralModel;
    q.treatment_history = treatment.into();
    q.regime_actions = vec![false; n * 2].into();
    q.treatment_probabilities = vec![0.5; n * 2].into();
    q.censoring_probabilities = vec![1.0; n * 2].into();
    q.outcome_observed = vec![true; n].into();
    q.subject_ids = (0..n).map(|i| Arc::<str>::from(format!("msm-{i}"))).collect::<Vec<_>>().into();
    q.fold_ids = (0..n).map(|i| (i % 5) as u32).collect::<Vec<_>>().into();
    q.stabilizing_numerator_probabilities = Some(Arc::from([0.5; 2]));
    let result = run(&data, q, 301);
    assert_eq!(unit_id(&result).as_deref(), Some(MSM_UNIT));

    // Unit stabilized weights make the additive MSM ordinary least squares on (1, t1, t2).
    let ([b0, b1, b2], [se0, se1, se2]) = orthogonal_two_period_ols(&y, &t1, &t2);
    let fit = result.longitudinal_regime().unwrap();
    assert_close(fit.value, b0, 1e-9, "intercept");
    let effects = fit.period_effects.as_ref().unwrap();
    assert_close(effects[0], b1, 1e-9, "period 1 effect");
    assert_close(effects[1], b2, 1e-9, "period 2 effect");
    assert_close(fit.value_standard_error.unwrap(), se0, 1e-6, "intercept se");
    let errors = fit.standard_errors.as_ref().unwrap();
    assert_close(errors[0], se1, 1e-6, "period 1 se");
    assert_close(errors[1], se2, 1e-6, "period 2 se");
    let intercept = fit.value_interval_95.unwrap();
    assert_close(intercept[0], b0 - Z95 * se0, 1e-6, "intercept lower");
    assert_close(intercept[1], b0 + Z95 * se0, 1e-6, "intercept upper");
    let periods = fit.period_intervals_95.as_ref().unwrap();
    assert_eq!(periods.len(), 2);
    for ((interval, effect), se) in periods.iter().zip([b1, b2]).zip([se1, se2]) {
        assert_close(interval[0], effect - Z95 * se, 1e-6, "period lower");
        assert_close(interval[1], effect + Z95 * se, 1e-6, "period upper");
    }
}

/// 500-subject design; value, SE, interval against hand telescoped scores.
#[test]
fn two_period_sequential_dr_facade_value_and_interval_match_the_telescoped_scores() {
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval"
    );
    let n = 500;
    let treatment = (0..n).flat_map(|i| [i % 5 < 2, (i / 5) % 5 < 2]).collect::<Vec<_>>();
    let outcomes = (0..n)
        .map(|i| {
            2.0 + f64::from(treatment[2 * i])
                + f64::from(treatment[2 * i + 1])
                + ((i % 7) as f64 - 3.0) / 10.0
        })
        .collect::<Vec<_>>();
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let q_values = vec![4.0; n * 2];
    let mut q = base_query();
    q.method = LongitudinalRegimeMethod::SequentialDoublyRobust;
    q.treatment_history = treatment.clone().into();
    q.regime_actions = vec![true; n * 2].into();
    q.treatment_probabilities = vec![0.4; n * 2].into();
    q.censoring_probabilities = vec![0.85; n * 2].into();
    q.outcome_observed = vec![true; n].into();
    q.observation_history = Some(vec![true; n * 2].into());
    q.q_predictions = Some(q_values.clone().into());
    q.subject_ids = (0..n).map(|i| Arc::<str>::from(format!("two-{i}"))).collect::<Vec<_>>().into();
    q.fold_ids = (0..n).map(|i| (i % 5) as u32).collect::<Vec<_>>().into();
    q.prediction_fold_ids = Some(q.fold_ids.clone());
    q.excluded_fold_predictions = true;
    let result = run(&data, q, 302);
    assert_eq!(unit_id(&result).as_deref(), Some(DR2_UNIT));
    let scores = telescoped_scores(&treatment, &outcomes, &q_values, 2, 0.4, 0.85);
    assert_published_normal_interval(&result, &scores, "two-period dr");
}

/// 800-subject design; value, SE, interval against hand telescoped scores.
#[test]
fn three_period_sequential_dr_facade_value_and_interval_match_the_telescoped_scores() {
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:known_sequential_randomized_three_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval"
    );
    let n = 800;
    let treatment = (0..n).flat_map(|i| [i & 1 != 0, i & 2 != 0, i & 4 != 0]).collect::<Vec<_>>();
    let outcomes = (0..n)
        .map(|i| {
            2.0 + (0..3).map(|t| f64::from(treatment[3 * i + t])).sum::<f64>()
                + ((i % 11) as f64 - 5.0) / 20.0
        })
        .collect::<Vec<_>>();
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let q_values = (0..n).flat_map(|_| [4.4, 4.7, 5.1]).collect::<Vec<_>>();
    let mut q = base_query();
    q.method = LongitudinalRegimeMethod::SequentialDoublyRobust;
    q.periods = 3;
    q.treatment_history = treatment.clone().into();
    q.regime_actions = vec![true; n * 3].into();
    q.treatment_probabilities = vec![0.5; n * 3].into();
    q.censoring_probabilities = vec![0.95; n * 3].into();
    q.outcome_observed = vec![true; n].into();
    q.observation_history = Some(vec![true; n * 3].into());
    q.q_predictions = Some(q_values.clone().into());
    q.subject_ids =
        (0..n).map(|i| Arc::<str>::from(format!("three-{i}"))).collect::<Vec<_>>().into();
    q.fold_ids = (0..n).map(|i| (i % 5) as u32).collect::<Vec<_>>().into();
    q.prediction_fold_ids = Some(q.fold_ids.clone());
    q.excluded_fold_predictions = true;
    let result = run(&data, q, 303);
    assert_eq!(unit_id(&result).as_deref(), Some(DR3_UNIT));
    let scores = telescoped_scores(&treatment, &outcomes, &q_values, 3, 0.5, 0.95);
    assert_published_normal_interval(&result, &scores, "three-period dr");
}

#[test]
fn fixed_known_q_g_formula_facade_value_and_interval_match_the_hand_computation() {
    let subjects = 400;
    let predictions = (0..subjects)
        .flat_map(|subject| {
            let x = if subject % 2 == 0 { -1.0 } else { 1.0 };
            [2.0 + 0.3 * x, 3.0 + 0.2 * x]
        })
        .collect::<Vec<_>>();
    let mut q = base_query();
    q.method = LongitudinalRegimeMethod::GFormula;
    q.period_outcome_predictions = Some(Arc::from(predictions.clone()));
    q.known_fixed_outcome_predictions = true;
    q.treatment_history = Arc::from(vec![false; subjects * 2]);
    q.regime_actions = Arc::from(vec![true; subjects * 2]);
    q.treatment_probabilities = Arc::from(vec![0.5; subjects * 2]);
    q.censoring_probabilities = Arc::from(vec![1.0; subjects * 2]);
    q.outcome_observed = Arc::from(vec![true; subjects]);
    q.subject_ids = Arc::from(
        (0..subjects).map(|subject| Arc::<str>::from(format!("gf-{subject}"))).collect::<Vec<_>>(),
    );
    q.fold_ids = Arc::from(vec![0; subjects]);
    let outcome = vec![0.0; subjects];
    let data = TabularData::from_f64_columns([("y", outcome.as_slice())]).unwrap();
    let result = run(&data, q, 304);
    assert_eq!(unit_id(&result).as_deref(), Some(GFORMULA_UNIT));
    // Each subject's score is the sum of its two supplied rewards: 5 -/+ 0.5, mean exactly 5.
    let scores =
        (0..subjects).map(|s| predictions[2 * s] + predictions[2 * s + 1]).collect::<Vec<_>>();
    assert_close(scores.iter().sum::<f64>() / subjects as f64, 5.0, 1e-12, "hand value");
    assert_published_normal_interval(&result, &scores, "g-formula");
}

/// Exact distribution function of the Dirichlet(1, ..., 1)-weighted mean of distinct scores.
fn exact_cdf(scores: &[f64], x: f64) -> f64 {
    let power = i32::try_from(scores.len() - 1).unwrap();
    let above: f64 = scores
        .iter()
        .enumerate()
        .filter(|(_, score)| **score > x)
        .map(|(i, score)| {
            let spread: f64 = scores
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, other)| score - other)
                .product();
            (score - x).powi(power) / spread
        })
        .sum();
    1.0 - above
}

fn bayesian(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
}

/// Mean and equal-tailed 95% interval of the posterior's effect column.
fn effect(result: &StudyResult) -> (f64, f64, f64) {
    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().unwrap_or(0);
    let summaries = &posterior.summaries;
    (summaries.mean[column], summaries.q025[column], summaries.q975[column])
}

fn bayesian_regime_query(
    treatment: Vec<bool>,
    q_values: Vec<f64>,
    n: usize,
    label: &str,
    minimum_probability: f64,
) -> LongitudinalRegimeQuery {
    let folds: Vec<u32> = (0..n).map(|i| u32::from(i % 2 == 1)).collect();
    let mut q = base_query();
    q.method = LongitudinalRegimeMethod::SequentialDoublyRobust;
    q.q_predictions = Some(Arc::from(q_values));
    q.observation_history = Some(Arc::from(vec![true; 2 * n]));
    q.prediction_fold_ids = Some(Arc::from(folds.clone()));
    q.treatment_history = Arc::from(treatment);
    q.regime_actions = Arc::from(vec![true; 2 * n]);
    q.treatment_probabilities = Arc::from(vec![0.5; 2 * n]);
    q.censoring_probabilities = Arc::from(vec![1.0; 2 * n]);
    q.outcome_observed = Arc::from(vec![true; n]);
    q.subject_ids = (0..n).map(|i| Arc::<str>::from(format!("{label}-{i}"))).collect();
    q.fold_ids = Arc::from(folds);
    q.excluded_fold_predictions = true;
    q.minimum_probability = minimum_probability;
    q
}

fn run_bayesian(
    data: &TabularData,
    query: LongitudinalRegimeQuery,
    draws: usize,
    seed: u64,
) -> StudyResult {
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(query))
        .inference(bayesian(draws))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    prepared.estimate(data, &ctx).unwrap()
}

#[test]
fn sequential_regime_bayesian_bootstrap_facade_interval_is_the_exact_central_interval_of_the_hand_scores()
 {
    // The route executes the graphless row's decision even on this five-subject fixture, which is
    // below the row's subject floor; the exact-law check needs distinct hand scores.
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_bayesian_bootstrap:conditional_q_pointwise_95_posterior_quantiles"
    );
    // Always-treat regime, p = 1/2, no censoring. Backward from the outcome: on a period whose
    // action matches the regime, next = q + (next - q) / p, otherwise next = q.
    //   subject 1, actions (1, 1), Q (2, 3), Y 5:   3 + (5 - 3) 2 = 7,    2 + (7 - 2) 2 = 12
    //   subject 2, actions (1, 0), Q (2, 3):        3,                    2 + (3 - 2) 2 = 4
    //   subject 3, actions (0, 1), Q (1, 2), Y 3:   2 + (3 - 2) 2 = 4,    1
    //   subject 4, actions (0, 0), Q (0.5, 2):      2,                    0.5
    //   subject 5, actions (1, 1), Q (1, 2.5), Y 4: 2.5 + (4 - 2.5) 2 = 5.5, 1 + (5.5 - 1) 2 = 10
    let scores = [12.0, 4.0, 1.0, 0.5, 10.0];
    let treatment = vec![true, true, true, false, false, true, false, false, true, true];
    let q_values = vec![2.0, 3.0, 2.0, 3.0, 1.0, 2.0, 0.5, 2.0, 1.0, 2.5];
    let outcomes = [5.0, 4.0, 3.0, 0.0, 4.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let query = bayesian_regime_query(treatment, q_values, 5, "exact", 0.1);
    let result = run_bayesian(&data, query, 100_000, 305);
    let (mean, lower, upper) = effect(&result);
    let hand_mean = scores.iter().sum::<f64>() / 5.0;
    assert!((hand_mean - 5.5).abs() < 1e-12);
    // The posterior mean of the Dirichlet-weighted mean is the score mean; the Monte Carlo error
    // of 100,000 draws is far below this bound.
    assert!((mean - hand_mean).abs() < 0.05, "posterior mean {mean}");
    assert!((exact_cdf(&scores, lower) - 0.025).abs() < 0.0025, "lower {lower}");
    assert!((exact_cdf(&scores, upper) - 0.975).abs() < 0.0025, "upper {upper}");
}

/// 400-subject row-size design asserts the unit; posterior mean and interval against hand scores
/// (an exact-law 5-subject test also declares it).
#[test]
fn sequential_regime_bayesian_bootstrap_facade_row_unit_and_posterior_follow_the_hand_scores() {
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_bayesian_bootstrap:conditional_q_pointwise_95_posterior_quantiles"
    );
    let n = 400;
    let treatment = (0..n).flat_map(|i| [i % 2 == 0, (i / 2) % 2 == 0]).collect::<Vec<_>>();
    let outcomes = (0..n)
        .map(|i| {
            1.0 + f64::from(treatment[2 * i])
                + 1.5 * f64::from(treatment[2 * i + 1])
                + ((i % 7) as f64 - 3.0) / 5.0
        })
        .collect::<Vec<_>>();
    let q_values = (0..n).flat_map(|_| [2.0, 3.0]).collect::<Vec<_>>();
    // Backward recursion at p = 1/2 (no censoring): next = q + (next - q) / p on a matched period.
    let scores = (0..n)
        .map(|i| {
            let mut next = outcomes[i];
            for t in (0..2).rev() {
                let q = q_values[2 * i + t];
                next = if treatment[2 * i + t] { q + (next - q) * 2.0 } else { q };
            }
            next
        })
        .collect::<Vec<_>>();
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let query = bayesian_regime_query(treatment, q_values, n, "row", 0.1);
    let result = run_bayesian(&data, query, 2_000, 306);
    assert_eq!(unit_id(&result).as_deref(), Some(BAYES_UNIT));
    let hand_mean = scores.iter().sum::<f64>() / n as f64;
    let ss = scores.iter().map(|s| (s - hand_mean).powi(2)).sum::<f64>();
    let sd = (ss / (n as f64 * (n as f64 + 1.0))).sqrt();
    let (mean, lower, upper) = effect(&result);
    assert!((mean - hand_mean).abs() < 6.0 * sd, "posterior mean {mean} vs hand {hand_mean}");
    assert!(lower < mean && mean < upper);
    // Central 95% interval of an approximately normal posterior with the Bayesian-bootstrap sd.
    assert!(((upper - lower) - 2.0 * Z95 * sd).abs() < 0.25 * 2.0 * Z95 * sd, "{lower} {upper}");
}
