//! Facade truth for the difference-in-differences graphless rows: each published value of a
//! panel route, reached through the public study facade, against the independent truth its
//! kernel check uses.
//!
//! * The augmented panel against the frozen exact rational reference
//!   (`antecedent-estimate/tests/oracle_data/augmented_did_reference.json`) and, at the row's
//!   size, the normalised odds-weighted closed form.
//! * The covariate-adjusted two-period contrasts against the standardisation closed form on a
//!   binary covariate.
//! * The two-period change-score posterior against the frozen exact Student-t reference
//!   (`antecedent-estimate/tests/oracle_data/bayesian_panel_did_reference.json`).
//! * The staggered rollout estimators against the hand-computed 2x2 contrasts, and the
//!   Bayesian bootstrap against the Dirichlet moments of a 2x2.
//!
//! The hand panels repeat each hand unit as several identical, separately labelled units so
//! that the panel meets its row and the result names the row's unit. Every contrast, mean and
//! Dirichlet moment is computed here over the panel the facade reads, by the kernel check's
//! own formula; repetition leaves each cell mean unchanged.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "unit and period indices are small"
)]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, InferenceMode, PanelDidQuery, Study, StudyResult};
use antecedent_core::{
    DidAggregation, DidComparisonGroup, DidNuisanceMethod, DidResamplingScheme,
    HeterogeneityRobustDid, RolloutDidEstimator, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::rollout_resampling::DesignEffectKind;
use serde_json::Value;

const OUTCOME: VariableId = VariableId::from_raw(0);

const AUGMENTED: &str = "difference_in_differences:augmented_panel:\
                         whole_cluster_bootstrap_supplied_nuisance_held_fixed:\
                         pointwise_95_normal_interval";
const TWO_PERIOD_POSTERIOR: &str = "difference_in_differences:panel_2x2:\
                                    normal_inverse_gamma_change_score_posterior_prior_scale_100:\
                                    pointwise_95_posterior_quantiles";

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn flags(value: &Value) -> Vec<bool> {
    value.as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect()
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-300), "{what}: got {got} want {want}");
}

fn labels(n: usize) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("s{i:05}"))).collect()
}

fn fit(
    data: &TabularData,
    query: PanelDidQuery,
    inference: Option<InferenceMode>,
    seed: u64,
) -> StudyResult {
    let ctx = ExecutionContext::for_tests(seed);
    let study = match inference {
        Some(mode) => Study::tabular(data.clone()).query(query).inference(mode).build(),
        None => Study::tabular(data.clone()).query(query).build(),
    }
    .unwrap();
    study.prepare(&ctx).unwrap().estimate(data, &ctx).unwrap()
}

/// The unit the result names, as its record id.
fn unit_of(result: &StudyResult) -> Option<String> {
    result.unit().map(UnitRef::record_id)
}

// ------------------------------------------------------------------ augmented panel

fn augmented_inputs(
    pre: &[f64],
    post: &[f64],
    treated: Vec<bool>,
    propensity: &[f64],
    prediction: &[f64],
) -> (TabularData, PanelDidQuery) {
    let data = TabularData::from_f64_columns([
        ("pre", pre),
        ("post", post),
        ("p", propensity),
        ("m0", prediction),
    ])
    .unwrap();
    let ids = labels(treated.len());
    let query = PanelDidQuery::augmented_panel(
        VariableId::from_raw(1),
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        VariableId::from_raw(3),
        treated,
        ids.clone(),
        ids,
        true,
    );
    (data, query)
}

/// The frozen reference cases, each through the facade's augmented panel with the row's
/// whole-cluster bootstrap (the four-subject case without a resample, which four subjects
/// cannot refit): the published effect and comparison size are the exact rational reference's.
#[test]
fn the_published_augmented_effect_and_comparison_size_match_the_exact_reference() {
    let cases: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/augmented_did_reference.json"
    ))
    .unwrap();
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (data, query) = augmented_inputs(
            &floats(&case["pre"]),
            &floats(&case["post"]),
            flags(&case["treated"]),
            &floats(&case["p"]),
            &floats(&case["m"]),
        );
        let query = if name == "tiny" {
            query
        } else {
            query.with_resampling(DidResamplingScheme::ClusterBootstrap, 199)
        };
        let result = fit(&data, query, None, 6);
        let panel = result.panel_did().expect("a panel DiD payload");
        // The kernel check's tolerances: the 1e8 offset costs the changes about 1e-8 absolute.
        close(panel.effect, case["effect"].as_f64().unwrap(), 2e-7, &format!("{name} effect"));
        let (_, _, comparison_size, _) = panel.augmented.expect("the augmented diagnostics");
        close(comparison_size, case["ess"].as_f64().unwrap(), 1e-12, &format!("{name} ess"));
    }
}

/// At the row's size the published effect is the treated mean change, less the treated mean
/// prediction, less the odds-weighted comparison mean of the untreated-change residual with
/// the weights normalised to one; the comparison size is the Kish count of those odds; and the
/// result names the augmented-panel row.
#[test]
fn the_augmented_row_publishes_the_normalised_odds_weighted_closed_form() {
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:augmented_panel:whole_cluster_bootstrap_supplied_nuisance_held_fixed:pointwise_95_normal_interval"
    );
    let n = 260;
    let mut state = 41_u64;
    let mut uniform =
        || (antecedent_core::splitmix64(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
    let (mut pre, mut post, mut p, mut m, mut treated) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let x = (i as f64 + 0.5) / n as f64;
        let propensity = 0.3 + 0.4 * x;
        let d = uniform() < propensity;
        let base = uniform() - 0.5;
        pre.push(base);
        post.push(base + x + if d { 1.5 } else { 0.0 } + 0.2 * (uniform() - 0.5));
        p.push(propensity);
        m.push(x);
        treated.push(d);
    }
    let (mut treated_change, mut treated_prediction, mut treated_count) = (0.0, 0.0, 0.0);
    let (mut odds, mut odds_squared, mut odds_residual) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let change = post[i] - pre[i];
        if treated[i] {
            treated_change += change;
            treated_prediction += m[i];
            treated_count += 1.0;
        } else {
            let w = p[i] / (1.0 - p[i]);
            odds += w;
            odds_squared += w * w;
            odds_residual += w * (change - m[i]);
        }
    }
    let want = (treated_change - treated_prediction) / treated_count - odds_residual / odds;
    let kish = odds * odds / odds_squared;

    let (data, query) = augmented_inputs(&pre, &post, treated, &p, &m);
    let result =
        fit(&data, query.with_resampling(DidResamplingScheme::ClusterBootstrap, 199), None, 6);
    let panel = result.panel_did().unwrap();
    close(panel.effect, want, 1e-12, "augmented effect");
    close(panel.augmented.unwrap().2, kish, 1e-12, "comparison size");
    let [lower, upper] = panel.interval_95.expect("the row's interval is published");
    assert!(lower < panel.effect && panel.effect < upper);
    assert_eq!(unit_of(&result).as_deref(), Some(AUGMENTED));
}

// ------------------------------------------------------------------ two-period posterior

/// The facade's two-period change-score posterior at the row's prior scale 100 (the
/// reference's diffuse case; the facade keeps the diffuse variance prior, so the informative
/// case is not a facade input) against the exact Student-t posterior, at the kernel check's
/// Monte Carlo tolerances and draw count.
#[test]
fn the_two_period_posterior_matches_the_exact_student_reference() {
    const DRAWS: usize = 300_000;
    let cases: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/bayesian_panel_did_reference.json"
    ))
    .unwrap();
    let case = cases.as_array().unwrap().iter().find(|c| c["name"] == "panel_diffuse").unwrap();
    assert_eq!(case["coefficient_scale"].as_f64(), Some(100.0));
    let (pre, post_values, treated) =
        (floats(&case["pre"]), floats(&case["post"]), flags(&case["treated"]));
    let (mut outcome, mut groups, mut periods, mut subjects) = (vec![], vec![], vec![], vec![]);
    for (i, label) in labels(pre.len()).into_iter().enumerate() {
        for (after, value) in [(false, pre[i]), (true, post_values[i])] {
            outcome.push(value);
            groups.push(treated[i]);
            periods.push(after);
            subjects.push(Arc::clone(&label));
        }
    }
    let data = TabularData::from_f64_columns([("y", outcome.as_slice())]).unwrap();
    let query = PanelDidQuery::new(OUTCOME, groups, periods, subjects.clone(), subjects);
    let config = BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(100.0);
    let result = fit(&data, query, Some(InferenceMode::Bayesian(config)), 17);
    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().unwrap();
    let summaries = &posterior.summaries;
    let (mean, sd) = (case["mean"].as_f64().unwrap(), case["sd"].as_f64().unwrap());
    assert!((summaries.mean[column] - mean).abs() < 5.0 * sd / (DRAWS as f64).sqrt(), "mean");
    assert!((summaries.sd[column] / sd - 1.0).abs() < 0.02, "sd {}", summaries.sd[column]);
    let (lower, upper) = (case["lower"].as_f64().unwrap(), case["upper"].as_f64().unwrap());
    assert!((summaries.q025[column] - lower).abs() < 0.03 * sd, "lower");
    assert!((summaries.q975[column] - upper).abs() < 0.03 * sd, "upper");
    // Twenty-four subjects are below the row's 44 rows: the result names no unit.
    if let Some(unit) = unit_of(&result) {
        assert_eq!(unit, TWO_PERIOD_POSTERIOR);
    }
}

#[allow(
    clippy::manual_midpoint,
    reason = "Keep the independent oracle in the algebraic form of the reference calculation."
)]
#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The same posterior at the row's size: sixty subjects, thirty per group, whose change scores
/// are `0.5 + 2 [treated] + noise` with a deterministic noise on a pre-period level of its own.
/// The exact Normal-Inverse-Gamma posterior of the group coefficient of the change score on
/// `(1, treated)` is worked out here by the reference's formulas (`L = X'X + I / c^2`,
/// `m = L^-1 X'd`, shape `a0 + n / 2`, scale `b0 + (|d - X m|^2 + |m|^2 / c^2) / 2`, a Student
/// law of `2 a` degrees of freedom with location `m_1` and squared scale `b / a (L^-1)_{11}`),
/// at the reference's variance prior and prior scale 100; the facade's mean, spread and
/// equal-tailed 95% endpoints are held to it at the reference's Monte Carlo tolerances, and the
/// result names the row's unit.
#[test]
fn the_two_period_posterior_at_the_rows_size_matches_the_exact_student_law() {
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:panel_2x2:normal_inverse_gamma_change_score_posterior_prior_scale_100:pointwise_95_posterior_quantiles"
    );
    const DRAWS: usize = 300_000;
    const PER_ARM: usize = 30;
    let cases: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/bayesian_panel_did_reference.json"
    ))
    .unwrap();
    let case = cases.as_array().unwrap().iter().find(|c| c["name"] == "panel_diffuse").unwrap();
    let (c, a0, b0) = (
        case["coefficient_scale"].as_f64().unwrap(),
        case["variance_shape"].as_f64().unwrap(),
        case["variance_scale"].as_f64().unwrap(),
    );
    assert_eq!(c.to_bits(), 100.0_f64.to_bits());
    let n = 2 * PER_ARM;
    let treated: Vec<bool> = (0..n).map(|i| i >= PER_ARM).collect();
    let pre: Vec<f64> = (0..n).map(|i| ((i * 5 + 3) % 13) as f64 / 6.0).collect();
    let change: Vec<f64> = (0..n)
        .map(|i| 0.5 + if treated[i] { 2.0 } else { 0.0 } + ((i * 7) % 11) as f64 / 10.0 - 0.5)
        .collect();
    let (mut outcome, mut groups, mut periods, mut subjects) = (vec![], vec![], vec![], vec![]);
    for (i, label) in labels(n).into_iter().enumerate() {
        for (after, value) in [(false, pre[i]), (true, pre[i] + change[i])] {
            outcome.push(value);
            groups.push(treated[i]);
            periods.push(after);
            subjects.push(Arc::clone(&label));
        }
    }
    let data = TabularData::from_f64_columns([("y", outcome.as_slice())]).unwrap();
    let query = PanelDidQuery::new(OUTCOME, groups, periods, subjects.clone(), subjects);
    let config = BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(100.0);
    let result = fit(&data, query, Some(InferenceMode::Bayesian(config)), 17);
    assert_eq!(unit_of(&result).as_deref(), Some(TWO_PERIOD_POSTERIOR));

    // The exact posterior of the group coefficient on the design (1, treated).
    let (nf, n1) = (n as f64, PER_ARM as f64);
    let precision = [[nf + 1.0 / (c * c), n1], [n1, n1 + 1.0 / (c * c)]];
    let determinant = precision[0][0] * precision[1][1] - precision[0][1] * precision[1][0];
    let inverse = [
        [precision[1][1] / determinant, -precision[0][1] / determinant],
        [-precision[1][0] / determinant, precision[0][0] / determinant],
    ];
    let moments = [
        change.iter().sum::<f64>(),
        change.iter().zip(&treated).filter(|(_, t)| **t).map(|(d, _)| d).sum::<f64>(),
    ];
    let m = [
        inverse[0][0] * moments[0] + inverse[0][1] * moments[1],
        inverse[1][0] * moments[0] + inverse[1][1] * moments[1],
    ];
    let residual: f64 =
        (0..n).map(|i| (change[i] - m[0] - if treated[i] { m[1] } else { 0.0 }).powi(2)).sum();
    let shape = a0 + nf / 2.0;
    let rate = b0 + (residual + (m[0] * m[0] + m[1] * m[1]) / (c * c)) / 2.0;
    let scale = (rate / shape * inverse[1][1]).sqrt();
    let nu = 2.0 * shape;
    let sd = scale * (nu / (nu - 2.0)).sqrt();
    let q = antecedent_stats::power::student_t_upper_quantile(0.025, Some(nu));
    let (lower, upper) = (m[1] - scale * q, m[1] + scale * q);

    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().unwrap();
    let summaries = &posterior.summaries;
    assert!((summaries.mean[column] - m[1]).abs() < 5.0 * sd / (DRAWS as f64).sqrt(), "mean");
    assert!((summaries.sd[column] / sd - 1.0).abs() < 0.02, "sd {}", summaries.sd[column]);
    assert!((summaries.q025[column] - lower).abs() < 0.03 * sd, "lower");
    assert!((summaries.q975[column] - upper).abs() < 0.03 * sd, "upper");
}

// ------------------------------------------------------------------ covariate adjusted

/// One binary covariate: covariate 0 holds three treated and four comparison units, covariate
/// 1 three treated and two comparison units, each hand unit repeated `copies` times. Returns
/// the panel, its query parts and the closed-form contrast: the treated mean change minus the
/// comparison mean change standardised to the treated covariate shares (one half each).
fn adjusted_panel(copies: usize) -> (TabularData, Vec<bool>, Vec<bool>, Vec<Arc<str>>, f64) {
    let cohorts = [2_i64, 2, 2, 0, 0, 0, 0, 2, 2, 2, 0, 0];
    let x = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let change = |unit: usize| -> f64 {
        0.4 + 0.9 * x[unit]
            + ((5 * unit + 2) % 7) as f64 * 0.11
            + if cohorts[unit] == 2 { 1.5 } else { 0.0 }
    };
    let (mut y, mut covariate, mut treated, mut post, mut units) =
        (vec![], vec![], vec![], vec![], vec![]);
    let (mut treated_sum, mut treated_count) = (0.0, 0.0);
    let mut cells = [[0.0_f64; 2]; 2];
    for copy in 0..copies {
        for unit in 0..cohorts.len() {
            let label: Arc<str> = Arc::from(format!("h{copy:02}_{unit:02}"));
            let level = usize::from(x[unit] > 0.5);
            if cohorts[unit] == 2 {
                treated_sum += change(unit);
                treated_count += 1.0;
            } else {
                cells[level][0] += change(unit);
                cells[level][1] += 1.0;
            }
            for after in [false, true] {
                y.push(unit as f64 * 0.2 + if after { change(unit) } else { 0.0 });
                covariate.push(x[unit]);
                treated.push(cohorts[unit] == 2);
                post.push(after);
                units.push(Arc::clone(&label));
            }
        }
    }
    let want = treated_sum / treated_count
        - 0.5 * (cells[0][0] / cells[0][1])
        - 0.5 * (cells[1][0] / cells[1][1]);
    let data =
        TabularData::from_f64_columns([("y", y.as_slice()), ("x", covariate.as_slice())]).unwrap();
    (data, treated, post, units, want)
}

/// With one binary covariate the outcome regression and the logistic propensity are both
/// saturated, so each nuisance method publishes the standardised closed-form contrast, its
/// largest fitted comparison propensity is the largest treated share of a covariate cell
/// (3/5), and the result names that method's row.
#[test]
fn every_covariate_adjusted_method_publishes_the_standardised_closed_form() {
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:covariate_adjusted_two_period:outcome_regression_cluster_multiplier_refit:pointwise_95_student_interval"
    );
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:covariate_adjusted_two_period:inverse_probability_weighting_cluster_multiplier_refit:pointwise_95_student_interval"
    );
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:covariate_adjusted_two_period:doubly_robust_cluster_multiplier_refit:pointwise_95_student_interval"
    );
    let (data, treated, post, units, want) = adjusted_panel(17);
    for (nuisance, method) in [
        (DidNuisanceMethod::OutcomeRegression, "outcome_regression"),
        (DidNuisanceMethod::InverseProbabilityWeighting, "inverse_probability_weighting"),
        (DidNuisanceMethod::DoublyRobust, "doubly_robust"),
    ] {
        let query = PanelDidQuery::covariate_adjusted_two_period(
            OUTCOME,
            treated.clone(),
            post.clone(),
            units.clone(),
            units.clone(),
            vec![VariableId::from_raw(1)],
            nuisance,
        )
        .with_resampling(DidResamplingScheme::ClusterMultiplier, 199);
        let result = fit(&data, query, None, 5);
        let rollout = result.quasi_rollout().expect("a rollout payload");
        let overall = rollout.overall().unwrap();
        assert!((overall.estimate - want).abs() < 1e-6, "{method}: {} vs {want}", overall.estimate);
        let overlap = rollout.diagnostic("comparison_propensity_max").unwrap();
        assert!((overlap - 0.6).abs() < 1e-6, "{method}: overlap {overlap}");
        assert!(overall.interval.is_some(), "{method}: the row's interval is published");
        let key = format!(
            "difference_in_differences:covariate_adjusted_two_period:\
             {method}_cluster_multiplier_refit:pointwise_95_student_interval"
        );
        assert_eq!(unit_of(&result), Some(key), "{method}");
    }
}

// ------------------------------------------------------------------ staggered rollout

/// The hand cohorts `0, 0, 0, 2, 2, 3, 3` over three periods, each hand unit repeated
/// `copies` times: the panel's outcome column and its unit, period and cohort labels.
fn hand_rollout(
    copies: usize,
    outcome: impl Fn(usize, i64) -> f64,
) -> (TabularData, Vec<Arc<str>>, Vec<i64>, Vec<i64>) {
    let (mut y, mut units, mut periods, mut cohorts) = (vec![], vec![], vec![], vec![]);
    for copy in 0..copies {
        for (unit, cohort) in HAND_COHORTS.iter().enumerate() {
            let label: Arc<str> = Arc::from(format!("h{copy:02}_{unit}"));
            for period in 1..=3_i64 {
                y.push(outcome(unit, period));
                units.push(Arc::clone(&label));
                periods.push(period);
                cohorts.push(*cohort);
            }
        }
    }
    (TabularData::from_f64_columns([("y", y.as_slice())]).unwrap(), units, periods, cohorts)
}

const HAND_COHORTS: [i64; 7] = [0, 0, 0, 2, 2, 3, 3];
/// Copies of each hand unit: 105 never-treated units and 70 in each adopting cohort over three
/// periods, 245 clusters and 735 rows, which meet every staggered row.
const COPIES: usize = 35;

fn rollout_query(
    panel: &(TabularData, Vec<Arc<str>>, Vec<i64>, Vec<i64>),
    estimator: RolloutDidEstimator,
    comparison: DidComparisonGroup,
) -> PanelDidQuery {
    let (_, units, periods, cohorts) = panel;
    PanelDidQuery::heterogeneity_robust(
        OUTCOME,
        units.clone(),
        units.clone(),
        periods.clone(),
        cohorts.clone(),
        HeterogeneityRobustDid {
            estimator,
            comparison,
            aggregation: DidAggregation::Simple,
            ..HeterogeneityRobustDid::default()
        },
    )
}

/// The group-time cell of a rollout result.
fn cell(result: &StudyResult, group: i64, period: i64) -> f64 {
    result
        .quasi_rollout()
        .unwrap()
        .effects
        .iter()
        .find(|effect| {
            matches!(effect.kind, DesignEffectKind::GroupTime)
                && effect.group == Some(group)
                && effect.period == Some(period)
        })
        .unwrap_or_else(|| panic!("the rollout reports cell {group},{period}"))
        .estimate
}

/// The 2x2 contrasts and their simple aggregate, computed here from the outcome table, against
/// the Callaway-Sant'Anna (never-treated bootstrap, not-yet-treated multiplier) and
/// Sun-Abraham fits through the facade; and the imputation fit on an exactly additive untreated
/// outcome, which returns the planted effects 1, 2 and 1. Each result names its row.
#[test]
fn every_rollout_estimator_publishes_the_hand_computed_contrasts() {
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:staggered_heterogeneity_robust:callaway_santanna_never_treated_cluster_bootstrap_refit:simple_aggregate_pointwise_95_student_interval"
    );
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:staggered_heterogeneity_robust:callaway_santanna_not_yet_treated_cluster_multiplier_refit:simple_aggregate_pointwise_95_student_interval"
    );
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:staggered_heterogeneity_robust:sun_abraham_never_treated_cluster_multiplier_refit:simple_aggregate_pointwise_95_student_interval"
    );
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:staggered_heterogeneity_robust:imputation_not_yet_treated_cluster_multiplier_refit:simple_aggregate_pointwise_95_student_interval"
    );
    let y = |unit: usize, period: i64| -> f64 {
        let cohort = HAND_COHORTS[unit];
        let wobble = ((7 * unit as i64 + 3 * period) % 5) as f64 * 0.1;
        let effect =
            if cohort > 0 && period >= cohort { 1.0 + (period - cohort) as f64 } else { 0.0 };
        unit as f64 * 0.3 + 0.5 * period as f64 + wobble + effect
    };
    // Repetition leaves every cohort mean unchanged, so the means run over the hand units.
    let mean_change = |members: &[i64], period: i64, base: i64| -> f64 {
        let units: Vec<usize> =
            (0..HAND_COHORTS.len()).filter(|u| members.contains(&HAND_COHORTS[*u])).collect();
        units.iter().map(|u| y(*u, period) - y(*u, base)).sum::<f64>() / units.len() as f64
    };
    let contrast = |group: i64, period: i64, base: i64, controls: &[i64]| -> f64 {
        mean_change(&[group], period, base) - mean_change(controls, period, base)
    };
    let never = [contrast(2, 2, 1, &[0]), contrast(2, 3, 1, &[0]), contrast(3, 3, 2, &[0])];
    let not_yet = [contrast(2, 2, 1, &[0, 3]), never[1], never[2]];
    let panel = hand_rollout(COPIES, y);
    for (estimator, comparison, scheme, cells, method) in [
        (
            RolloutDidEstimator::CallawaySantAnna,
            DidComparisonGroup::NeverTreated,
            DidResamplingScheme::ClusterBootstrap,
            never,
            "callaway_santanna_never_treated_cluster_bootstrap_refit",
        ),
        (
            RolloutDidEstimator::CallawaySantAnna,
            DidComparisonGroup::NotYetTreated,
            DidResamplingScheme::ClusterMultiplier,
            not_yet,
            "callaway_santanna_not_yet_treated_cluster_multiplier_refit",
        ),
        (
            RolloutDidEstimator::SunAbraham,
            DidComparisonGroup::NeverTreated,
            DidResamplingScheme::ClusterMultiplier,
            never,
            "sun_abraham_never_treated_cluster_multiplier_refit",
        ),
    ] {
        let query = rollout_query(&panel, estimator, comparison).with_resampling(scheme, 199);
        let result = fit(&panel.0, query, None, 3);
        for ((group, period), want) in [(2, 2), (2, 3), (3, 3)].into_iter().zip(cells) {
            let got = cell(&result, group, period);
            assert!((got - want).abs() < 1e-10, "{method} cell {group},{period}: {got} vs {want}");
        }
        // Both adopting cohorts hold the same number of units: the aggregate is the cell mean.
        let aggregate = cells.iter().sum::<f64>() / 3.0;
        let overall = result.quasi_rollout().unwrap().overall().unwrap();
        assert!((overall.estimate - aggregate).abs() < 1e-10, "{method} aggregate");
        assert!(overall.interval.is_some(), "{method}: the row's interval is published");
        let key = format!(
            "difference_in_differences:staggered_heterogeneity_robust:{method}:\
             simple_aggregate_pointwise_95_student_interval"
        );
        assert_eq!(unit_of(&result), Some(key), "{method}");
    }

    let additive = |unit: usize, period: i64| -> f64 {
        let cohort = HAND_COHORTS[unit];
        let effect =
            if cohort > 0 && period >= cohort { 1.0 + (period - cohort) as f64 } else { 0.0 };
        unit as f64 * 0.3 + 0.5 * (period * period) as f64 + effect
    };
    let panel = hand_rollout(COPIES, additive);
    let query =
        rollout_query(&panel, RolloutDidEstimator::Imputation, DidComparisonGroup::NotYetTreated)
            .with_resampling(DidResamplingScheme::ClusterMultiplier, 199);
    let result = fit(&panel.0, query, None, 3);
    let overall = result.quasi_rollout().unwrap().overall().unwrap();
    assert!((overall.estimate - 4.0 / 3.0).abs() < 1e-8, "imputation {}", overall.estimate);
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "difference_in_differences:staggered_heterogeneity_robust:\
             imputation_not_yet_treated_cluster_multiplier_refit:\
             simple_aggregate_pointwise_95_student_interval"
        )
    );
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// One cohort against never-treated units (thirty and forty hand units, each repeated five
/// times): the flat-Dirichlet posterior of the difference of two weighted means has the
/// plug-in contrast as its mean and, for each arm of `m` units, the variance
/// `sum (d - mean)^2 / (m (m + 1))`. With no cohort adopting later the not-yet-treated
/// comparison is the never-treated one, which is the row's.
#[test]
fn the_rollout_bayesian_bootstrap_matches_the_dirichlet_moments_of_a_two_by_two() {
    antecedent::evidence_unit!(
        "graphless",
        "difference_in_differences:staggered_heterogeneity_robust:bayesian_bootstrap_callaway_santanna_not_yet_treated:simple_aggregate_pointwise_95_posterior_quantiles"
    );
    const DRAWS: usize = 4_000;
    let change = |unit: usize| -> f64 {
        ((13 * unit + 5) % 17) as f64 * 0.25 + if unit < 30 { 2.0 } else { 0.0 }
    };
    let (mut y, mut units, mut periods, mut cohorts) = (vec![], vec![], vec![], vec![]);
    let (mut treated_changes, mut control_changes) = (vec![], vec![]);
    for copy in 0..5 {
        for unit in 0..70 {
            let label: Arc<str> = Arc::from(format!("b{copy}_{unit:02}"));
            if unit < 30 {
                treated_changes.push(change(unit));
            } else {
                control_changes.push(change(unit));
            }
            for period in 1..=2_i64 {
                y.push(unit as f64 * 0.1 + if period == 2 { change(unit) } else { 0.0 });
                units.push(Arc::clone(&label));
                periods.push(period);
                cohorts.push(if unit < 30 { 2 } else { 0 });
            }
        }
    }
    let arm = |changes: &[f64]| -> (f64, f64) {
        let m = changes.len() as f64;
        let mean = changes.iter().sum::<f64>() / m;
        (mean, changes.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (m * (m + 1.0)))
    };
    let ((treated, treated_variance), (control, control_variance)) =
        (arm(&treated_changes), arm(&control_changes));
    let panel =
        (TabularData::from_f64_columns([("y", y.as_slice())]).unwrap(), units, periods, cohorts);
    let query = rollout_query(
        &panel,
        RolloutDidEstimator::CallawaySantAnna,
        DidComparisonGroup::NotYetTreated,
    );
    let config = BayesianConfig::conjugate().n_draws(DRAWS);
    let result = fit(&panel.0, query, Some(InferenceMode::Bayesian(config)), 5);
    let posterior = result.posterior.as_ref().expect("a posterior");
    let draws = posterior.draws.column(posterior.effect_column().unwrap()).unwrap();
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let variance = draws.iter().map(|draw| (draw - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let want = treated_variance + control_variance;
    assert!((mean - (treated - control)).abs() < 5.0 * (want / n).sqrt(), "mean {mean}");
    assert!((variance / want - 1.0).abs() < 0.1, "variance {variance} against {want}");
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "difference_in_differences:staggered_heterogeneity_robust:\
             bayesian_bootstrap_callaway_santanna_not_yet_treated:\
             simple_aggregate_pointwise_95_posterior_quantiles"
        )
    );
}
