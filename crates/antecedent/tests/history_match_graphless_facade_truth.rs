//! Facade truth for the within-period history-match graphless rows: the matched contrast's
//! fixed-b Newey-West period interval and the period-adjusted history outcome model's
//! posterior, each reached through the public study facade and checked against the
//! independent truth its kernel check uses.
//!
//! * The period interval: the three-period hand case whose contrast, Newey-West standard error,
//!   bandwidth and Kiefer-Vogelsang critical value are worked out by hand.
//! * The outcome model: the exact Normal-Inverse-Gamma posterior frozen in
//!   `antecedent-estimate/tests/oracle_data/history_outcome_model_reference.json`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::cast_precision_loss, reason = "draw counts are small")]

use antecedent::prelude::ExecutionContext;
use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, EstimatorId, InferenceMode, Study, StudyResult};
use antecedent_core::{CausalQuery, HistoryMatchQuery, VariableId};
use antecedent_data::TabularData;
use serde_json::Value;

const Z975: f64 = 1.959_963_984_540_054;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// History columns `0..histories`, then the outcome, the treated flag and the period.
fn history_query(histories: u32) -> HistoryMatchQuery {
    HistoryMatchQuery {
        outcome: v(histories),
        treated: v(histories + 1),
        history: (0..histories).map(v).collect::<Vec<_>>().into(),
        period: Some(v(histories + 2)),
        weight: None,
        caliper: None,
    }
}

fn unit_of(result: &StudyResult) -> Option<String> {
    result.unit().map(UnitRef::record_id)
}

/// One treated and one control unit per period at equal scores, so each pair difference is
/// the treated minus the control outcome: 1, 3, 2. The contrast is 2; the period residuals
/// -1, 1, 0 with three periods give the Bartlett lag `floor(4 (3/100)^(2/9)) = 1`, the meat
/// `1 + 1 + 2 (1/2)(-1) = 1` and the variance `1 (3/2) / 3^2 = 1/6`; the lag's share 2/3 of
/// the periods gives the fixed-b critical value
/// `1.96 + 2.9694 (2/3) + 0.4160 (4/9) - 0.5324 (8/27)`, rescaled to the exact normal
/// quantile.
#[test]
fn the_period_interval_publishes_the_hand_computed_newey_west_fixed_b_arithmetic() {
    let (mut history, mut outcome, mut treated, mut period) = (vec![], vec![], vec![], vec![]);
    for (index, (treated_outcome, control_outcome)) in
        [(1.0, 0.0), (4.0, 1.0), (3.0, 1.0)].into_iter().enumerate()
    {
        for (arm, value) in [(1.0, treated_outcome), (0.0, control_outcome)] {
            history.push(0.5);
            outcome.push(value);
            treated.push(arm);
            period.push(index as f64 + 1.0);
        }
    }
    let data = TabularData::from_f64_columns([
        ("h0", history.as_slice()),
        ("y", outcome.as_slice()),
        ("treated", treated.as_slice()),
        ("period", period.as_slice()),
    ])
    .unwrap();
    let ctx = ExecutionContext::for_tests(61);
    let study = Study::tabular(data.clone())
        .query(CausalQuery::HistoryMatch(history_query(1)))
        .build()
        .unwrap();
    let result = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
    let fit = result.history_match().expect("a history-match payload");
    let expected = (1.0_f64 / 6.0).sqrt();
    assert!((fit.contrast - 2.0).abs() < 1e-14, "{}", fit.contrast);
    assert_eq!(fit.serial_bandwidth, 1);
    assert_eq!(&*fit.pair_periods, &[1, 2, 3]);
    let se = fit.serial_standard_error.expect("three matched periods");
    assert!((se - expected).abs() < 1e-14, "{se}");
    let critical =
        Z975 * (1.96 + 2.9694 * (2.0 / 3.0) + 0.4160 * (4.0 / 9.0) - 0.5324 * (8.0 / 27.0)) / 1.96;
    assert!((fit.interval_lower.unwrap() - (2.0 - critical * expected)).abs() < 1e-13);
    assert!((fit.interval_upper.unwrap() - (2.0 + critical * expected)).abs() < 1e-13);
    // Three periods of one pair are below the row's eight periods of 25 pairs: the result
    // names its unit only where the row admits it.
    if let Some(unit) = unit_of(&result) {
        assert_eq!(
            unit,
            "history_match:within_period_nearest_history:period_newey_west_fixed_b:\
             pointwise_95_fixed_b_interval"
        );
    }
}

/// The facade's period history outcome model at the row's prior scale 10 against the exact
/// Student-t posterior of the effect on the treated, at the kernel check's Monte Carlo
/// tolerances and draw count. The reference's three treated units in a period with no control
/// are reported, not fitted; they are left out here, which leaves the fitted design and its
/// posterior unchanged and lets the route decide its row (it decides it only when every
/// treated unit is fitted).
#[test]
fn the_history_outcome_model_posterior_matches_the_exact_reference() {
    const DRAWS: usize = 300_000;
    let reference: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/history_outcome_model_reference.json"
    ))
    .unwrap();
    assert_eq!(reference["prior_scale"].as_f64(), Some(10.0));
    let unused: Vec<usize> = reference["unused_treated"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| usize::try_from(i.as_u64().unwrap()).unwrap())
        .collect();
    let units: Vec<&Value> = reference["units"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(i, _)| !unused.contains(i))
        .map(|(_, unit)| unit)
        .collect();
    assert_eq!(units.len() as u64, reference["rows"].as_u64().unwrap());
    let length = units[0]["history"].as_array().unwrap().len();
    let mut columns: Vec<(String, Vec<f64>)> =
        (0..length).map(|k| (format!("h{k}"), Vec::new())).collect();
    for name in ["y", "treated", "period"] {
        columns.push((name.to_owned(), Vec::new()));
    }
    for unit in &units {
        let history = unit["history"].as_array().unwrap();
        for (k, value) in history.iter().enumerate() {
            columns[k].1.push(value.as_f64().unwrap());
        }
        columns[length].1.push(unit["outcome"].as_f64().unwrap());
        columns[length + 1].1.push(if unit["treated"].as_bool().unwrap() { 1.0 } else { 0.0 });
        columns[length + 2].1.push(unit["period"].as_i64().unwrap() as f64);
    }
    let data = TabularData::from_f64_columns(
        columns.iter().map(|(name, values)| (name.as_str(), values.as_slice())),
    )
    .unwrap();
    let histories = u32::try_from(length).unwrap();
    let config = BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(10.0);
    let ctx = ExecutionContext::for_tests(13);
    let study = Study::tabular(data.clone())
        .query(CausalQuery::HistoryMatch(history_query(histories)))
        .inference(InferenceMode::Bayesian(config))
        .estimator(EstimatorId::BayesianPeriodHistoryOutcomeModel)
        .build()
        .unwrap();
    let result = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().unwrap();
    let (mean, sd) = (posterior.summaries.mean[column], posterior.summaries.sd[column]);
    let (r_mean, r_sd) = (reference["mean"].as_f64().unwrap(), reference["sd"].as_f64().unwrap());
    let root = (DRAWS as f64).sqrt();
    assert!((mean - r_mean).abs() < 5.0 * r_sd / root, "mean {mean} vs {r_mean}");
    assert!((sd / r_sd - 1.0).abs() < 8.0 / root, "sd {sd} vs {r_sd}");
    // 72 units are below the row's 135 rows: the result names its unit only where the row
    // admits it.
    if let Some(unit) = unit_of(&result) {
        assert_eq!(
            unit,
            "history_match:within_period_history_outcome_model:\
             conjugate_gaussian_period_outcome_model_prior_scale_10:\
             pointwise_95_posterior_quantiles"
        );
    }
}
