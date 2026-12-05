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

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
/// The period interval at the row's size: eight periods of thirty matched pairs, every unit
/// carrying the same history so that each treated unit meets a control of its own period, and
/// every control of a period carrying one outcome, so the matched difference of a pair is its
/// treated outcome less that period's control level whichever control the tie picks. The hand
/// arithmetic is the three-period case's: the contrast is the mean pair difference, a period's
/// residual is the sum of its pairs' differences less the contrast, the Bartlett lag is
/// `floor(4 (T / 100)^(2/9))`, the meat is `sum r_t^2 + 2 sum_l (1 - l / (lag + 1)) sum_t r_t
/// r_{t-l}`, the variance is `meat T / (T - 1) / n^2` and the critical value is the
/// Kiefer-Vogelsang one at `b = (lag + 1) / T`, rescaled to the exact normal quantile.
#[test]
fn the_period_interval_at_the_rows_size_matches_the_hand_computed_newey_west_fixed_b_arithmetic() {
    antecedent::evidence_unit!(
        "graphless",
        "history_match:within_period_nearest_history:period_newey_west_fixed_b:pointwise_95_fixed_b_interval"
    );
    const PERIODS: usize = 8;
    const PAIRS: usize = 30;
    let level = [1.0, 3.0, 2.0, 4.0, 1.0, 5.0, 2.0, 3.0];
    let (mut history, mut outcome, mut treated, mut period) = (vec![], vec![], vec![], vec![]);
    let mut differences = vec![vec![0.0_f64; PAIRS]; PERIODS];
    for t in 0..PERIODS {
        let control = 1.0 + 0.3 * (t as f64 + 1.0);
        for i in 0..PAIRS {
            let value = control + level[t] + 0.1 * ((i % 5) as f64 - 2.0);
            differences[t][i] = value - control;
            for (arm, y) in [(1.0, value), (0.0, control)] {
                history.push(0.5);
                outcome.push(y);
                treated.push(arm);
                period.push(t as f64 + 1.0);
            }
        }
    }
    let data = TabularData::from_f64_columns([
        ("h0", history.as_slice()),
        ("y", outcome.as_slice()),
        ("treated", treated.as_slice()),
        ("period", period.as_slice()),
    ])
    .unwrap();
    let ctx = ExecutionContext::for_tests(62);
    let study = Study::tabular(data.clone())
        .query(CausalQuery::HistoryMatch(history_query(1)))
        .build()
        .unwrap();
    let result = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
    let fit = result.history_match().expect("a history-match payload");

    let pairs = (PERIODS * PAIRS) as f64;
    let contrast = differences.iter().flatten().sum::<f64>() / pairs;
    let residual: Vec<f64> =
        differences.iter().map(|row| row.iter().map(|d| d - contrast).sum()).collect();
    let periods = PERIODS as f64;
    let lag =
        ((4.0 * (periods / 100.0).powf(2.0 / 9.0)).floor().max(1.0) as usize).min(PERIODS - 1);
    let mut meat: f64 = residual.iter().map(|r| r * r).sum();
    for l in 1..=lag {
        let weight = 1.0 - l as f64 / (lag as f64 + 1.0);
        let cross: f64 = (l..PERIODS).map(|t| residual[t] * residual[t - l]).sum();
        meat += 2.0 * weight * cross;
    }
    let standard_error = (meat * periods / (periods - 1.0) / (pairs * pairs)).sqrt();
    let b = (lag as f64 + 1.0) / periods;
    let critical = Z975 * (1.96 + 2.9694 * b + 0.4160 * b * b - 0.5324 * b * b * b) / 1.96;

    let close = |got: f64, want: f64, what: &str| {
        assert!((got - want).abs() <= 1e-11 * want.abs().max(1.0), "{what}: {got} vs {want}");
    };
    close(fit.contrast, contrast, "contrast");
    assert_eq!(fit.serial_bandwidth, lag);
    close(fit.serial_standard_error.expect("eight matched periods"), standard_error, "se");
    close(fit.interval_lower.unwrap(), contrast - critical * standard_error, "lower");
    close(fit.interval_upper.unwrap(), contrast + critical * standard_error, "upper");
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "history_match:within_period_nearest_history:period_newey_west_fixed_b:\
             pointwise_95_fixed_b_interval"
        )
    );
}

/// Solve `a x = rhs` by Gauss-Jordan elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut rhs: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs())).unwrap();
        a.swap(col, pivot);
        rhs.swap(col, pivot);
        let d = a[col][col];
        for j in 0..n {
            a[col][j] /= d;
        }
        for value in &mut rhs[col] {
            *value /= d;
        }
        for i in 0..n {
            if i != col {
                let f = a[i][col];
                for j in 0..n {
                    a[i][j] -= f * a[col][j];
                }
                for j in 0..rhs[i].len() {
                    rhs[i][j] -= f * rhs[col][j];
                }
            }
        }
    }
    rhs
}

#[allow(
    clippy::manual_midpoint,
    reason = "Keep the independent oracle in the algebraic form of the reference calculation."
)]
#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// The outcome model at the row's size, on the frozen reference's generator
/// (`history_outcome_model_reference.py`: three histories, calendar periods 10, 20 and 30, a
/// treated share of three sevenths, an outcome linear in the history score within a period with
/// a treatment effect linear in the score) run over 150 units, every period holding both arms.
/// The exact Normal-Inverse-Gamma posterior of the treatment coefficient is worked out by the
/// reference's formulas over the design `(1, treated, score, period 20, period 30,
/// treated (score - treated mean score))` at the reference's variance prior and prior scale 10,
/// and the facade's mean, spread and equal-tailed 95% endpoints are held to it at the kernel
/// check's Monte Carlo tolerances.
#[test]
fn the_history_outcome_model_posterior_at_the_rows_size_matches_the_exact_student_law() {
    antecedent::evidence_unit!(
        "graphless",
        "history_match:within_period_history_outcome_model:conjugate_gaussian_period_outcome_model_prior_scale_10:pointwise_95_posterior_quantiles"
    );
    const DRAWS: usize = 200_000;
    const UNITS: usize = 150;
    const C0: f64 = 10.0;
    let rows: Vec<(Vec<f64>, f64, bool, i64)> = (0..UNITS)
        .map(|i| {
            let period = [10_i64, 20, 30][i % 3];
            let treated = (i * 5 + 1) % 7 < 3;
            let history: Vec<f64> = (0..3)
                .map(|j| (((i * (3 + j) + 2 * j) % 11) as f64 - 5.0) / 5.0 + 0.4 * (i % 3) as f64)
                .collect();
            let score = history.iter().sum::<f64>() / 3.0;
            let outcome = 1.0
                + 0.3 * (period / 10) as f64
                + 1.1 * score
                + if treated { 1.6 + 0.5 * score } else { 0.0 }
                + 0.3 * ((((i * 13 + 4) % 17) as f64) - 8.0) / 8.0;
            (history, outcome, treated, period)
        })
        .collect();
    let treated_units = rows.iter().filter(|row| row.2).count();
    assert!((50..=UNITS - 50).contains(&treated_units), "{treated_units} treated units");
    let mean_score = |row: &(Vec<f64>, f64, bool, i64)| row.0.iter().sum::<f64>() / 3.0;
    let treated_mean =
        rows.iter().filter(|row| row.2).map(mean_score).sum::<f64>() / treated_units as f64;
    let design: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| {
            let score = mean_score(row);
            vec![
                1.0,
                f64::from(u8::from(row.2)),
                score,
                f64::from(u8::from(row.3 == 20)),
                f64::from(u8::from(row.3 == 30)),
                if row.2 { score - treated_mean } else { 0.0 },
            ]
        })
        .collect();
    let y: Vec<f64> = rows.iter().map(|row| row.1).collect();
    let p = 6;
    let mut precision = vec![vec![0.0; p]; p];
    let mut xty = vec![vec![0.0]; p];
    for (x, target) in design.iter().zip(&y) {
        for a in 0..p {
            xty[a][0] += x[a] * target;
            for b in 0..p {
                precision[a][b] += x[a] * x[b];
            }
        }
    }
    for a in 0..p {
        precision[a][a] += 1.0 / (C0 * C0);
    }
    let mn: Vec<f64> = solve(precision.clone(), xty).into_iter().map(|row| row[0]).collect();
    let identity: Vec<Vec<f64>> =
        (0..p).map(|a| (0..p).map(|b| f64::from(u8::from(a == b))).collect()).collect();
    let vn = solve(precision, identity);
    let fitted_error: f64 = design
        .iter()
        .zip(&y)
        .map(|(x, target)| (target - x.iter().zip(&mn).map(|(a, b)| a * b).sum::<f64>()).powi(2))
        .sum();
    let an = 1e-3 + UNITS as f64 / 2.0;
    let bn = 1e-3 + (fitted_error + mn.iter().map(|m| m * m).sum::<f64>() / (C0 * C0)) / 2.0;
    let scale = (bn / an * vn[1][1]).sqrt();
    let nu = 2.0 * an;
    let sd = scale * (nu / (nu - 2.0)).sqrt();
    let q = antecedent_stats::power::student_t_upper_quantile(0.025, Some(nu));

    let columns: Vec<Vec<f64>> = (0..3)
        .map(|j| rows.iter().map(|row| row.0[j]).collect())
        .chain([
            y.clone(),
            rows.iter().map(|row| f64::from(u8::from(row.2))).collect(),
            rows.iter().map(|row| row.3 as f64).collect(),
        ])
        .collect();
    let names = ["h0", "h1", "h2", "y", "treated", "period"];
    let data = TabularData::from_f64_columns(
        names.iter().zip(&columns).map(|(name, values)| (*name, values.as_slice())),
    )
    .unwrap();
    let config = BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(10.0);
    let ctx = ExecutionContext::for_tests(13);
    let study = Study::tabular(data.clone())
        .query(CausalQuery::HistoryMatch(history_query(3)))
        .inference(InferenceMode::Bayesian(config))
        .estimator(EstimatorId::BayesianPeriodHistoryOutcomeModel)
        .build()
        .unwrap();
    let result = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().unwrap();
    let summaries = &posterior.summaries;
    let root = (DRAWS as f64).sqrt();
    assert!((summaries.mean[column] - mn[1]).abs() < 5.0 * sd / root, "mean");
    assert!((summaries.sd[column] / sd - 1.0).abs() < 8.0 / root, "sd {}", summaries.sd[column]);
    assert!((summaries.q025[column] - (mn[1] - scale * q)).abs() < 0.03 * sd, "lower");
    assert!((summaries.q975[column] - (mn[1] + scale * q)).abs() < 0.03 * sd, "upper");
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "history_match:within_period_history_outcome_model:\
             conjugate_gaussian_period_outcome_model_prior_scale_10:\
             pointwise_95_posterior_quantiles"
        )
    );
}
