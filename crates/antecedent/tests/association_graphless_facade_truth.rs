//! The published slope uncertainty of the descriptive association, through the study facade,
//! against the definition-level truths the estimator's own reference test reads.
//!
//! Each support row of family `association` is executed through `Study::tabular` or
//! `Study::series` and the retained prepared handle, and the slope term the result publishes is
//! compared with an independent truth:
//!
//! * the series rows read the frozen references of
//!   `antecedent-estimate/tests/oracle_data/estimate_association_reference.json` (exact rational
//!   and 80-digit recomputations from each case's data and the library's frozen draws) at the
//!   reference test's tolerance;
//! * the table rows, whose frozen cases all sit outside the row's shape (a conditioning column,
//!   two predictors, weights or a resample that did not fit), recompute the same definitions by
//!   hand on a 120-row line that the row admits: the leverage-adjusted influence error with its
//!   Student-t factor, the bootstrap-t interval on the library's row-resample stream, and the
//!   closed-form Normal-Inverse-Gamma Student-t marginal.
//!
//! A run the row admits hands back a result naming its graphless unit; a frozen series case is
//! below the row's row threshold, so its unit is decided (not admitted) and declared here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "fixture indices and counts convert exactly at these sizes"
)]

use antecedent::analysis::StudyBuilder;
use antecedent::support::UnitRef;
use antecedent::{
    AssociationQuery, BayesianConfig, CausalQuery, InferenceMode, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{
    AssociationFunctional, AssociationOutcome, DeclaredSamplingDesign, ExecutionContext,
    StreamDomain, VariableId, derive_stream,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_estimate::AssociationTerm;
use serde_json::Value;

/// The seed of the reference test, whose frozen draws are the library's streams at it.
const SEED: u64 = 17;
/// The stream index of the estimator's bootstrap replicates (pinned by the reference test).
const BOOTSTRAP_STREAM: u64 = 0xA550_C001;
/// The reference test's tolerance for a continuous outcome.
const FROZEN_TOLERANCE: f64 = 1e-9;
/// Hand recomputation in binary64 sums the rows in another order than the estimator, so it is
/// held to a relative 1e-8 rather than the 1e-9 the exact references allow.
const HAND_TOLERANCE: f64 = 1e-8;

const STATIC_STANDARD_ERROR: &str = "association:cross_section_linear_slope:sandwich_leverage_student:slope_standard_error_95_normal_reference_interval";
const STATIC_STUDENTIZED_SPREAD: &str =
    "association:cross_section_linear_slope:bootstrap_row:slope_95_studentized_spread";
const STATIC_CONJUGATE: &str = "association:cross_section_linear_slope:conjugate_normal_inverse_gamma:slope_95_posterior_equal_tailed_interval";
const SERIES_STANDARD_ERROR: &str = "association:series_linear_slope:sandwich_newey_west:slope_standard_error_95_normal_reference_interval";
const SERIES_FIXED_B_SPREAD: &str =
    "association:series_linear_slope:bootstrap_circular_block:slope_95_fixed_b_percentile_spread";
const SERIES_BLOCK_POSTERIOR: &str =
    "association:series_linear_slope:bayesian_bootstrap:slope_95_posterior_equal_tailed_interval";

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    let scale = want.abs().max(1e-12);
    assert!(
        (got - want).abs() <= rel * scale,
        "{what}: got {got:e} want {want:e} (rel {:e})",
        (got - want).abs() / scale
    );
}

fn query() -> AssociationQuery {
    AssociationQuery::new(v(0), [v(1)])
        .with_functional(AssociationFunctional::Coefficients)
        .with_outcome_scale(AssociationOutcome::Continuous)
}

fn settle(builder: StudyBuilder) -> StudyBuilder {
    builder.query(CausalQuery::Association(query())).refute(RefuteSuite::None)
}

fn slope(result: &StudyResult) -> &AssociationTerm {
    let payload = result.association().expect("an association payload");
    assert_eq!(payload.estimate.selection.analysis.as_str(), "linear_regression");
    assert_eq!(payload.estimate.terms.len(), 2);
    &payload.estimate.terms[1]
}

fn unit_of(result: &StudyResult) -> Option<String> {
    result.unit().map(UnitRef::record_id)
}

// ------------------------------------------------------------------------ frozen series cases

fn reference_case(section: &str, name: &str) -> Value {
    let reference: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/estimate_association_reference.json"
    ))
    .unwrap();
    reference[section]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("reference case {name}"))
        .clone()
}

fn column(case: &Value, name: &str) -> Vec<f64> {
    case["columns"][name].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

/// The case's outcome `y` and predictor `x` as one series (`y` is variable 0, `x` variable 1).
fn series_of(case: &Value) -> TimeSeriesData {
    assert_eq!(case["modality"], "series");
    assert_eq!(case["outcome"], "y");
    assert_eq!(case["predictors"].as_array().unwrap(), &[Value::from("x")]);
    assert!(case["conditioning"].as_array().unwrap().is_empty() && case["weight"].is_null());
    let (y, x) = (column(case, "y"), column(case, "x"));
    TimeSeriesData::from_f64_columns([("y", &y[..]), ("x", &x[..])], 1_000_000_000).unwrap()
}

fn run_series(case: &Value, configure: impl FnOnce(StudyBuilder) -> StudyBuilder) -> StudyResult {
    let ctx = ExecutionContext::for_tests(SEED);
    let data = series_of(case);
    let prepared = configure(settle(Study::series(data.clone()))).build().unwrap();
    let prepared = prepared.prepare(&ctx).unwrap();
    prepared.estimate_series(&data, &ctx).unwrap()
}

fn expected_slope(case: &Value, field: &str) -> f64 {
    case["expect"][field][1].as_f64().unwrap()
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`series_newey_west_slope_error_matches_the_frozen_definition_reference`)
#[test]
fn series_newey_west_slope_error_matches_the_frozen_definition_reference() {
    antecedent::evidence_unit!("graphless", SERIES_STANDARD_ERROR);
    let case = reference_case("cases", "linear_newey_west_100");
    let result = run_series(&case, |builder| builder);
    let term = slope(&result);
    close(term.estimate, expected_slope(&case, "estimate"), FROZEN_TOLERANCE, "slope");
    close(term.standard_error.unwrap(), expected_slope(&case, "se"), FROZEN_TOLERANCE, "se");
    assert_eq!(term.standard_error_method, Some("sandwich_newey_west"));
    let payload = result.association().unwrap();
    assert_eq!((payload.estimate.rows, payload.estimate.rows_dropped), (100, 0));
    // One hundred steps meet the row: the result names it.
    assert_eq!(unit_of(&result).as_deref(), Some(SERIES_STANDARD_ERROR));
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`series_circular_block_spread_matches_the_frozen_reference_on_the_library_stream`)
#[test]
fn series_circular_block_spread_matches_the_frozen_reference_on_the_library_stream() {
    let case = reference_case("resampling", "circular_block_bootstrap_linear");
    let replicates = u32::try_from(case["boot"].as_u64().unwrap()).unwrap();
    let result = run_series(&case, |builder| {
        builder
            .bootstrap_replicates(replicates)
            .sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
    });
    let term = slope(&result);
    let boot = &case["expect"]["bootstrap"]["terms"][1];
    close(term.estimate, expected_slope(&case, "estimate"), FROZEN_TOLERANCE, "slope");
    close(term.standard_error.unwrap(), boot["se"].as_f64().unwrap(), FROZEN_TOLERANCE, "se");
    assert_eq!(term.standard_error_method, Some("bootstrap_circular_block"));
    let (lo, hi) = term.spread.expect("a fixed-b spread");
    close(lo, boot["spread"][0].as_f64().unwrap(), FROZEN_TOLERANCE, "spread lower");
    close(hi, boot["spread"][1].as_f64().unwrap(), FROZEN_TOLERANCE, "spread upper");
    let record = result.association().unwrap().estimate.resampling.unwrap();
    assert_eq!(
        u64::from(record.replicates_ok),
        case["expect"]["bootstrap"]["ok"].as_u64().unwrap()
    );
    assert_eq!(record.block_length.map(|l| l as u64), case["streams"]["block_length"].as_u64());
    // Forty steps are below the row's threshold: the row is decided and not admitted.
    antecedent::evidence_unit!("graphless", SERIES_FIXED_B_SPREAD);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`series_block_bayesian_bootstrap_posterior_matches_the_frozen_reference`)
#[test]
fn series_block_bayesian_bootstrap_posterior_matches_the_frozen_reference() {
    let case = reference_case("resampling", "bayes_bootstrap_blocks_linear");
    let draws = usize::try_from(case["bayes"]["draws"].as_u64().unwrap()).unwrap();
    let prior_scale = case["bayes"]["prior_scale"].as_f64().unwrap();
    let result = run_series(&case, |builder| {
        builder.inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(draws).prior_scale(prior_scale),
        ))
    });
    let term = slope(&result);
    close(term.estimate, expected_slope(&case, "estimate"), FROZEN_TOLERANCE, "slope");
    let record = result.association().unwrap().estimate.posterior.unwrap();
    assert_eq!(record.method, "bayesian_bootstrap");
    assert_eq!(record.draws, draws);
    let want = &case["expect"]["posterior"][1];
    let got = term.posterior.expect("a block posterior");
    for (field, value) in
        [("mean", got.mean), ("sd", got.sd), ("lower", got.lower), ("upper", got.upper)]
    {
        close(value, want[field].as_f64().unwrap(), FROZEN_TOLERANCE, field);
    }
    // Sixty steps are below the row's threshold: the row is decided and not admitted.
    antecedent::evidence_unit!("graphless", SERIES_BLOCK_POSTERIOR);
}

// ------------------------------------------------------------------- hand-recomputed table rows

/// Deterministic pseudo-noise in `[-0.5, 0.5)`.
fn noise(i: usize) -> f64 {
    ((i as f64 * 12.9898).sin() * 43758.5453).fract().abs() - 0.5
}

const ROWS: usize = 120;

/// `y = 1 + 2 x + 8 noise` at `x = i / 12`: a line the table rows admit at the built-in prior.
fn line() -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..ROWS).map(|i| i as f64 / 12.0).collect();
    let y = x.iter().enumerate().map(|(i, x)| 1.0 + 2.0 * x + 8.0 * noise(i)).collect();
    (y, x)
}

fn run_table(configure: impl FnOnce(StudyBuilder) -> StudyBuilder) -> StudyResult {
    let ctx = ExecutionContext::for_tests(SEED);
    let (y, x) = line();
    let data = TabularData::from_f64_columns([("y", &y[..]), ("x", &x[..])]).unwrap();
    let prepared = configure(settle(Study::tabular(data.clone()))).build().unwrap();
    let prepared = prepared.prepare(&ctx).unwrap();
    prepared.estimate(&data, &ctx).unwrap()
}

/// Least squares of `y` on `(1, x)`: the coefficients, `A^-1` (row-major 2x2) and residuals.
struct Fit {
    beta: [f64; 2],
    a_inv: [f64; 4],
    residuals: Vec<f64>,
}

fn least_squares(y: &[f64], x: &[f64]) -> Fit {
    let n = y.len() as f64;
    let (sx, sxx) = (x.iter().sum::<f64>(), x.iter().map(|v| v * v).sum::<f64>());
    let (sy, sxy) = (y.iter().sum::<f64>(), x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>());
    let det = n * sxx - sx * sx;
    let a_inv = [sxx / det, -sx / det, -sx / det, n / det];
    let beta = [a_inv[0] * sy + a_inv[1] * sxy, a_inv[2] * sy + a_inv[3] * sxy];
    let residuals = x.iter().zip(y).map(|(a, b)| b - beta[0] - beta[1] * a).collect();
    Fit { beta, a_inv, residuals }
}

/// `(A^-1 x_i)` for the slope.
fn slope_row(fit: &Fit, x: f64) -> f64 {
    fit.a_inv[2] + fit.a_inv[3] * x
}

/// HC1 error of the slope: `sqrt(n / (n - 2) sum ((A^-1 x_i)_1 r_i)^2)`.
fn hc1_slope_error(y: &[f64], x: &[f64]) -> (f64, f64) {
    let fit = least_squares(y, x);
    let n = y.len() as f64;
    let meat: f64 =
        x.iter().zip(&fit.residuals).map(|(&a, r)| (slope_row(&fit, a) * r).powi(2)).sum();
    (fit.beta[1], (n / (n - 2.0) * meat).sqrt())
}

fn z975() -> f64 {
    antecedent_stats::normal_ppf(0.975)
}

/// Exchangeable-rank quantile: one-based rank `p (D + 1)` of `D` sorted values, clamped to
/// `[1, D]`, linearly interpolated.
fn quantile_rank(sorted: &[f64], p: f64) -> f64 {
    let d = sorted.len() as f64;
    let zero_based = (p * (d + 1.0)).clamp(1.0, d) - 1.0;
    let (lo, hi) = (zero_based.floor(), zero_based.ceil());
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ranks are non-negative integers below the draw count"
    )]
    let (low, high) = (sorted[lo as usize], sorted[hi as usize]);
    low + (high - low) * (zero_based - lo)
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`table_leverage_student_slope_error_equals_the_hand_influence_error`)
#[test]
fn table_leverage_student_slope_error_equals_the_hand_influence_error() {
    antecedent::evidence_unit!("graphless", STATIC_STANDARD_ERROR);
    let result = run_table(|builder| builder);
    let term = slope(&result);
    let (y, x) = line();
    let fit = least_squares(&y, &x);
    // psi_i = (A^-1 x_i)_1 r_i / (1 - h_i), h_i = x_i' A^-1 x_i.
    let psi: Vec<f64> = x
        .iter()
        .zip(&fit.residuals)
        .map(|(&a, r)| {
            let h = fit.a_inv[0] + 2.0 * fit.a_inv[1] * a + fit.a_inv[3] * a * a;
            slope_row(&fit, a) * r / (1.0 - h)
        })
        .collect();
    let squares: f64 = psi.iter().map(|p| p * p).sum();
    let fourths: f64 = psi.iter().map(|p| p.powi(4)).sum();
    let effective = (3.0 * squares * squares / fourths).min(ROWS as f64);
    let ratio = (antecedent_stats::student_t_ppf(0.975, effective) / z975()).max(1.0);
    close(term.estimate, fit.beta[1], HAND_TOLERANCE, "slope");
    close(term.standard_error.unwrap(), squares.sqrt() * ratio, HAND_TOLERANCE, "se");
    assert_eq!(term.standard_error_method, Some("sandwich_leverage_student"));
    assert_eq!(unit_of(&result).as_deref(), Some(STATIC_STANDARD_ERROR));
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`table_row_bootstrap_spread_equals_the_hand_bootstrap_t_on_the_library_stream`)
#[test]
fn table_row_bootstrap_spread_equals_the_hand_bootstrap_t_on_the_library_stream() {
    antecedent::evidence_unit!("graphless", STATIC_STUDENTIZED_SPREAD);
    const REPLICATES: u32 = 399;
    let result = run_table(|builder| builder.bootstrap_replicates(REPLICATES));
    let term = slope(&result);
    let (y, x) = line();
    let (theta, error) = hc1_slope_error(&y, &x);
    // The library's row-resample stream at the reference test's seed and stream index.
    let ctx = ExecutionContext::for_tests(SEED);
    let (mut draws, mut pivots) = (Vec::new(), Vec::new());
    for r in 0..u64::from(REPLICATES) {
        let mut rng =
            ctx.rng.stream_for(StreamDomain::Resample, derive_stream(BOOTSTRAP_STREAM, r));
        let index: Vec<usize> =
            (0..ROWS).map(|_| antecedent_kernels::unbiased_index(&mut rng, ROWS)).collect();
        let yb: Vec<f64> = index.iter().map(|&i| y[i]).collect();
        let xb: Vec<f64> = index.iter().map(|&i| x[i]).collect();
        let (slope_b, error_b) = hc1_slope_error(&yb, &xb);
        draws.push(slope_b);
        if error_b > 1e-8 * error {
            pivots.push((slope_b - theta) / error_b);
        }
    }
    pivots.sort_by(f64::total_cmp);
    let lower = theta - quantile_rank(&pivots, 0.975) * error;
    let upper = theta - quantile_rank(&pivots, 0.025) * error;
    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
    let spread_sd =
        (draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (draws.len() as f64 - 1.0)).sqrt();

    close(term.estimate, theta, HAND_TOLERANCE, "slope");
    assert_eq!(term.standard_error_method, Some("bootstrap_row"));
    close(term.standard_error.unwrap(), spread_sd, HAND_TOLERANCE, "bootstrap se");
    let (lo, hi) = term.spread.expect("a studentized spread");
    close(lo, lower, HAND_TOLERANCE, "spread lower");
    close(hi, upper, HAND_TOLERANCE, "spread upper");
    let record = result.association().unwrap().estimate.resampling.unwrap();
    assert_eq!((record.replicates_requested, record.replicates_ok), (REPLICATES, REPLICATES));
    assert_eq!(unit_of(&result).as_deref(), Some(STATIC_STUDENTIZED_SPREAD));
}

#[allow(
    clippy::manual_midpoint,
    reason = "Keep the independent oracle in the algebraic form of the reference calculation."
)]
#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`table_conjugate_slope_interval_equals_the_closed_form_student_t_marginal`)
#[test]
fn table_conjugate_slope_interval_equals_the_closed_form_student_t_marginal() {
    antecedent::evidence_unit!("graphless", STATIC_CONJUGATE);
    const PRIOR_SCALE: f64 = 10.0;
    let result = run_table(|builder| {
        builder.inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(400).prior_scale(PRIOR_SCALE),
        ))
    });
    let term = slope(&result);
    let (y, x) = line();
    let n = ROWS as f64;
    // beta | s2 ~ N(0, s2 diag(1, Var x)^-1 s^2), s2 ~ InvGamma(1, Var y): Student-t marginals.
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let (mx, my) = (mean(&x), mean(&y));
    let var_x = x.iter().map(|a| (a - mx).powi(2)).sum::<f64>() / n;
    let var_y = y.iter().map(|b| (b - my).powi(2)).sum::<f64>() / n;
    let s2 = PRIOR_SCALE * PRIOR_SCALE;
    let precision = [1.0 / s2, var_x / s2];
    let (sx, sxx) = (x.iter().sum::<f64>(), x.iter().map(|a| a * a).sum::<f64>());
    let (sy, sxy) = (y.iter().sum::<f64>(), x.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>());
    let lambda = [n + precision[0], sx, sx, sxx + precision[1]];
    let det = lambda[0] * lambda[3] - lambda[1] * lambda[2];
    let inv = [lambda[3] / det, -lambda[1] / det, -lambda[2] / det, lambda[0] / det];
    let m = [inv[0] * sy + inv[1] * sxy, inv[2] * sy + inv[3] * sxy];
    let rss: f64 = x.iter().zip(&y).map(|(a, b)| (b - m[0] - m[1] * a).powi(2)).sum();
    let shrink = precision[0] * m[0] * m[0] + precision[1] * m[1] * m[1];
    let shape = 1.0 + n / 2.0;
    let scale = var_y + (rss + shrink) / 2.0;
    let nu = 2.0 * shape;
    let sc = (scale / shape * inv[3]).sqrt();
    let sd = sc * (nu / (nu - 2.0)).sqrt();
    let radius = sc * antecedent_stats::student_t_ppf(0.975, nu);

    let record = result.association().unwrap().estimate.posterior.unwrap();
    assert_eq!(record.method, "conjugate_normal_inverse_gamma");
    assert_eq!(record.draws, 0, "the marginal is closed form");
    let got = term.posterior.expect("a conjugate posterior");
    close(got.mean, m[1], HAND_TOLERANCE, "posterior mean");
    close(got.sd, sd, HAND_TOLERANCE, "posterior sd");
    close(got.lower, m[1] - radius, HAND_TOLERANCE, "posterior lower");
    close(got.upper, m[1] + radius, HAND_TOLERANCE, "posterior upper");
    assert_eq!(unit_of(&result).as_deref(), Some(STATIC_CONJUGATE));
}
