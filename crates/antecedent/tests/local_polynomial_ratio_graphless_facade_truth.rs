//! Facade truth for the local-polynomial ratio graphless rows: the fuzzy jump and the
//! regression kink, at a declared or a selected bandwidth and as a joint Gaussian posterior,
//! each reached through the public study facade and checked against the independent truth its
//! kernel check uses.
//!
//! * Frequentist rows: the kernel check's fixtures and its minimal reimplementation. The
//!   robust-bias-corrected coefficient of a local order-`p` polynomial with the order-`p + 1`
//!   pilot is the corresponding coefficient of the order-`p + 1` triangular-kernel weighted
//!   least squares fit on each side; this file fits that polynomial with its own Gauss-Jordan
//!   solver, forms the HC0 sandwich explicitly and combines the sides and equations by the
//!   delta method.
//! * Posterior rows: the frozen reference data
//!   (`antecedent-estimate/tests/oracle_data/bayesian_local_ratio_reference.json`) and the
//!   closed form of the coefficient pair's bivariate Normal law. The reference fixes the prior
//!   standard deviation at 20; the row is measured at prior scale 100, so the law is formed
//!   here in closed form, first checked against the frozen reference at 20 and then evaluated
//!   at 100. Its first stage is positive with probability one to within 1e-23, so the ratio's
//!   distribution function is `P(N - r D <= 0)`, a Normal probability.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    reason = "small dense linear algebra written by index; row counts are small"
)]

use antecedent::prelude::ExecutionContext;
use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, InferenceMode, Study, StudyResult};
use antecedent_core::{
    LocalBandwidthRule, LocalPolynomialRatioQuery, LocalRatioOptions, VariableId,
};
use antecedent_data::TabularData;
use serde_json::Value;

const Z975: f64 = 1.959_963_984_540_054;

fn spread(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn rel_close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * (1.0 + want.abs()), "{what}: got {got:e}, want {want:e}");
}

/// Inverse by Gauss-Jordan elimination with partial pivoting.
fn invert(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = a[i].clone();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| m[x][col].abs().total_cmp(&m[y][col].abs())).unwrap();
        m.swap(col, pivot);
        let d = m[col][col];
        assert!(d.abs() > 1e-300, "singular design");
        for j in 0..2 * n {
            m[col][j] /= d;
        }
        for i in 0..n {
            if i != col {
                let f = m[i][col];
                for j in 0..2 * n {
                    m[i][j] -= f * m[col][j];
                }
            }
        }
    }
    m.into_iter().map(|row| row[n..].to_vec()).collect()
}

struct Side {
    coef_y: Vec<f64>,
    coef_t: Vec<f64>,
    var_y: f64,
    var_t: f64,
    cov: f64,
}

/// Triangular-kernel weighted polynomial fit of `degree` on one side and the HC0 sandwich of
/// coefficient `j`. Scaled distance `d = (x - cutoff) / h`; the window is `|d| < 1` with the
/// cutoff on the right side.
fn side_fit(
    x: &[f64],
    y: &[f64],
    t: &[f64],
    (cutoff, h, right): (f64, f64, bool),
    (degree, j): (usize, usize),
) -> Side {
    let k = degree + 1;
    let rows: Vec<(Vec<f64>, f64, f64, f64)> = (0..x.len())
        .filter_map(|i| {
            let d = (x[i] - cutoff) / h;
            let inside = d.abs() < 1.0 && if right { d >= 0.0 } else { d < 0.0 };
            inside.then(|| {
                let basis: Vec<f64> = (0..k)
                    .map(|p| d.powi(i32::try_from(p).expect("polynomial degree fits i32")))
                    .collect();
                (basis, 1.0 - d.abs(), y[i], t[i])
            })
        })
        .collect();
    let mut gram = vec![vec![0.0; k]; k];
    let (mut ry, mut rt) = (vec![0.0; k], vec![0.0; k]);
    for (b, w, yy, tt) in &rows {
        for r in 0..k {
            ry[r] += w * b[r] * yy;
            rt[r] += w * b[r] * tt;
            for c in 0..k {
                gram[r][c] += w * b[r] * b[c];
            }
        }
    }
    let inv = invert(&gram);
    let solve = |rhs: &[f64]| -> Vec<f64> {
        (0..k).map(|r| (0..k).map(|c| inv[r][c] * rhs[c]).sum()).collect()
    };
    let (coef_y, coef_t) = (solve(&ry), solve(&rt));
    let mut meat = [vec![vec![0.0; k]; k], vec![vec![0.0; k]; k], vec![vec![0.0; k]; k]];
    for (b, w, yy, tt) in &rows {
        let e_y = yy - (0..k).map(|p| coef_y[p] * b[p]).sum::<f64>();
        let e_t = tt - (0..k).map(|p| coef_t[p] * b[p]).sum::<f64>();
        for r in 0..k {
            for c in 0..k {
                let s = w * w * b[r] * b[c];
                meat[0][r][c] += s * e_y * e_y;
                meat[1][r][c] += s * e_t * e_t;
                meat[2][r][c] += s * e_y * e_t;
            }
        }
    }
    let entry = |m: &Vec<Vec<f64>>| -> f64 {
        let mut total = 0.0;
        for a in 0..k {
            for b in 0..k {
                total += inv[j][a] * m[a][b] * inv[b][j];
            }
        }
        total
    };
    Side { coef_y, coef_t, var_y: entry(&meat[0]), var_t: entry(&meat[1]), cov: entry(&meat[2]) }
}

struct Reference {
    estimate: f64,
    reduced: f64,
    first: f64,
    se: f64,
}

fn reference(x: &[f64], y: &[f64], t: &[f64], cutoff: f64, h: f64, kink: bool) -> Reference {
    // Jump: the intercept of the cubic fit. Kink: the slope of the quartic fit, per unit of x.
    let (degree, j, scale) = if kink { (4, 1, 1.0 / h) } else { (3, 0, 1.0) };
    let left = side_fit(x, y, t, (cutoff, h, false), (degree, j));
    let right = side_fit(x, y, t, (cutoff, h, true), (degree, j));
    let reduced = (right.coef_y[j] - left.coef_y[j]) * scale;
    let first = (right.coef_t[j] - left.coef_t[j]) * scale;
    let (vy, vt, vyt) = (
        (left.var_y + right.var_y) * scale * scale,
        (left.var_t + right.var_t) * scale * scale,
        (left.cov + right.cov) * scale * scale,
    );
    let estimate = reduced / first;
    let variance = (vy + estimate * estimate * vt - 2.0 * estimate * vyt) / (first * first);
    Reference { estimate, reduced, first, se: variance.max(0.0).sqrt() }
}

/// Dyadic grid on (-1, 1) with the cutoff itself on the treated side.
fn grid() -> Vec<f64> {
    (-63..64).map(|k| f64::from(k) / 64.0).collect()
}

/// The kernel check's fuzzy-jump fixture: `(running, treatment, outcome)`.
fn fuzzy_fixture() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    fuzzy_fixture_on(grid())
}

/// An even grid of `2 * half` rows on (-1, 1), the cutoff between two rows: the coverage
/// harness's design, whose windows hold hundreds of rows on each side.
fn even_grid(half: i64) -> Vec<f64> {
    (-half..half).map(|k| (k as f64 + 0.5) / half as f64).collect()
}

/// The fuzzy-jump fixture on the running values `x`.
fn fuzzy_fixture_on(x: Vec<f64>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let t: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| 0.3 + 0.4 * v + if v >= 0.0 { 0.5 } else { 0.0 } + 0.08 * spread(i as u64))
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            1.0 + 2.0 * v
                + 0.5 * v * v
                + 2.0 * (if v >= 0.0 { 0.5 } else { 0.0 })
                + 0.1 * spread(1_000 + i as u64)
        })
        .collect();
    (x, t, y)
}

/// The kernel check's regression-kink fixture: `(running, treatment, outcome)`.
fn kink_fixture() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    kink_fixture_on(grid())
}

/// The regression-kink fixture on the running values `x`.
fn kink_fixture_on(x: Vec<f64>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let t: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| 0.2 + 0.3 * v + 0.4 * v.max(0.0) + 0.004 * spread(7_000 + i as u64))
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            0.5 - v + 0.8 * v * v + 3.0 * 0.4 * v.max(0.0) + 0.008 * spread(9_000 + i as u64)
        })
        .collect();
    (x, t, y)
}

fn data(running: &[f64], treatment: &[f64], outcome: &[f64]) -> TabularData {
    TabularData::from_f64_columns([("x", running), ("t", treatment), ("y", outcome)]).unwrap()
}

fn query(
    cutoff: f64,
    bandwidth: f64,
    kink: bool,
    options: Option<LocalRatioOptions>,
) -> LocalPolynomialRatioQuery {
    LocalPolynomialRatioQuery {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(1),
        running: VariableId::from_raw(0),
        cutoff,
        bandwidth,
        kink,
        options,
    }
}

fn run(
    table: &TabularData,
    query: LocalPolynomialRatioQuery,
    inference: Option<InferenceMode>,
) -> StudyResult {
    let ctx = ExecutionContext::for_tests(31);
    let study = match inference {
        Some(mode) => Study::tabular(table.clone()).query(query).inference(mode).build(),
        None => Study::tabular(table.clone()).query(query).build(),
    }
    .unwrap();
    study.prepare(&ctx).unwrap().estimate(table, &ctx).unwrap()
}

fn unit_of(result: &StudyResult) -> Option<String> {
    result.unit().map(UnitRef::record_id)
}

/// Assert the fixed-bandwidth route's published ratio, its components, standard error and
/// normal interval against the independent fit at `(cutoff, h)`, at tolerances `(point, se)`.
fn assert_fixed_route(
    (x, t, y): &(Vec<f64>, Vec<f64>, Vec<f64>),
    h: f64,
    kink: bool,
    (point, spread_tolerance): (f64, f64),
    key: &str,
) {
    let result = run(&data(x, t, y), query(0.0, h, kink, None), None);
    let fit = result.local_polynomial_ratio().expect("a local ratio payload");
    let want = reference(x, y, t, 0.0, h, kink);
    assert!(want.se > 0.0);
    rel_close(fit.first_stage, want.first, point, "first stage");
    rel_close(fit.reduced_form, want.reduced, point, "reduced form");
    rel_close(fit.effect, want.estimate, point, "ratio");
    rel_close(fit.standard_error, want.se, spread_tolerance, "delta-method HC0 standard error");
    let (lower, upper) = (fit.ci_lower.unwrap(), fit.ci_upper.unwrap());
    rel_close(lower, want.estimate - Z975 * want.se, spread_tolerance, "interval lower");
    rel_close(upper, want.estimate + Z975 * want.se, spread_tolerance, "interval upper");
    assert_eq!(unit_of(&result).as_deref(), Some(key), "h = {h}");
}

/// Assert a design-layer section's published ratio, standard error, normal interval and first
/// stage against the independent fit at the bandwidth the section reports.
fn assert_design_route(
    (x, t, y): &(Vec<f64>, Vec<f64>, Vec<f64>),
    query: LocalPolynomialRatioQuery,
    (point, spread_tolerance): (f64, f64),
    key: &str,
) {
    let kink = query.kink;
    let result = run(&data(x, t, y), query, None);
    let rollout = result.quasi_rollout().expect("a rollout payload");
    let bandwidth = rollout.diagnostic("bandwidth").expect("the section reports its bandwidth");
    let want = reference(x, y, t, 0.0, bandwidth, kink);
    assert!(want.se > 0.0);
    let overall = rollout.overall().unwrap();
    rel_close(overall.estimate, want.estimate, point, "ratio");
    rel_close(rollout.diagnostic("first_stage").unwrap(), want.first, point, "first stage");
    let se = overall.standard_error.unwrap();
    rel_close(se, want.se, spread_tolerance, "delta-method HC0 standard error");
    let [lower, upper] = overall.interval.unwrap();
    rel_close(lower, want.estimate - Z975 * want.se, spread_tolerance, "interval lower");
    rel_close(upper, want.estimate + Z975 * want.se, spread_tolerance, "interval upper");
    // The fixture is the coverage harness's size, so the section names this row's unit.
    assert_eq!(unit_of(&result).as_deref(), Some(key));
}

const FUZZY: &str = "local_polynomial_ratio:fuzzy_jump:local_quadratic_cubic_rbc_hc0_delta:pointwise_95_normal_interval";
const KINK: &str = "local_polynomial_ratio:regression_kink:local_quartic_slope_rbc_hc0_delta:\
                    pointwise_95_normal_interval";

/// Kernel fixture; ratio, HC0 delta SE and interval against an independent weighted fit.
#[test]
fn the_fixed_bandwidth_fuzzy_jump_publishes_the_independent_delta_method_fit() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:fuzzy_jump:local_quadratic_cubic_rbc_hc0_delta:pointwise_95_normal_interval"
    );
    let fixture = fuzzy_fixture();
    for h in [1.0, 0.8] {
        assert_fixed_route(&fixture, h, false, (1e-8, 1e-7), FUZZY);
    }
}

/// Kink fixture; same independent-fit comparison.
#[test]
fn the_fixed_bandwidth_regression_kink_publishes_the_independent_delta_method_fit() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:regression_kink:local_quartic_slope_rbc_hc0_delta:pointwise_95_normal_interval"
    );
    let fixture = kink_fixture();
    for h in [1.0, 0.75] {
        assert_fixed_route(&fixture, h, true, (1e-7, 1e-6), KINK);
    }
}

/// Existing test moved to a 1,200-row even grid (the 127-row fixture was below the row) with a
/// strict unit assertion; independent fit comparison.
#[test]
fn the_declared_bandwidth_design_layer_fuzzy_jump_publishes_the_independent_fit() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:fuzzy_jump:local_quadratic_cubic_rbc_hc0_delta_declared_bandwidth_with_diagnostics:pointwise_95_normal_interval"
    );
    // 1,200 rows: each window holds at least 240 rows on each side.
    let fixture = fuzzy_fixture_on(even_grid(600));
    for h in [0.5, 0.4] {
        assert_design_route(
            &fixture,
            query(0.0, h, false, Some(LocalRatioOptions::default())),
            (1e-8, 1e-7),
            "local_polynomial_ratio:fuzzy_jump:\
             local_quadratic_cubic_rbc_hc0_delta_declared_bandwidth_with_diagnostics:\
             pointwise_95_normal_interval",
        );
    }
}

/// Existing test moved to a 1,200-row even grid with a strict unit assertion.
#[test]
fn the_selected_bandwidth_regression_kink_publishes_the_independent_fit_at_that_bandwidth() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:regression_kink:local_quartic_slope_rbc_hc0_delta_mse_optimal_bandwidth:pointwise_95_normal_interval"
    );
    let selected = LocalRatioOptions {
        bandwidth_rule: LocalBandwidthRule::MseOptimal,
        ..LocalRatioOptions::default()
    };
    assert_design_route(
        &kink_fixture_on(even_grid(600)),
        query(0.0, 1.0, true, Some(selected)),
        (1e-7, 1e-6),
        "local_polynomial_ratio:regression_kink:\
         local_quartic_slope_rbc_hc0_delta_mse_optimal_bandwidth:pointwise_95_normal_interval",
    );
}

/// 1,200-row fuzzy fixture with MSE-optimal rule; independent fit at the reported bandwidth.
#[test]
fn the_selected_bandwidth_fuzzy_jump_publishes_the_independent_fit_at_that_bandwidth() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:fuzzy_jump:local_quadratic_cubic_rbc_hc0_delta_mse_optimal_bandwidth:pointwise_95_normal_interval"
    );
    let selected = LocalRatioOptions {
        bandwidth_rule: LocalBandwidthRule::MseOptimal,
        ..LocalRatioOptions::default()
    };
    assert_design_route(
        &fuzzy_fixture_on(even_grid(600)),
        query(0.0, 0.5, false, Some(selected)),
        (1e-8, 1e-7),
        "local_polynomial_ratio:fuzzy_jump:\
         local_quadratic_cubic_rbc_hc0_delta_mse_optimal_bandwidth:pointwise_95_normal_interval",
    );
}

// ------------------------------------------------------------------ posterior rows

/// The posterior law of the jump (or slope change) pair at `prior_sd`: the reduced-form and
/// first-stage means, their variances and covariance. The window holds the rows with
/// `|running - cutoff| <= bandwidth`, design `1, A, R - c, A (R - c)`; the ridge-form
/// posterior mean uses the prior precision `prior_sd^-2` on every coefficient, and the
/// coefficient pair's covariance is the plug-in residual covariance (degrees of freedom
/// `rows - 4`) times the inverse precision's diagonal entry.
struct PairLaw {
    numerator: f64,
    denominator: f64,
    var_numerator: f64,
    var_denominator: f64,
    covariance: f64,
}

fn pair_law(case: &Value, prior_sd: f64) -> PairLaw {
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    };
    let (running, treatment, outcome) =
        (floats(&case["running"]), floats(&case["treatment"]), floats(&case["outcome"]));
    let (cutoff, bandwidth) =
        (case["cutoff"].as_f64().unwrap(), case["bandwidth"].as_f64().unwrap());
    let coefficient = if case["kind"] == "jump" { 1 } else { 3 };
    let (mut rows, mut y, mut t) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..running.len() {
        let x = running[i] - cutoff;
        if x.abs() <= bandwidth {
            let a = if running[i] >= cutoff { 1.0 } else { 0.0 };
            rows.push(vec![1.0, a, x, a * x]);
            y.push(outcome[i]);
            t.push(treatment[i]);
        }
    }
    assert_eq!(rows.len() as u64, case["n_window"].as_u64().unwrap());
    let mut gram = vec![vec![0.0; 4]; 4];
    let (mut ry, mut rt) = (vec![0.0; 4], vec![0.0; 4]);
    for (row, (yi, ti)) in rows.iter().zip(y.iter().zip(&t)) {
        for a in 0..4 {
            ry[a] += row[a] * yi;
            rt[a] += row[a] * ti;
            for b in 0..4 {
                gram[a][b] += row[a] * row[b];
            }
        }
    }
    for a in 0..4 {
        gram[a][a] += 1.0 / (prior_sd * prior_sd);
    }
    let inv = invert(&gram);
    let solve = |rhs: &[f64]| -> Vec<f64> {
        (0..4).map(|a| (0..4).map(|b| inv[a][b] * rhs[b]).sum()).collect()
    };
    let (beta_y, beta_t) = (solve(&ry), solve(&rt));
    let mut cross = [[0.0; 2]; 2];
    for (row, (yi, ti)) in rows.iter().zip(y.iter().zip(&t)) {
        let fitted = |beta: &[f64]| (0..4).map(|b| row[b] * beta[b]).sum::<f64>();
        let residual = [yi - fitted(&beta_y), ti - fitted(&beta_t)];
        for a in 0..2 {
            for b in 0..2 {
                cross[a][b] += residual[a] * residual[b];
            }
        }
    }
    let dof = (rows.len() - 4) as f64;
    let scale = inv[coefficient][coefficient];
    PairLaw {
        numerator: beta_y[coefficient],
        denominator: beta_t[coefficient],
        var_numerator: scale * cross[0][0] / dof,
        var_denominator: scale * cross[1][1] / dof,
        covariance: scale * cross[0][1] / dof,
    }
}

impl PairLaw {
    /// `P(N / D <= r)` for a first stage positive with probability one: `P(N - r D <= 0)`.
    fn ratio_cdf(&self, r: f64) -> f64 {
        let mean = self.numerator - r * self.denominator;
        let variance =
            self.var_numerator - 2.0 * r * self.covariance + r * r * self.var_denominator;
        antecedent_stats::power::student_t_cdf(-mean / variance.sqrt(), None)
    }
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The facade's joint local-linear posterior at the row's prior scale 100 against the closed
/// form of the coefficient pair's bivariate Normal law, on the frozen reference data of the
/// strong fuzzy jump and the regression kink (the weak case withholds its interval and has no
/// published value). The closed form at the reference's prior 20 reproduces the frozen
/// 30-digit law first; at 100 it is the truth for the facade's draws, compared at the kernel
/// check's Monte Carlo tolerances. Each result names its row.
#[test]
fn the_local_ratio_posterior_draws_follow_the_exact_pair_and_ratio_laws() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:fuzzy_jump:joint_local_linear_gaussian_posterior_prior_scale_100:pointwise_95_posterior_quantiles"
    );
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:regression_kink:joint_local_linear_gaussian_posterior_prior_scale_100:pointwise_95_posterior_quantiles"
    );
    const DRAWS: usize = 200_000;
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/bayesian_local_ratio_reference.json"
    ))
    .unwrap();
    let within = |got: f64, want: f64, what: &str| {
        let se = (want * (1.0 - want) / DRAWS as f64).sqrt();
        assert!((got - want).abs() < 5.0 * se + 1e-6, "{what}: {got} vs {want}");
    };
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    };
    for case in cases.iter().filter(|case| case["law"] != "weak") {
        let name = case["law"].as_str().unwrap();
        assert!(case["denominator_positive"].as_f64().unwrap() > 1.0 - 1e-12, "{name}");
        // The closed form reproduces the frozen law at the reference's own prior.
        let frozen = pair_law(case, case["prior_sd"].as_f64().unwrap());
        rel_close(frozen.denominator, case["denominator_mean"].as_f64().unwrap(), 1e-9, name);
        rel_close(
            frozen.var_denominator.sqrt(),
            case["denominator_sd"].as_f64().unwrap(),
            1e-9,
            name,
        );
        for (r, f) in floats(&case["ratio_grid"]).into_iter().zip(floats(&case["ratio_cdf"])) {
            assert!((frozen.ratio_cdf(r) - f).abs() < 1e-7, "{name} closed form at {r}");
        }

        let law = pair_law(case, 100.0);
        let (running, treatment, outcome) =
            (floats(&case["running"]), floats(&case["treatment"]), floats(&case["outcome"]));
        let kink = case["kind"] != "jump";
        let config = BayesianConfig::conjugate().prior_scale(100.0).n_draws(DRAWS);
        let result = run(
            &data(&running, &treatment, &outcome),
            query(
                case["cutoff"].as_f64().unwrap(),
                case["bandwidth"].as_f64().unwrap(),
                kink,
                None,
            ),
            Some(InferenceMode::Bayesian(config)),
        );
        let posterior = result.posterior.as_ref().expect("a posterior");
        // Columns: the ratio (the effect), the reduced form, the first stage.
        let ratio = posterior.draws.column(posterior.effect_column().unwrap()).unwrap();
        let reduced = posterior.draws.column(1).unwrap();
        let first = posterior.draws.column(2).unwrap();
        let n = first.len() as f64;
        let mean = first.iter().sum::<f64>() / n;
        let sd = (first.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let want_sd = law.var_denominator.sqrt();
        assert!((mean - law.denominator).abs() < 5.0 * want_sd / n.sqrt(), "{name} first stage");
        assert!((sd / want_sd - 1.0).abs() < 0.01, "{name} first-stage sd");
        for r in floats(&case["ratio_grid"]) {
            let got = ratio.iter().filter(|d| **d <= r).count() as f64 / n;
            within(got, law.ratio_cdf(r), &format!("{name} ratio cdf at {r}"));
        }
        // The draws are paired: the ratio is the draw-wise quotient.
        for k in 0..100 {
            let want = reduced[k] / first[k];
            assert!((ratio[k] - want).abs() <= 1e-12 * want.abs().max(1.0), "{name} pairing");
        }
        let design = if kink { "regression_kink" } else { "fuzzy_jump" };
        assert_eq!(
            unit_of(&result),
            Some(format!(
                "local_polynomial_ratio:{design}:\
                 joint_local_linear_gaussian_posterior_prior_scale_100:\
                 pointwise_95_posterior_quantiles"
            )),
            "{name}"
        );
    }
}

// ------------------------------------------------------------------ discontinuity in time

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        (antecedent_core::splitmix64(&mut self.0) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

const TIME_CUTOFF: f64 = 1000.0;
const TIME_BANDWIDTH: f64 = 300.0;

/// A calendar series of 2,000 periods whose treatment steps exactly at the cutoff (a sharp
/// design in time) and whose outcome is `0.001 t + D + e` with stationary AR(1) errors of
/// coefficient 0.7 and innovation sd 0.5, one recursion running through the cutoff: the
/// coverage harness's design (series of 2,000 periods, bandwidth 0.15 of the series).
fn time_series() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Rng(12);
    let (mut time, mut treated, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    let mut error = 0.0;
    for period in 1..=2000_u32 {
        error = 0.7 * error + 0.5 * rng.normal();
        let t = f64::from(period);
        let d = if t >= TIME_CUTOFF { 1.0 } else { 0.0 };
        time.push(t);
        treated.push(d);
        outcome.push(0.001 * t + d + error);
    }
    (time, treated, outcome)
}

/// Signed row weights of the cubic jump on the window rows, the left side then the right side
/// in running order: the jump of a column is its weighted sum. A side's weight on a row is the
/// intercept loading `w (G^-1 b)_0` of the triangular-kernel weighted cubic fit, negative left
/// of the cutoff.
fn jump_weights(running: &[f64]) -> Vec<f64> {
    let basis = |d: f64| [1.0, d, d * d, d * d * d];
    let mut weights = Vec::new();
    for right in [false, true] {
        let distances: Vec<f64> = running
            .iter()
            .map(|r| (r - TIME_CUTOFF) / TIME_BANDWIDTH)
            .filter(|d| d.abs() < 1.0 && if right { *d >= 0.0 } else { *d < 0.0 })
            .collect();
        let mut gram = vec![vec![0.0; 4]; 4];
        for &d in &distances {
            let (b, w) = (basis(d), 1.0 - d.abs());
            for r in 0..4 {
                for c in 0..4 {
                    gram[r][c] += w * b[r] * b[c];
                }
            }
        }
        let intercept_row = invert(&gram)[0].clone();
        let sign = if right { 1.0 } else { -1.0 };
        weights.extend(distances.iter().map(|&d| {
            let b = basis(d);
            sign * (1.0 - d.abs()) * (0..4).map(|a| intercept_row[a] * b[a]).sum::<f64>()
        }));
    }
    weights
}

/// The sampling standard deviation of the jump under the generated errors. Time is a fixed
/// design and the first stage is exactly one, so the jump is the weighted sum of the outcome
/// with the weights above, and its standard deviation is `sqrt(a' G a)` with
/// `G[i][j] = 0.25 / (1 - 0.49) 0.7^|i - j|`.
fn analytic_jump_sd(running: &[f64]) -> f64 {
    let weights = jump_weights(running);
    let marginal = 0.25 / (1.0 - 0.49);
    let mut variance = 0.0;
    for (i, a) in weights.iter().enumerate() {
        for (j, b) in weights.iter().enumerate() {
            variance += a * b * marginal * 0.7_f64.powf(i.abs_diff(j) as f64);
        }
    }
    variance.sqrt()
}

fn time_query() -> LocalPolynomialRatioQuery {
    query(
        TIME_CUTOFF,
        TIME_BANDWIDTH,
        false,
        Some(LocalRatioOptions { temporal_replicates: Some(199), ..LocalRatioOptions::default() }),
    )
}

/// The point estimate against the independent cubic fit and the jump weights' weighted sum.
fn assert_time_point(estimate: f64, (time, treated, outcome): &(Vec<f64>, Vec<f64>, Vec<f64>)) {
    let want = reference(time, outcome, treated, TIME_CUTOFF, TIME_BANDWIDTH, false);
    assert!((want.first - 1.0).abs() < 1e-10, "{}", want.first);
    assert!((estimate - want.estimate).abs() < 1e-8, "{estimate} vs {}", want.estimate);
    let weights = jump_weights(time);
    let window: Vec<usize> =
        (0..time.len()).filter(|&i| (time[i] - TIME_CUTOFF).abs() < TIME_BANDWIDTH).collect();
    assert_eq!(window.len(), weights.len());
    let weighted: f64 = window.iter().zip(&weights).map(|(&row, a)| a * outcome[row]).sum();
    assert!((weighted - want.estimate).abs() < 1e-8, "{weighted} vs {}", want.estimate);
}

/// The prewhitened moving-block bootstrap of the time design: the published jump against the
/// independent cubic fit and its weighted-sum form, the HC0 standard error against the
/// independent sandwich, and the block-bootstrap standard error against the analytic AR(1)
/// standard deviation of the jump, within the sampling error of the route's own estimate of
/// that deviation (the autoregressive coefficient's sampling sd moves the long-run sd by 13%,
/// the innovation variance by 3% and the interquartile range of 199 replicates by 8%: 16%
/// together, so a factor of 1.6 is three standard deviations).
#[test]
fn the_time_discontinuity_block_bootstrap_matches_the_analytic_ar1_jump_sd() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:temporal_fuzzy_jump:local_quadratic_cubic_rbc_prewhitened_block_bootstrap:pointwise_95_student_interval"
    );
    let series = time_series();
    let (time, treated, outcome) = &series;
    let result = run(&data(time, treated, outcome), time_query(), None);
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "local_polynomial_ratio:temporal_fuzzy_jump:\
             local_quadratic_cubic_rbc_prewhitened_block_bootstrap:pointwise_95_student_interval"
        )
    );
    let rollout = result.quasi_rollout().expect("a rollout payload");
    let overall = rollout.overall().unwrap();
    assert_time_point(overall.estimate, &series);
    let want = reference(time, outcome, treated, TIME_CUTOFF, TIME_BANDWIDTH, false);
    let hc0 = rollout.diagnostic("hc0_ratio_standard_error").unwrap();
    assert!((hc0 - want.se).abs() < 1e-8 * (1.0 + hc0), "{hc0} vs {}", want.se);
    let serial_sd = analytic_jump_sd(time);
    let block_se = overall.standard_error.unwrap();
    assert!(
        (block_se / serial_sd).ln().abs() < 1.6_f64.ln(),
        "block bootstrap SE {block_se} vs the analytic AR(1) standard deviation {serial_sd}"
    );
    // The serial dependence is what the independent-error sandwich misses.
    assert!(block_se > 1.3 * hc0);
    assert!((overall.estimate - 1.0).abs() < 4.0 * serial_sd);
    let [lower, upper] = overall.interval.expect("the row's interval is published");
    assert!(lower < overall.estimate && overall.estimate < upper);
}

/// The posterior of the same design at the row's 500 draws: its spread against the analytic
/// AR(1) standard deviation of the jump. The posterior redraws the error model the bootstrap
/// fits, so against the analytic deviation it carries that model's estimation error (16%) and
/// the spread of its own draws (7%), 17% together: a factor of 1.8 is three standard
/// deviations.
#[test]
fn the_time_discontinuity_block_posterior_matches_the_analytic_ar1_jump_sd() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:temporal_fuzzy_jump:local_quadratic_cubic_rbc_prewhitened_block_bayesian_bootstrap:pointwise_95_posterior_quantiles"
    );
    let series = time_series();
    let (time, treated, outcome) = &series;
    let config = BayesianConfig::conjugate().n_draws(600);
    let result =
        run(&data(time, treated, outcome), time_query(), Some(InferenceMode::Bayesian(config)));
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "local_polynomial_ratio:temporal_fuzzy_jump:\
             local_quadratic_cubic_rbc_prewhitened_block_bayesian_bootstrap:\
             pointwise_95_posterior_quantiles"
        )
    );
    let rollout = result.quasi_rollout().expect("a rollout payload");
    assert_eq!(rollout.design.as_ref(), "temporal_fuzzy_rd");
    assert!(rollout.uncertainty.starts_with("bayesian_"));
    let serial_sd = analytic_jump_sd(time);
    let posterior_sd = rollout.diagnostic("posterior_sd").unwrap();
    assert!(
        (posterior_sd / serial_sd).ln().abs() < 1.8_f64.ln(),
        "posterior sd {posterior_sd} vs the analytic AR(1) standard deviation {serial_sd}"
    );
    let overall = rollout.overall().unwrap();
    assert!((overall.estimate - 1.0).abs() < 4.0 * serial_sd);
    let [lower, upper] = overall.interval.expect("the row's interval is published");
    assert!(lower < overall.estimate && overall.estimate < upper);
}

// ------------------------------------------------------------------ regression kink in time

/// The planted ratio of the slope changes in time.
const TIME_KINK_RATIO: f64 = 2.0;

/// A calendar series of 2,000 periods with a dose that kinks at the cutoff,
/// `1 + 0.5 s + 3 max(s, 0) + 0.02 noise` with `s` the time from the cutoff in bandwidths, and
/// an outcome `0.7 + 0.5 s + 0.3 s^2 + 0.1 s^3 + 2 dose + error_scale e`, `e` a stationary
/// AR(1) error of coefficient 0.7 and innovation sd 0.5 (the coverage harness's design).
/// Returns `(time, dose, outcome, e)`. The outcome's smooth part is a cubic through the cutoff,
/// so its slope change is exactly twice the dose's plus the error's.
fn time_kink_series(error_scale: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Rng(29);
    let (mut time, mut dose, mut outcome, mut errors) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut error = 0.0;
    for period in 1..=2000_u32 {
        error = 0.7 * error + 0.5 * rng.normal();
        let t = f64::from(period);
        let s = (t - TIME_CUTOFF) / TIME_BANDWIDTH;
        let d = 1.0 + 0.5 * s + 3.0 * s.max(0.0) + 0.02 * rng.normal();
        time.push(t);
        dose.push(d);
        outcome.push(
            0.7 + 0.5 * s
                + 0.3 * s * s
                + 0.1 * s.powi(3)
                + TIME_KINK_RATIO * d
                + error_scale * error,
        );
        errors.push(error);
    }
    (time, dose, outcome, errors)
}

/// Signed row weights of the quartic slope change on the window rows, the left side then the
/// right side in time order: the slope change of a column per unit of time is its weighted
/// sum. A side's weight on a row is the slope loading `w (G^-1 b)_1 / h` of the
/// triangular-kernel weighted quartic fit, negative left of the cutoff.
fn slope_weights(running: &[f64]) -> Vec<f64> {
    let basis = |d: f64| [1.0, d, d * d, d * d * d, d * d * d * d];
    let mut weights = Vec::new();
    for right in [false, true] {
        let distances: Vec<f64> = running
            .iter()
            .map(|r| (r - TIME_CUTOFF) / TIME_BANDWIDTH)
            .filter(|d| d.abs() < 1.0 && if right { *d >= 0.0 } else { *d < 0.0 })
            .collect();
        let mut gram = vec![vec![0.0; 5]; 5];
        for &d in &distances {
            let (b, w) = (basis(d), 1.0 - d.abs());
            for r in 0..5 {
                for c in 0..5 {
                    gram[r][c] += w * b[r] * b[c];
                }
            }
        }
        let slope_row = invert(&gram)[1].clone();
        let sign = if right { 1.0 } else { -1.0 };
        weights.extend(distances.iter().map(|&d| {
            let b = basis(d);
            sign * (1.0 - d.abs()) * (0..5).map(|a| slope_row[a] * b[a]).sum::<f64>()
                / TIME_BANDWIDTH
        }));
    }
    weights
}

/// The window rows `|time - cutoff| < bandwidth` in time order, aligned with the weights.
fn time_window(time: &[f64]) -> Vec<usize> {
    (0..time.len()).filter(|&i| (time[i] - TIME_CUTOFF).abs() < TIME_BANDWIDTH).collect()
}

/// `sqrt(a' G a)` for the generated AR(1) error, `G[i][j] = 0.25 / (1 - 0.49) 0.7^|i - j|`.
fn ar1_weighted_sd(weights: &[f64]) -> f64 {
    let marginal = 0.25 / (1.0 - 0.49);
    let mut variance = 0.0;
    for (i, a) in weights.iter().enumerate() {
        for (j, b) in weights.iter().enumerate() {
            variance += a * b * marginal * 0.7_f64.powf(i.abs_diff(j) as f64);
        }
    }
    variance.sqrt()
}

/// The regression kink in time with the prewhitened moving-block bootstrap, on a planted kink
/// whose outcome is a cubic in time plus twice the dose plus an AR(1) error. A local quartic
/// reproduces the cubic exactly, so the published ratio is exactly
/// `2 + (a . e) / (a . dose)` with `a` the independent quartic slope weights and `e` the
/// planted error (asserted at 1e-8, the fit's rounding), and equals the independent weighted
/// quartic fit; the published first stage is `a . dose`. The Student interval is the point
/// plus or minus the Student 97.5% quantile at the published degrees of freedom times the
/// published standard error (1e-9, rounding). The bootstrap standard error is held to the
/// analytic deviation `sqrt(a' G a) / (a . dose)` of the ratio under the generated AR(1) error
/// within a factor of 1.9: the route estimates the error model (at most 16% on the long-run
/// sd, as for the jump, allowed 20% here for the slope weights) and the interquartile range of
/// 199 replicates (8%), together 22%, and 1.9 is three of those standard deviations.
#[test]
fn the_time_kink_block_bootstrap_publishes_the_planted_slope_ratio_and_its_ar1_spread() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:temporal_regression_kink:local_quartic_slope_rbc_prewhitened_block_bootstrap:pointwise_95_student_interval"
    );
    let (time, dose, outcome, errors) = time_kink_series(1.0);
    let query = query(
        TIME_CUTOFF,
        TIME_BANDWIDTH,
        true,
        Some(LocalRatioOptions { temporal_replicates: Some(199), ..LocalRatioOptions::default() }),
    );
    let result = run(&data(&time, &dose, &outcome), query, None);
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "local_polynomial_ratio:temporal_regression_kink:\
             local_quartic_slope_rbc_prewhitened_block_bootstrap:pointwise_95_student_interval"
        )
    );
    let rollout = result.quasi_rollout().expect("a rollout payload");
    assert_eq!(rollout.design.as_ref(), "temporal_regression_kink");
    let overall = rollout.overall().unwrap();
    let point = overall.estimate;

    let weights = slope_weights(&time);
    let window = time_window(&time);
    assert_eq!(window.len(), weights.len());
    let first: f64 = window.iter().zip(&weights).map(|(&row, a)| a * dose[row]).sum();
    let loaded_error: f64 = window.iter().zip(&weights).map(|(&row, a)| a * errors[row]).sum();
    let planted = TIME_KINK_RATIO + loaded_error / first;
    rel_close(point, planted, 1e-8, "ratio against the planted slope ratio and its loaded error");
    rel_close(rollout.diagnostic("first_stage").unwrap(), first, 1e-8, "first stage");
    let want = reference(&time, &outcome, &dose, TIME_CUTOFF, TIME_BANDWIDTH, true);
    rel_close(point, want.estimate, 1e-8, "ratio against the independent quartic fit");

    let se = overall.standard_error.expect("the bootstrap standard error");
    let degrees = rollout.diagnostic("interval_degrees_of_freedom").expect("Student reference");
    let critical = antecedent_stats::special::student_t_ppf(0.975, degrees);
    let [lower, upper] = overall.interval.expect("the row's interval is published");
    rel_close(upper, point + critical * se, 1e-9, "Student interval upper");
    rel_close(lower, point - critical * se, 1e-9, "Student interval lower");

    let serial_sd = ar1_weighted_sd(&weights) / first.abs();
    assert!(
        (se / serial_sd).ln().abs() < 1.9_f64.ln(),
        "block bootstrap SE {se} vs the analytic AR(1) deviation of the ratio {serial_sd}"
    );
}

/// The block Bayesian bootstrap of the regression kink in time on a noiseless planted kink:
/// the outcome is a cubic in time plus exactly twice the dose, the dose keeps its noise. A
/// local quartic reproduces the cubic, so the slope ratio is the planted 2 exactly and the
/// structural series `Y - 2 T` is an exact cubic on each side: the route models no structural
/// error, every redrawn dose error moves numerator and denominator in the ratio 2, and every
/// posterior draw is the planted 2. Asserted: each draw, the published point, both 95%
/// quantiles and the posterior sd against 2 and 0 at 1e-9 (the fit's rounding), and the
/// published first stage against the independent quartic slope weights' sum `a . dose`.
#[test]
fn the_time_kink_block_posterior_collapses_on_the_planted_slope_ratio() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:temporal_regression_kink:local_quartic_slope_rbc_prewhitened_block_bayesian_bootstrap:pointwise_95_posterior_quantiles"
    );
    let (time, dose, outcome, _) = time_kink_series(0.0);
    let query = query(
        TIME_CUTOFF,
        TIME_BANDWIDTH,
        true,
        Some(LocalRatioOptions { temporal_replicates: Some(199), ..LocalRatioOptions::default() }),
    );
    let config = BayesianConfig::conjugate().n_draws(600);
    let result = run(&data(&time, &dose, &outcome), query, Some(InferenceMode::Bayesian(config)));
    assert_eq!(
        unit_of(&result).as_deref(),
        Some(
            "local_polynomial_ratio:temporal_regression_kink:\
             local_quartic_slope_rbc_prewhitened_block_bayesian_bootstrap:\
             pointwise_95_posterior_quantiles"
        )
    );
    let rollout = result.quasi_rollout().expect("a rollout payload");
    assert_eq!(rollout.design.as_ref(), "temporal_regression_kink");
    assert!(rollout.uncertainty.starts_with("bayesian_"));

    let posterior = result.posterior.as_ref().expect("a posterior");
    let draws = posterior.draws.column(posterior.effect_column().unwrap()).unwrap();
    assert!(draws.len() >= 500, "{} finite draws", draws.len());
    for draw in draws {
        assert!((draw - TIME_KINK_RATIO).abs() < 1e-9, "draw {draw}");
    }
    let overall = rollout.overall().unwrap();
    assert!((overall.estimate - TIME_KINK_RATIO).abs() < 1e-9, "point {}", overall.estimate);
    let [lower, upper] = overall.interval.expect("the row's interval is published");
    assert!((lower - TIME_KINK_RATIO).abs() < 1e-9, "lower {lower}");
    assert!((upper - TIME_KINK_RATIO).abs() < 1e-9, "upper {upper}");
    let posterior_sd = rollout.diagnostic("posterior_sd").unwrap();
    assert!(posterior_sd.abs() < 1e-9, "posterior sd {posterior_sd}");

    let weights = slope_weights(&time);
    let window = time_window(&time);
    let first: f64 = window.iter().zip(&weights).map(|(&row, a)| a * dose[row]).sum();
    rel_close(rollout.diagnostic("first_stage").unwrap(), first, 1e-8, "first stage");
}
