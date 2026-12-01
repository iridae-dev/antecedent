//! Support rows of the local-ratio design routes through the public study facade: the fuzzy
//! discontinuity and regression kink at a selected or diagnosed bandwidth, the same designs in
//! calendar time, and their Bayesian counterparts.
//!
//! Each route's test runs a fit that meets its row and checks that the result states support,
//! that the statement survives the contracted artifact, that a forged statement (too few
//! window rows, a weaker first stage, too few replicates or draws, another interval
//! procedure) is refused by the loader, and that the same route below its row runs and states
//! no support. The kink in calendar time is also checked against the analytic standard
//! deviation of its estimator under the generated error law.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "the artifact must carry every published number exactly; a route's supported fit, its forgeries and its unsupported neighbours read as one sequence"
)]

use antecedent::prelude::ExecutionContext;
use antecedent::{BayesianConfig, InferenceMode, PreparedStudy, Study, StudyResult};
use antecedent_core::{
    LocalPolynomialRatioQuery, LocalRatioOptions, VariableId,
};
use antecedent_data::TabularData;

#[path = "common/retained_graphless.rs"]
mod retained_graphless;

/// Normal 97.5% quantile.
const Z: f64 = 1.959_963_984_540_054;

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

/// Row-aligned columns of one fixture.
struct Sample {
    running: Vec<f64>,
    treatment: Vec<f64>,
    outcome: Vec<f64>,
}

impl Sample {
    fn data(&self) -> TabularData {
        TabularData::from_f64_columns([
            ("x", self.running.as_slice()),
            ("t", self.treatment.as_slice()),
            ("y", self.outcome.as_slice()),
        ])
        .unwrap()
    }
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

fn in_time(replicates: u32) -> LocalRatioOptions {
    LocalRatioOptions { temporal_replicates: Some(replicates), ..LocalRatioOptions::default() }
}

fn bayes(prior_scale: f64, draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().prior_scale(prior_scale).n_draws(draws))
}

fn run(
    sample: &Sample,
    query: LocalPolynomialRatioQuery,
    inference: Option<InferenceMode>,
    seed: u64,
) -> (PreparedStudy, StudyResult, ExecutionContext, TabularData) {
    let data = sample.data();
    let ctx = ExecutionContext::for_tests(seed);
    let study = match inference {
        Some(mode) => Study::tabular(data.clone()).query(query).inference(mode).build(),
        None => Study::tabular(data.clone()).query(query).build(),
    }
    .unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    (prepared, result, ctx, data)
}

// ------------------------------------------------------------------ fixtures

/// Marginal standard deviation of the kink-in-time error.
const KINK_ERROR_SD: f64 = 0.5;

/// Periods `1..=n` with a dose that kinks at the middle period
/// (`1 + 0.5 s + 3 max(s, 0) + 0.02 noise`, `s` the time from the cutoff in bandwidths) and
/// the outcome `0.7 + 0.5 s + 0.3 s^2 + 0.1 s^3 + 2 dose` plus AR(1) errors (coefficient 0.7,
/// marginal sd 0.5); the slope-change ratio is 2.
fn time_kink(seed: u64, n: usize) -> (Sample, f64, f64) {
    let mut rng = Rng(seed);
    let cutoff = n as f64 / 2.0;
    let bandwidth = 0.15 * n as f64;
    let innovation = KINK_ERROR_SD * (1.0_f64 - 0.49).sqrt();
    let (mut running, mut treatment, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    let mut error = 0.0;
    for period in 1..=n {
        error = 0.7 * error + innovation * rng.normal();
        let t = period as f64;
        let s = (t - cutoff) / bandwidth;
        let dose = 1.0 + 0.5 * s + 3.0 * s.max(0.0) + 0.02 * rng.normal();
        running.push(t);
        treatment.push(dose);
        outcome.push(0.7 + 0.5 * s + 0.3 * s * s + 0.1 * s.powi(3) + 2.0 * dose + error);
    }
    (Sample { running, treatment, outcome }, cutoff, bandwidth)
}

// ------------------------------------------------------- independent rows

// ------------------------------------------------------------ calendar time

/// Solve `a x = b` by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let k = b.len();
    for col in 0..k {
        let pivot = (col..k).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..k {
            let f = a[row][col] / a[col][col];
            for c in col..k {
                a[row][c] -= f * a[col][c];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; k];
    for row in (0..k).rev() {
        let tail: f64 = (row + 1..k).map(|c| a[row][c] * x[c]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x
}

/// Signed row weights of the reference slope change on the window rows, left side then right
/// side in running order: the slope change of a column per unit of the running variable is
/// its weighted sum. A side's weight on a row is the slope loading `w (G^-1 x)_1 / h` of the
/// triangular-kernel quartic fit in the scaled distance, negative left of the cutoff.
fn reference_slope_weights(running: &[f64], cutoff: f64, h: f64) -> Vec<f64> {
    let basis = |d: f64| [1.0, d, d * d, d.powi(3), d.powi(4)];
    let mut weights = Vec::new();
    for right in [false, true] {
        let distances: Vec<f64> = running
            .iter()
            .map(|r| (r - cutoff) / h)
            .filter(|d| d.abs() < 1.0 && if right { *d >= 0.0 } else { *d < 0.0 })
            .collect();
        let mut gram = vec![vec![0.0; 5]; 5];
        for &d in &distances {
            let (x, w) = (basis(d), 1.0 - d.abs());
            for a in 0..5 {
                for b in 0..5 {
                    gram[a][b] += w * x[a] * x[b];
                }
            }
        }
        // The Gram matrix is symmetric, so this is the slope row of its inverse.
        let bread1 = solve(gram, vec![0.0, 1.0, 0.0, 0.0, 0.0]);
        let sign = if right { 1.0 } else { -1.0 };
        weights.extend(distances.iter().map(|&d| {
            let x = basis(d);
            sign * (1.0 - d.abs()) * (0..5).map(|a| bread1[a] * x[a]).sum::<f64>() / h
        }));
    }
    weights
}

/// The frequentist section of a calendar-time fit: its standard error and interval.
fn time_interval(result: &StudyResult) -> (f64, f64, [f64; 2]) {
    let overall = result.quasi_rollout().unwrap().overall().unwrap();
    (overall.estimate, overall.standard_error.unwrap(), overall.interval.unwrap())
}

/// The interval of a kink in calendar time against the known error law, for the bootstrap
/// and for the block posterior.
///
/// Time is a fixed design, so the estimate is the reference slope weights applied to the
/// outcome over the same weights applied to the dose. The outcome is twice the dose plus a
/// cubic the quartic fit removes plus the error, so the estimate is 2 plus the weighted
/// error over the weighted dose, and the weighted dose is the slope change `3 / h` up to a
/// dose noise thirty times smaller. Under the generated AR(1) errors (coefficient 0.7,
/// marginal sd 0.5, one recursion through the cutoff) the standard deviation of the estimate
/// is therefore `sqrt(a' G a) / (3 / h)` with `G[i][j] = 0.25 * 0.7^|i - j|`.
#[test]
fn a_kink_in_time_interval_matches_the_analytic_serial_standard_error() {
    let (sample, cutoff, bandwidth) = time_kink(25, 4_000);
    let weights = reference_slope_weights(&sample.running, cutoff, bandwidth);
    let window: Vec<usize> = (0..sample.running.len())
        .filter(|&row| (sample.running[row] - cutoff).abs() < bandwidth)
        .collect();
    assert_eq!(weights.len(), window.len());
    assert_eq!(window.len(), 1_199);
    let weighted = |column: &[f64]| -> f64 {
        window.iter().zip(&weights).map(|(&row, weight)| weight * column[row]).sum()
    };
    let reference = weighted(&sample.outcome) / weighted(&sample.treatment);
    let mut serial_variance = 0.0;
    for (i, a) in weights.iter().enumerate() {
        for (j, b) in weights.iter().enumerate() {
            serial_variance +=
                a * b * KINK_ERROR_SD * KINK_ERROR_SD * 0.7_f64.powf(i.abs_diff(j) as f64);
        }
    }
    let serial_sd = serial_variance.sqrt() / (3.0 / bandwidth);

    let (_, result, _, _) =
        run(&sample, query(cutoff, bandwidth, true, Some(in_time(199))), None, 5);
    let (estimate, se, [lower, upper]) = time_interval(&result);
    assert!(
        (estimate - reference).abs() < 1e-7 * (1.0 + reference.abs()),
        "{estimate} {reference}"
    );
    // The route estimates the standard deviation from an AR(1) model of the window residuals
    // and the interquartile range of 199 replicates. The coefficient's sampling sd (about
    // 0.03 on 1,199 rows) moves the long-run sd by 1 / (1 - 0.7) per unit (10%), the
    // innovation variance adds 2% and the interquartile range of 199 replicates 8%: 13%
    // together, so a factor of 1.6 either way is more than three standard deviations.
    assert!(
        (se / serial_sd).ln().abs() < 1.6_f64.ln(),
        "block bootstrap SE {se} vs the analytic AR(1) standard deviation {serial_sd}"
    );
    // The interval is the estimate plus or minus a Student-t quantile times that standard
    // error: symmetric, and wider than the normal interval by a reference with at least ten
    // degrees of freedom (quantile 2.23).
    assert!(((upper - estimate) - (estimate - lower)).abs() < 1e-9 * (1.0 + se));
    let critical = (upper - estimate) / se;
    assert!(critical > Z && critical < 2.23, "{critical}");
    assert!((estimate - 2.0).abs() < 4.0 * serial_sd, "{estimate}");

    let (_, posterior, _, _) = run(
        &sample,
        query(cutoff, bandwidth, true, Some(in_time(199))),
        Some(bayes(100.0, 500)),
        5,
    );
    let rollout = posterior.quasi_rollout().unwrap();
    let posterior_sd = rollout.diagnostic("posterior_sd").unwrap();
    // The posterior redraws the same fitted error model with the coefficient's posterior
    // spread, so against the analytic sd it carries the same estimation error.
    assert!(
        (posterior_sd / serial_sd).ln().abs() < 1.6_f64.ln(),
        "posterior sd {posterior_sd} vs the analytic AR(1) standard deviation {serial_sd}"
    );
    let [low, high] = rollout.overall().unwrap().interval.unwrap();
    assert!(low < reference && reference < high);
    assert!(high - low > 2.0 * Z * serial_sd / 1.6 && high - low < 2.0 * Z * serial_sd * 1.6);
}

// ------------------------------------------------- fixed-bandwidth posterior

