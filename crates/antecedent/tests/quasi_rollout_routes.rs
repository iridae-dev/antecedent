//! Rollout designs through the compiler: heterogeneity-robust and covariate-adjusted
//! difference in differences, the resampled augmented panel, conformal and multi-unit
//! synthetic control, and the local ratio with a selected bandwidth or a calendar-time running
//! variable. Each route executes from its compiled plan, recovers a simulated known truth,
//! reports its whole-procedure intervals as unsupported with calibration `not_measured`, keeps the
//! design's own assumptions in the identification, and refuses what it must with the next
//! attempt.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{BayesianConfig, InferenceMode, Study, StudyResult};
use antecedent_core::{
    Assumption, LocalBandwidthRule, LocalPolynomialRatioQuery, LocalRatioOptions, VariableId,
};
use antecedent_data::TabularData;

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

fn has_assumption(result: &StudyResult, id: &str) -> bool {
    result.identification.required_assumptions.entries.iter().any(
        |record| matches!(&record.assumption, Assumption::Custom { id: name, .. } if name.as_ref() == id),
    )
}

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

/// Signed row weights of the reference jump on the window rows, left side then right side in
/// running order: the jump of a column is its weighted sum. A side's weight on a row is the
/// cubic fit's intercept loading `w (G^-1 x)_0`, negative left of the cutoff.
fn reference_jump_weights(running: &[f64], cutoff: f64, h: f64) -> Vec<f64> {
    let basis = |d: f64| [1.0, d, d * d, d * d * d];
    let mut weights = Vec::new();
    for right in [false, true] {
        let distances: Vec<f64> = running
            .iter()
            .map(|r| (r - cutoff) / h)
            .filter(|d| d.abs() < 1.0 && if right { *d >= 0.0 } else { *d < 0.0 })
            .collect();
        let mut gram = vec![vec![0.0; 4]; 4];
        for &d in &distances {
            let (x, w) = (basis(d), 1.0 - d.abs());
            for a in 0..4 {
                for b in 0..4 {
                    gram[a][b] += w * x[a] * x[b];
                }
            }
        }
        // The Gram matrix is symmetric, so this is the intercept row of its inverse.
        let bread0 = solve(gram, vec![1.0, 0.0, 0.0, 0.0]);
        let sign = if right { 1.0 } else { -1.0 };
        weights.extend(distances.iter().map(|&d| {
            let x = basis(d);
            sign * (1.0 - d.abs()) * (0..4).map(|a| bread0[a] * x[a]).sum::<f64>()
        }));
    }
    weights
}

/// Independent robust-bias-corrected fuzzy-RD reference. On each side of the cutoff it fits the
/// triangular-kernel weighted cubic polynomial `y ~ 1 + d + d^2 + d^3` (`d = (r - c) / h`) by
/// normal equations; the corrected side coefficient is the cubic fit's intercept (the quadratic
/// intercept minus the projection of its omitted cubic term is that intercept by
/// Frisch-Waugh). Returns `(estimate, standard error, reduced form, first stage)` with the
/// per-side HC0 covariance of the intercepts, combined by the delta method for the ratio.
fn reference_fuzzy_rd(
    running: &[f64],
    outcome: &[f64],
    treatment: &[f64],
    cutoff: f64,
    h: f64,
) -> (f64, f64, f64, f64) {
    // (intercept_y, intercept_t, var_y, var_t, cov_yt) of one side.
    let side = |right: bool| -> (f64, f64, f64, f64, f64) {
        let rows: Vec<(usize, f64)> = (0..running.len())
            .filter_map(|i| {
                let d = (running[i] - cutoff) / h;
                (d.abs() < 1.0 && if right { d >= 0.0 } else { d < 0.0 }).then_some((i, d))
            })
            .collect();
        let basis = |d: f64| [1.0, d, d * d, d * d * d];
        let mut gram = vec![vec![0.0; 4]; 4];
        let (mut ry, mut rt) = (vec![0.0; 4], vec![0.0; 4]);
        for &(i, d) in &rows {
            let (x, w) = (basis(d), 1.0 - d.abs());
            for a in 0..4 {
                ry[a] += w * x[a] * outcome[i];
                rt[a] += w * x[a] * treatment[i];
                for b in 0..4 {
                    gram[a][b] += w * x[a] * x[b];
                }
            }
        }
        let beta_y = solve(gram.clone(), ry);
        let beta_t = solve(gram.clone(), rt);
        // First row of the inverse Gram matrix: bread[0] solves gram * bread[0] = e_0.
        let bread0 = solve(gram, vec![1.0, 0.0, 0.0, 0.0]);
        let (mut vy, mut vt, mut cyt) = (0.0, 0.0, 0.0);
        for &(i, d) in &rows {
            let (x, w) = (basis(d), 1.0 - d.abs());
            let ey = outcome[i] - (0..4).map(|a| beta_y[a] * x[a]).sum::<f64>();
            let et = treatment[i] - (0..4).map(|a| beta_t[a] * x[a]).sum::<f64>();
            // The intercept's influence on row i is (bread row 0) . x_i * w * e.
            let loading: f64 = (0..4).map(|a| bread0[a] * x[a]).sum::<f64>() * w;
            vy += (loading * ey).powi(2);
            vt += (loading * et).powi(2);
            cyt += loading * loading * ey * et;
        }
        (beta_y[0], beta_t[0], vy, vt, cyt)
    };
    let (left, right) = (side(false), side(true));
    let reduced = right.0 - left.0;
    let first = right.1 - left.1;
    let (vy, vt, cyt) = (left.2 + right.2, left.3 + right.3, left.4 + right.4);
    let variance = vy / first.powi(2) + reduced.powi(2) * vt / first.powi(4)
        - 2.0 * reduced * cyt / first.powi(3);
    (reduced / first, variance.sqrt(), reduced, first)
}

#[test]
fn fuzzy_rd_with_a_selected_bandwidth_and_diagnostics_recovers_the_effect() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:fuzzy_jump:local_quadratic_cubic_rbc_hc0_delta_mse_optimal_bandwidth:pointwise_95_normal_interval"
    );
    let mut rng = Rng(11);
    let (mut running, mut treatment, mut outcome, mut covariate) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..6000 {
        let r = 2.0 * rng.uniform() - 1.0;
        let t = if rng.uniform() < if r >= 0.0 { 0.8 } else { 0.2 } { 1.0 } else { 0.0 };
        running.push(r);
        treatment.push(t);
        outcome.push(1.0 + r + 0.5 * r * r - 0.8 * r.powi(3) + 2.0 * t + 0.5 * rng.normal());
        covariate.push(r + 0.3 * rng.normal());
    }
    let data = TabularData::from_f64_columns([
        ("running", running.as_slice()),
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("z", covariate.as_slice()),
    ])
    .unwrap();
    let query = LocalPolynomialRatioQuery {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(1),
        running: VariableId::from_raw(0),
        cutoff: 0.0,
        bandwidth: 0.8,
        kink: false,
        options: Some(LocalRatioOptions {
            bandwidth_rule: LocalBandwidthRule::MseOptimal,
            temporal_replicates: None,
            density_test: true,
            balance_covariates: Arc::from([VariableId::from_raw(3)]),
        }),
    };
    let result = Study::tabular(data)
        .query(query)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(1))
        .unwrap();
    assert_eq!(
        result.logical_plan.estimator.as_deref(),
        Some("quasi.fuzzy_rd.mse_optimal_bandwidth_rbc")
    );
    let rollout = result.quasi_rollout().unwrap();
    let overall = rollout.overall().unwrap();
    let se = overall.standard_error.unwrap();
    // The estimate and its HC0 delta-method SE at the selected bandwidth are the independent
    // cubic-fit reference, not a band around the truth.
    let h = rollout.diagnostic("bandwidth").unwrap();
    let (reference, reference_se, _, first) =
        reference_fuzzy_rd(&running, &outcome, &treatment, 0.0, h);
    assert!((overall.estimate - reference).abs() < 1e-8, "{} vs {reference}", overall.estimate);
    assert!((se - reference_se).abs() < 1e-8 * (1.0 + reference_se), "{se} vs {reference_se}");
    assert!((rollout.diagnostic("hc0_ratio_standard_error").unwrap() - reference_se).abs() < 1e-8);
    assert!(first > 0.5 && first < 0.7, "first stage {first} should be near the 0.6 jump");
    assert!((overall.estimate - 2.0).abs() < 4.0 * se);
    assert!(rollout.diagnostic("bandwidth").unwrap() <= 0.8);
    assert!(rollout.diagnostic("density_p_value").unwrap() > 1e-3);
    assert!(rollout.diagnostic("balance_z_variable_3").unwrap().abs() < 4.0);
    assert!(result.local_polynomial_ratio().is_none());
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn a_discontinuity_in_time_uses_a_block_bootstrap_and_respects_the_sampling_design() {
    antecedent::evidence_unit!(
        "graphless",
        "local_polynomial_ratio:temporal_fuzzy_jump:local_quadratic_cubic_rbc_prewhitened_block_bootstrap:pointwise_95_student_interval"
    );
    let mut rng = Rng(12);
    let (mut time, mut treated, mut y) = (Vec::new(), Vec::new(), Vec::new());
    let mut error = 0.0;
    for period in 1..=2000_u32 {
        error = 0.7 * error + 0.5 * rng.normal();
        let t = f64::from(period);
        let d = if t >= 1000.0 { 1.0 } else { 0.0 };
        time.push(t);
        treated.push(d);
        y.push(0.001 * t + d + error);
    }
    let data = TabularData::from_f64_columns([
        ("time", time.as_slice()),
        ("treatment", treated.as_slice()),
        ("outcome", y.as_slice()),
    ])
    .unwrap();
    let query = LocalPolynomialRatioQuery {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(1),
        running: VariableId::from_raw(0),
        cutoff: 1000.0,
        bandwidth: 300.0,
        kink: false,
        options: Some(LocalRatioOptions {
            temporal_replicates: Some(199),
            ..LocalRatioOptions::default()
        }),
    };
    let result = Study::tabular(data.clone())
        .query(query.clone())
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(3))
        .unwrap();
    assert_eq!(result.logical_plan.plan_id.as_ref(), "quasi.temporal_fuzzy_rd");
    let rollout = result.quasi_rollout().unwrap();
    let overall = rollout.overall().unwrap();
    let block_se = overall.standard_error.unwrap();
    // The point estimate and the HC0 SE are the independent cubic-fit reference at the declared
    // bandwidth (the first stage of a sharp calendar-time design is exactly one).
    let (reference, reference_hc0, _, first) =
        reference_fuzzy_rd(&time, &y, &treated, 1000.0, 300.0);
    assert!((first - 1.0).abs() < 1e-10, "{first}");
    assert!((overall.estimate - reference).abs() < 1e-8, "{} vs {reference}", overall.estimate);
    let hc0 = rollout.diagnostic("hc0_ratio_standard_error").unwrap();
    assert!((hc0 - reference_hc0).abs() < 1e-8 * (1.0 + hc0), "{hc0} vs {reference_hc0}");
    // The interval is checked against the known error law, not against another resampling
    // scheme. Time is a fixed design and the first stage is exactly one, so the estimate is
    // the reference jump weights applied to the outcome, and its standard deviation under the
    // generated AR(1) errors (coefficient 0.7, innovation sd 0.5, one recursion through the
    // cutoff) is sqrt(a' G a) with G[i][j] = 0.25 / (1 - 0.49) * 0.7^|i - j|.
    let side_rows = |right: bool| -> Vec<usize> {
        (0..time.len())
            .filter(|&i| {
                (time[i] - 1000.0).abs() < 300.0
                    && if right { time[i] >= 1000.0 } else { time[i] < 1000.0 }
            })
            .collect()
    };
    let (left, right) = (side_rows(false), side_rows(true));
    assert_eq!((left.len(), right.len()), (299, 300));
    // Blocks of innovations are the rounded cube root of the smaller side's rows.
    let block = (left.len().min(right.len()) as f64).cbrt().round() as usize;
    assert_eq!(block, 7);
    assert_eq!(rollout.diagnostic("block_length"), Some(7.0));
    let weights = reference_jump_weights(&time, 1000.0, 300.0);
    assert_eq!(weights.len(), left.len() + right.len());
    let jump: f64 = left.iter().chain(&right).zip(&weights).map(|(&row, a)| a * y[row]).sum();
    assert!((jump - reference).abs() < 1e-8, "{jump} vs {reference}");
    let marginal_variance = 0.25 / (1.0 - 0.49);
    let mut serial_variance = 0.0;
    for (i, a) in weights.iter().enumerate() {
        for (j, b) in weights.iter().enumerate() {
            serial_variance += a * b * marginal_variance * 0.7_f64.powf(i.abs_diff(j) as f64);
        }
    }
    let serial_sd = serial_variance.sqrt();
    // The route estimates that standard deviation from an AR(1) model of the 599 window
    // residuals and the interquartile range of 199 replicates. The coefficient's sampling sd
    // (about 0.04) moves the long-run sd by 1 / (1 - 0.7) per unit (13%), the innovation
    // variance adds 3% and the interquartile range of 199 replicates 8%: 16% together, so
    // three standard deviations is a factor of 1.6 either way.
    assert!(
        (block_se / serial_sd).ln().abs() < 1.6_f64.ln(),
        "block bootstrap SE {block_se} vs the analytic AR(1) standard deviation {serial_sd}"
    );
    assert!(block_se > 1.3 * hc0);
    assert!((overall.estimate - 1.0).abs() < 4.0 * block_se);
    assert!(has_assumption(&result, "no_concurrent_discontinuity_at_the_cutoff_date"));
    let bayesian = Study::tabular(data.clone())
        .query(query.clone())
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400)))
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(3))
        .unwrap();
    let posterior_rollout = bayesian.quasi_rollout().unwrap();
    assert_eq!(posterior_rollout.design.as_ref(), "temporal_fuzzy_rd");
    assert!(posterior_rollout.uncertainty.starts_with("bayesian_"));
    let posterior_sd = posterior_rollout.diagnostic("posterior_sd").unwrap();
    // The posterior redraws the error model the bootstrap fitted, so its sd shares that
    // model's estimation error with the bootstrap SE and differs from it by resampling noise
    // alone: the interquartile range of 199 replicates (8%) and the sd of 400 draws that also
    // carry the coefficient's posterior spread (7%), 11% together, so a factor of 1.45 is
    // about three and a half standard deviations. Against the analytic sd it carries the
    // model's estimation error as well.
    assert!(
        (posterior_sd / block_se).ln().abs() < 1.45_f64.ln(),
        "posterior sd {posterior_sd} vs block bootstrap SE {block_se}"
    );
    assert!(
        (posterior_sd / serial_sd).ln().abs() < 1.6_f64.ln(),
        "posterior sd {posterior_sd} vs the analytic AR(1) standard deviation {serial_sd}"
    );
    assert!(posterior_sd > 1.3 * rollout.diagnostic("hc0_ratio_standard_error").unwrap());
    assert!((posterior_rollout.overall().unwrap().estimate - 1.0).abs() < 4.0 * posterior_sd);
    let refused = Study::tabular(data)
        .query(query)
        .sampling_design(antecedent_core::DeclaredSamplingDesign::ClusteredPanel)
        .build()
        .and_then(|study| study.run(&ExecutionContext::for_tests(3)))
        .unwrap_err();
    assert_eq!(refused.reason_code(), Some("option_not_applicable"), "{refused}");
}
