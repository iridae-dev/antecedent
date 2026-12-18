//! Engineering tests of the state-space kernel. Every expected value is derived by hand in the
//! comment above it or computed by an independent dense joint-Gaussian conditioning written
//! in this file; none calls another filter.

use antecedent_core::identity::SemanticDigest;
use antecedent_core::{CancellationToken, ExecutionContext};
use antecedent_stats::result_law::{AlignmentKey, NormalityBasis, Operation, ResultLaw};

use super::*;
use crate::aggregate::{AggregateOperator, EdgePolicy, RowKind, RowSpec, WindowSpec};
use crate::error::ModelError;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    assert!((actual - expected).abs() <= tol, "{label}: {actual:.17e} vs {expected:.17e}");
}

fn assert_all_close(label: &str, actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_close(&format!("{label}[{i}]"), *a, *e, tol);
    }
}

// ---------------------------------------------------------------------------------------
// An independent dense joint-Gaussian reference.
// ---------------------------------------------------------------------------------------

fn mm(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            out[i * n + j] = sum;
        }
    }
    out
}

fn tr(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// Solve `A X = B` (`A` is `k x k`, `B` is `k x m`) by elimination with partial pivoting;
/// returns `X` and `ln |det A|`.
fn lu_solve(a: &[f64], k: usize, b: &[f64], m: usize) -> (Vec<f64>, f64) {
    let mut a = a.to_vec();
    let mut x = b.to_vec();
    let mut logdet = 0.0;
    for col in 0..k {
        let mut pivot = col;
        for row in (col + 1)..k {
            if a[row * k + col].abs() > a[pivot * k + col].abs() {
                pivot = row;
            }
        }
        if pivot != col {
            for j in 0..k {
                a.swap(col * k + j, pivot * k + j);
            }
            for j in 0..m {
                x.swap(col * m + j, pivot * m + j);
            }
        }
        let d = a[col * k + col];
        logdet += d.abs().ln();
        for row in (col + 1)..k {
            let factor = a[row * k + col] / d;
            for j in col..k {
                a[row * k + j] -= factor * a[col * k + j];
            }
            for j in 0..m {
                x[row * m + j] -= factor * x[col * m + j];
            }
        }
    }
    for col in (0..k).rev() {
        for j in 0..m {
            let mut sum = x[col * m + j];
            for l in (col + 1)..k {
                sum -= a[col * k + l] * x[l * m + j];
            }
            x[col * m + j] = sum / a[col * k + col];
        }
    }
    (x, logdet)
}

struct Dense {
    mean: Vec<f64>,
    cov: Vec<f64>,
    loglik: f64,
}

/// Condition `x ~ N(mu, s)` (`d` dimensions) on `y = C x + e`, `e ~ N(0, diag h)` (`k` rows).
fn condition(mu: &[f64], s: &[f64], d: usize, c: &[f64], k: usize, h: &[f64], y: &[f64]) -> Dense {
    if k == 0 {
        return Dense { mean: mu.to_vec(), cov: s.to_vec(), loglik: 0.0 };
    }
    let sct = mm(s, d, d, &tr(c, k, d), k);
    let mut syy = mm(c, k, d, &sct, k);
    for i in 0..k {
        syy[i * k + i] += h[i];
    }
    let cmu = mm(c, k, d, mu, 1);
    let resid: Vec<f64> = (0..k).map(|i| y[i] - cmu[i]).collect();
    let cs = tr(&sct, d, k);
    let width = d + 1;
    let mut rhs = vec![0.0; k * width];
    for i in 0..k {
        rhs[i * width] = resid[i];
        for j in 0..d {
            rhs[i * width + 1 + j] = cs[i * d + j];
        }
    }
    let (sol, logdet) = lu_solve(&syy, k, &rhs, width);
    let mut mean = mu.to_vec();
    let mut cov = s.to_vec();
    for i in 0..d {
        for p in 0..k {
            mean[i] += sct[i * k + p] * sol[p * width];
        }
        for j in 0..d {
            for p in 0..k {
                cov[i * d + j] -= sct[i * k + p] * sol[p * width + 1 + j];
            }
        }
    }
    let quad: f64 = (0..k).map(|i| resid[i] * sol[i * width]).sum();
    let loglik = -0.5 * (k as f64 * std::f64::consts::TAU.ln() + logdet + quad);
    Dense { mean, cov, loglik }
}

fn block(cov: &[f64], dd: usize, n: usize, bi: usize, bj: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = cov[(bi * n + i) * dd + bj * n + j];
        }
    }
    out
}

fn set_block(cov: &mut [f64], dd: usize, n: usize, bi: usize, bj: usize, value: &[f64]) {
    for i in 0..n {
        for j in 0..n {
            cov[(bi * n + i) * dd + bj * n + j] = value[i * n + j];
        }
    }
}

/// The joint law of `alpha_0 .. alpha_{horizon-1}` from the state equation, built block by
/// block: `Cov(alpha_{t+1}, alpha_s) = T Cov(alpha_t, alpha_s)` for `s <= t`.
fn stacked_prior(
    t: &[f64],
    rmat: &[f64],
    q: &[f64],
    a0: &[f64],
    p0: &[f64],
    n: usize,
    r: usize,
    horizon: usize,
) -> (Vec<f64>, Vec<f64>) {
    let dd = horizon * n;
    let mut mean = vec![0.0; dd];
    mean[..n].copy_from_slice(a0);
    let mut cov = vec![0.0; dd * dd];
    set_block(&mut cov, dd, n, 0, 0, p0);
    let rqr = mm(&mm(rmat, n, r, q, r), n, r, &tr(rmat, n, r), n);
    for step in 0..horizon.saturating_sub(1) {
        let next_mean = mm(t, n, n, &mean[step * n..(step + 1) * n], 1);
        mean[(step + 1) * n..(step + 2) * n].copy_from_slice(&next_mean);
        let diagonal = block(&cov, dd, n, step, step);
        let mut next = mm(&mm(t, n, n, &diagonal, n), n, n, &tr(t, n, n), n);
        for i in 0..n * n {
            next[i] += rqr[i];
        }
        set_block(&mut cov, dd, n, step + 1, step + 1, &next);
        for s in 0..=step {
            let moved = mm(t, n, n, &block(&cov, dd, n, step, s), n);
            set_block(&mut cov, dd, n, step + 1, s, &moved);
            set_block(&mut cov, dd, n, s, step + 1, &tr(&moved, n, n));
        }
    }
    (mean, cov)
}

fn assert_matches_dense(
    label: &str,
    out: &SmootherOutput,
    dense: &Dense,
    n: usize,
    horizon: usize,
) {
    let dd = horizon * n;
    let tol = 1e-10;
    for t in 0..horizon {
        for i in 0..n {
            assert_close(
                &format!("{label} mean[{t}][{i}]"),
                out.state_means()[t * n + i],
                dense.mean[t * n + i],
                tol,
            );
            for j in 0..n {
                assert_close(
                    &format!("{label} cov[{t}][{i}][{j}]"),
                    out.state_covs()[t * n * n + i * n + j],
                    dense.cov[(t * n + i) * dd + t * n + j],
                    tol,
                );
            }
        }
    }
    if !out.lag_one_covs().is_empty() {
        for t in 0..horizon - 1 {
            for i in 0..n {
                for j in 0..n {
                    assert_close(
                        &format!("{label} lag[{t}][{i}][{j}]"),
                        out.lag_one_covs()[t * n * n + i * n + j],
                        dense.cov[((t + 1) * n + i) * dd + t * n + j],
                        tol,
                    );
                }
            }
        }
    }
    assert_close(
        &format!("{label} loglik"),
        out.log_likelihood(),
        dense.loglik,
        1e-9 * (1.0 + dense.loglik.abs()),
    );
}

// ---------------------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------------------

fn scalar_model(t: f64, q: f64, a0: f64, p0: f64) -> StateSpaceModel {
    StateSpaceModel::new(1, 1, vec![t], vec![1.0], vec![q], vec![a0], vec![p0]).unwrap()
}

/// Three iid N(0,1) states: `T = 0`, `Q = 1`, `a0 = 0`, `P0 = 1`.
fn iid_model() -> StateSpaceModel {
    scalar_model(0.0, 1.0, 0.0, 1.0)
}

fn direct_rows(model: &StateSpaceModel, horizon: usize, h: f64) -> ObservationDesign {
    let specs = (0..horizon)
        .map(|t| ObservationRowSpec::new(format!("y{t}"), t, vec![1.0], 0.0, h))
        .collect();
    ObservationDesign::from_rows(model, horizon, specs).unwrap()
}

fn identity(n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    out
}

struct Case {
    model: StateSpaceModel,
    design: ObservationDesign,
    obs: Observations,
    dense: Dense,
}

const RAGGED_HORIZON: usize = 5;

/// Two latent coordinates observed as two series: series 0 to period 4, series 1 to period 2
/// (two periods short). Variances 0.5 and 0.3.
fn ragged_case() -> Case {
    let t = vec![0.5, 0.2, 0.1, 0.6];
    let q = vec![1.0, 0.3, 0.3, 0.5];
    let a0 = vec![0.2, -0.1];
    let p0 = vec![1.0, 0.2, 0.2, 0.8];
    let model =
        StateSpaceModel::new(2, 2, t.clone(), identity(2), q.clone(), a0.clone(), p0.clone())
            .unwrap();
    let loading = LatentLoading::selection(2, &[0, 1]).unwrap();
    let rows: Vec<RowSpec> = (0..2)
        .flat_map(|s| {
            (0..RAGGED_HORIZON).map(move |p| {
                RowSpec::new(
                    format!("y{s}_{p}"),
                    RowKind::Stock,
                    vec![(s * RAGGED_HORIZON + p, 1.0)],
                )
            })
        })
        .collect();
    let operator = AggregateOperator::from_rows(2 * RAGGED_HORIZON, rows).unwrap();
    let mut variances = vec![0.5; RAGGED_HORIZON];
    variances.extend(vec![0.3; RAGGED_HORIZON]);
    let design = ObservationDesign::from_aggregate(
        &model,
        &loading,
        &operator,
        &variances,
        None,
        RAGGED_HORIZON,
    )
    .unwrap();
    let data = vec![
        Some(0.7),
        Some(-0.2),
        Some(1.1),
        Some(0.4),
        Some(0.9),
        Some(0.3),
        Some(0.8),
        Some(-0.5),
        None,
        None,
    ];
    let obs = Observations::new(&design, data.clone()).unwrap();
    let (mean, cov) = stacked_prior(&t, &identity(2), &q, &a0, &p0, 2, 2, RAGGED_HORIZON);
    let dd = 2 * RAGGED_HORIZON;
    let (mut c, mut h, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for (i, value) in data.iter().enumerate() {
        if let Some(v) = value {
            let (s, p) = (i / RAGGED_HORIZON, i % RAGGED_HORIZON);
            let mut row = vec![0.0; dd];
            row[p * 2 + s] = 1.0;
            c.extend(row);
            h.push(variances[i]);
            y.push(*v);
        }
    }
    let dense = condition(&mean, &cov, dd, &c, y.len(), &h, &y);
    Case { model, design, obs, dense }
}

fn full_options() -> SmootherOptions {
    SmootherOptions::default().with_lag_one(true)
}

// ---------------------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------------------

#[test]
fn local_level_with_one_observation_halves_it() {
    // alpha ~ N(0, 1), y = alpha + eta, eta ~ N(0, 1), y = 3.
    // Prediction variance f = 1 + 1 = 2, v = 3, gain 1/2:
    // filtered mean 3/2, filtered variance 1 - 1/2 = 1/2.
    // y ~ N(0, 2): log density = -0.5 (ln 2 pi + ln 2 + 9/2).
    let model = scalar_model(1.0, 1.0, 0.0, 1.0);
    let design = direct_rows(&model, 1, 1.0);
    let obs = Observations::new(&design, vec![Some(3.0)]).unwrap();
    let out = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();
    assert_close("filtered mean", out.filtered_means()[0], 1.5, 1e-14);
    assert_close("filtered variance", out.filtered_covs()[0], 0.5, 1e-14);
    assert_close("predicted mean", out.predicted_means()[0], 0.0, 1e-15);
    assert_close("predicted variance", out.predicted_covs()[0], 1.0, 1e-15);
    let expected = -0.5 * (std::f64::consts::TAU.ln() + 2.0_f64.ln() + 4.5);
    assert_close("loglik", out.log_likelihood(), expected, 1e-13);
    assert_eq!((out.n_used(), out.n_zero_information(), out.n_missing()), (1, 0, 0));
    let innovation = out.innovations()[0];
    assert_close("v", innovation.value, 3.0, 1e-15);
    assert_close("f", innovation.variance, 2.0, 1e-15);

    let smoothed = smooth(&model, &design, &obs, &SmootherOptions::default(), &ctx()).unwrap();
    assert_close("smoothed mean", smoothed.state_means()[0], 1.5, 1e-14);
    assert_close("smoothed variance", smoothed.state_covs()[0], 0.5, 1e-14);
    // eta_hat = y - alpha_hat = 3/2, Var(eta | y) = 1/2.
    assert_close("eta mean", smoothed.observation_noise_means()[0], 1.5, 1e-14);
    assert_close("eta variance", smoothed.observation_noise_variances()[0], 0.5, 1e-14);
}

#[test]
fn quarterly_flow_over_three_iid_months_matches_hand_values_and_dense_conditioning() {
    // x1, x2, x3 iid N(0,1); one quarterly flow y = x1 + x2 + x3 = 6 with H = 0.
    // Cov(x, y) = 1, Var(y) = 3: E[x_i | y] = y/3 = 2, Var = 1 - 1/3 = 2/3,
    // Cov(x_i, x_j | y) = -1/3. E[eps_t | y] = E[x_{t+2} | y] = 2 for t = 0, 1; the last
    // disturbance drives the period after the sample and keeps its prior mean 0.
    // y ~ N(0, 3): log density = -0.5 (ln 2 pi + ln 3 + 36 / 3).
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let operator = AggregateOperator::from_windows(
        "x",
        RowKind::Flow,
        WindowSpec::new(3, 3, 0).unwrap(),
        3,
        EdgePolicy::RequireComplete,
    )
    .unwrap();
    let design =
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0], None, 3).unwrap();
    assert_eq!(design.n_accumulators(), 1);
    assert_eq!(design.n_lag_states(), 0);
    assert_eq!(design.augmented_dim(), 2);
    assert_eq!(design.row_period(0), 2);
    let obs = Observations::new(&design, vec![Some(6.0)]).unwrap();
    let out = smooth(&model, &design, &obs, &full_options(), &ctx()).unwrap();
    assert_all_close("means", out.state_means(), &[2.0, 2.0, 2.0], 1e-12);
    let third = 2.0 / 3.0;
    assert_all_close("variances", out.state_covs(), &[third, third, third], 1e-12);
    assert_all_close("lag-one covariances", out.lag_one_covs(), &[-1.0 / 3.0, -1.0 / 3.0], 1e-12);
    assert_all_close("shock means", out.shock_means(), &[2.0, 2.0, 0.0], 1e-12);
    assert_close("eta variance", out.observation_noise_variances()[0], 0.0, 1e-15);
    let expected = -0.5 * (std::f64::consts::TAU.ln() + 3.0_f64.ln() + 12.0);
    assert_close("loglik", out.log_likelihood(), expected, 1e-12);

    // The accumulator form agrees with joint-Gaussian conditioning computed independently.
    let dense = condition(&[0.0; 3], &identity(3), 3, &[1.0, 1.0, 1.0], 1, &[0.0], &[6.0]);
    assert_matches_dense("flow", &out, &dense, 1, 3);
}

#[test]
fn rolling_windows_use_lag_states_and_incomplete_rows_are_not_observations() {
    // Four iid states, rolling two-period sums over a clock of four periods. The fourth
    // window (periods 3 and 4) runs past the clock and is incomplete: it is not observed.
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let operator = AggregateOperator::from_windows(
        "x",
        RowKind::Flow,
        WindowSpec::new(2, 1, 0).unwrap(),
        4,
        EdgePolicy::AllowIncompleteTrailing,
    )
    .unwrap();
    assert_eq!(operator.n_rows(), 4);
    assert!(!operator.is_complete(3));
    let design =
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0; 4], None, 4).unwrap();
    assert_eq!(design.n_rows(), 3);
    assert_eq!(design.n_accumulators(), 0);
    assert_eq!(design.n_lag_states(), 1);
    assert_eq!((design.row_period(0), design.row_period(1), design.row_period(2)), (1, 2, 3));
    // A value for the incomplete operator row is refused; None is accepted.
    let with_value = [Some(1.0), Some(-0.5), Some(2.0), Some(9.0)];
    assert!(Observations::from_source_rows(&design, &with_value).is_err());
    let source = [Some(1.0), Some(-0.5), Some(2.0), None];
    let obs = Observations::from_source_rows(&design, &source).unwrap();
    let out = smooth(&model, &design, &obs, &full_options(), &ctx()).unwrap();
    let c = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let dense = condition(&[0.0; 4], &identity(4), 4, &c, 3, &[0.0; 3], &[1.0, -0.5, 2.0]);
    assert_matches_dense("rolling", &out, &dense, 1, 4);
}

#[test]
fn a_mean_row_and_a_stock_row_on_one_latent_process() {
    // x0, x1, x2 iid N(0,1). Mean row m = (x0 + x1 + x2) / 3 = 1 and stock row s = x2 = 2,
    // both with H = 0. Then x2 = 2 and x0 + x1 = 3 - 2 = 1, with x0, x1 iid:
    // each mean 1/2, variance 1/2, covariance -1/2; x2 has variance 0 and covariance 0.
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let third = 1.0 / 3.0;
    let operator = AggregateOperator::from_rows(
        3,
        vec![
            RowSpec::new("m", RowKind::Mean, vec![(0, third), (1, third), (2, third)]),
            RowSpec::new("s", RowKind::Stock, vec![(2, 1.0)]),
        ],
    )
    .unwrap();
    let design =
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0, 0.0], None, 3)
            .unwrap();
    assert_eq!(design.n_accumulators(), 1);
    let obs = Observations::new(&design, vec![Some(1.0), Some(2.0)]).unwrap();
    let out = smooth(&model, &design, &obs, &full_options(), &ctx()).unwrap();
    assert_all_close("means", out.state_means(), &[0.5, 0.5, 2.0], 1e-12);
    assert_all_close("variances", out.state_covs(), &[0.5, 0.5, 0.0], 1e-12);
    assert_all_close("lag-one", out.lag_one_covs(), &[-0.5, 0.0], 1e-12);
    assert_eq!(out.n_used(), 2);
    let c = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 1.0];
    let dense = condition(&[0.0; 3], &identity(3), 3, &c, 2, &[0.0, 0.0], &[1.0, 2.0]);
    assert_matches_dense("mean and stock", &out, &dense, 1, 3);
}

#[test]
fn every_observation_missing_returns_the_prior_moments() {
    // alpha_0 ~ N(2, 1), alpha_{t+1} = 0.5 alpha_t + eps, Q = 1:
    // mean_t = 2 * 0.5^t, variance_0 = 1, variance_{t+1} = 0.25 variance_t + 1.
    let model = scalar_model(0.5, 1.0, 2.0, 1.0);
    let design = direct_rows(&model, 5, 0.4);
    let obs = Observations::all_missing(&design);
    let out = smooth(&model, &design, &obs, &SmootherOptions::default(), &ctx()).unwrap();
    let mut variance = 1.0;
    for t in 0..5 {
        let power = i32::try_from(t).expect("the horizon fits in i32");
        assert_close("mean", out.state_means()[t], 2.0 * 0.5_f64.powi(power), 1e-14);
        assert_close("variance", out.state_covs()[t], variance, 1e-14);
        variance = 0.25 * variance + 1.0;
    }
    assert_all_close("shock means", out.shock_means(), &[0.0; 5], 1e-15);
    assert_all_close("shock variances", out.shock_covs(), &[1.0; 5], 1e-15);
    assert_eq!((out.n_used(), out.n_missing()), (0, 5));
    assert_close("loglik", out.log_likelihood(), 0.0, 0.0);
    let filtered = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();
    assert_all_close("predicted", filtered.predicted_means(), &[2.0, 1.0, 0.5, 0.25, 0.125], 1e-14);
    assert_all_close("filtered", filtered.filtered_means(), filtered.predicted_means(), 0.0);
}

#[test]
fn a_ragged_edge_equals_conditioning_on_exactly_the_available_scalars() {
    // Series 0 runs to period 4, series 1 to period 2. The reference conditions the stacked
    // joint Gaussian on exactly the eight available scalars; the two missing ones are not
    // padded, imputed or cut back.
    let case = ragged_case();
    let out = smooth(&case.model, &case.design, &case.obs, &full_options(), &ctx()).unwrap();
    assert_eq!((out.n_used(), out.n_zero_information(), out.n_missing()), (8, 0, 2));
    assert_matches_dense("ragged", &out, &case.dense, 2, RAGGED_HORIZON);
    let filtered =
        filter(&case.model, &case.design, &case.obs, &FilterOptions::default(), &ctx()).unwrap();
    assert_close("filter loglik", filtered.log_likelihood(), case.dense.loglik, 1e-9);
    assert_eq!(filtered.innovations().len(), 8);
}

#[test]
fn the_multivariate_kernel_with_one_state_matches_a_scalar_recursion_written_by_hand() {
    // alpha_{t+1} = phi alpha_t + eps (variance q), y_t = alpha_t + eta (variance h).
    let (phi, q, h, a0, p0) = (0.8, 0.5, 0.3, 1.0, 2.0);
    let ys = [0.5, 1.5, -0.4, 0.9];
    let model = scalar_model(phi, q, a0, p0);
    let design = direct_rows(&model, 4, h);
    let obs = Observations::new(&design, ys.iter().map(|y| Some(*y)).collect()).unwrap();
    let out = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();

    let (mut m, mut p) = (a0, p0);
    let mut loglik = 0.0;
    let (mut pm, mut pp, mut fm, mut fp) = (vec![], vec![], vec![], vec![]);
    for y in ys {
        let (f, v) = (p + h, y - m);
        loglik -= 0.5 * (std::f64::consts::TAU.ln() + f.ln() + v * v / f);
        let (mf, pf) = (m + p * v / f, p - p * p / f);
        pm.push(m);
        pp.push(p);
        fm.push(mf);
        fp.push(pf);
        (m, p) = (phi * mf, phi * phi * pf + q);
    }
    assert_all_close("predicted mean", out.predicted_means(), &pm, 1e-13);
    assert_all_close("predicted variance", out.predicted_covs(), &pp, 1e-13);
    assert_all_close("filtered mean", out.filtered_means(), &fm, 1e-13);
    assert_all_close("filtered variance", out.filtered_covs(), &fp, 1e-13);
    assert_close("loglik", out.log_likelihood(), loglik, 1e-12);

    // Rauch-Tung-Striebel by hand.
    let smoothed = smooth(&model, &design, &obs, &SmootherOptions::default(), &ctx()).unwrap();
    let (mut sm, mut sp) = (fm.clone(), fp.clone());
    for t in (0..3).rev() {
        let j = fp[t] * phi / pp[t + 1];
        sm[t] = fm[t] + j * (sm[t + 1] - pm[t + 1]);
        sp[t] = fp[t] + j * j * (sp[t + 1] - pp[t + 1]);
    }
    assert_all_close("smoothed mean", smoothed.state_means(), &sm, 1e-12);
    assert_all_close("smoothed variance", smoothed.state_covs(), &sp, 1e-12);
}

#[test]
fn the_log_likelihood_of_two_observations_is_the_bivariate_normal_density() {
    // alpha_0 ~ N(0,1), alpha_1 = 0.5 alpha_0 + eps (Q = 1), y_t = alpha_t + eta (H = 1).
    // Var y0 = 2, Var y1 = 0.25 + 1 + 1 = 2.25, Cov(y0, y1) = 0.5, det = 4.5 - 0.25 = 4.25.
    // Quadratic form y' S^-1 y = (2.25 y0^2 - 2 (0.5) y0 y1 + 2 y1^2) / 4.25.
    let model = scalar_model(0.5, 1.0, 0.0, 1.0);
    let design = direct_rows(&model, 2, 1.0);
    let (y0, y1) = (1.0, -0.5);
    let obs = Observations::new(&design, vec![Some(y0), Some(y1)]).unwrap();
    let out = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();
    let quad = (2.25 * y0 * y0 - 2.0 * 0.5 * y0 * y1 + 2.0 * y1 * y1) / 4.25;
    let expected = -std::f64::consts::TAU.ln() - 0.5 * 4.25_f64.ln() - 0.5 * quad;
    assert_close("loglik", out.log_likelihood(), expected, 1e-13);
    assert_eq!(out.n_used(), 2);
}

#[test]
fn the_smoothed_mean_disturbances_replay_to_the_smoothed_states() {
    let case = ragged_case();
    let out =
        smooth(&case.model, &case.design, &case.obs, &SmootherOptions::default(), &ctx()).unwrap();
    let set = out.disturbance_set();
    let replayed = replay(&case.model, &case.design, &set, &Overlay::new(), &ctx()).unwrap();
    assert_all_close("replayed states", replayed.states(), out.state_means(), 1e-10);
    for (j, value) in case.obs.values().iter().enumerate() {
        if let Some(y) = value {
            assert_close(&format!("row {j}"), replayed.observations()[j], *y, 1e-10);
        }
    }
}

#[test]
fn a_checkpointed_smoother_equals_the_full_storage_smoother() {
    let case = ragged_case();
    let full = smooth(&case.model, &case.design, &case.obs, &full_options(), &ctx()).unwrap();
    assert_eq!(full.checkpoint_interval(), 1);
    for interval in [2, 3, 7] {
        let options = full_options().with_checkpoint_interval(interval);
        let thin = smooth(&case.model, &case.design, &case.obs, &options, &ctx()).unwrap();
        assert_eq!(thin.checkpoint_interval(), interval);
        assert_all_close("means", thin.state_means(), full.state_means(), 1e-12);
        assert_all_close("covs", thin.state_covs(), full.state_covs(), 1e-12);
        assert_all_close("lag one", thin.lag_one_covs(), full.lag_one_covs(), 1e-12);
        assert_all_close("shocks", thin.shock_means(), full.shock_means(), 1e-12);
        assert_all_close(
            "eta",
            thin.observation_noise_means(),
            full.observation_noise_means(),
            1e-12,
        );
    }
    let zero = SmootherOptions::default().with_checkpoint_interval(0);
    assert!(smooth(&case.model, &case.design, &case.obs, &zero, &ctx()).is_err());
}

#[test]
fn every_posterior_draw_reproduces_the_observed_values() {
    // Replay of a draw with an empty overlay returns y at every observed row. Tolerance:
    // 1e4 * T * eps * scale, with scale = 1 + max |y| + max |state| of the draw.
    let case = ragged_case();
    let draws = simulation_smoother(
        &case.model,
        &case.design,
        &case.obs,
        &FilterOptions::default(),
        20,
        11,
        &ctx(),
    )
    .unwrap();
    assert_eq!(draws.len(), 20);
    for draw in &draws {
        let path = replay(&case.model, &case.design, draw, &Overlay::new(), &ctx()).unwrap();
        let max_state = path.states().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let tolerance = 1e4 * RAGGED_HORIZON as f64 * f64::EPSILON * (2.0 + max_state);
        for (j, value) in case.obs.values().iter().enumerate() {
            if let Some(y) = value {
                assert_close(&format!("row {j}"), path.observations()[j], *y, tolerance);
            }
        }
    }
    // Draws differ from the smoothed mean (they are draws, not copies of it).
    let mean = smooth(&case.model, &case.design, &case.obs, &SmootherOptions::default(), &ctx())
        .unwrap()
        .disturbance_set();
    assert_ne!(draws[0].state_shocks(), mean.state_shocks());
}

#[test]
fn draws_are_seeded_and_draw_i_does_not_depend_on_the_number_requested() {
    let case = ragged_case();
    let run = |count: usize, seed: u64| {
        simulation_smoother(
            &case.model,
            &case.design,
            &case.obs,
            &FilterOptions::default(),
            count,
            seed,
            &ctx(),
        )
        .unwrap()
    };
    let three = run(3, 5);
    let five = run(5, 5);
    assert_eq!(three[..], five[..3]);
    assert_eq!(run(3, 5), three);
    assert_ne!(run(3, 6), three);
    assert_ne!(five[0], five[1]);
}

#[test]
fn posterior_draws_of_the_flow_case_have_the_posterior_moments_and_hit_the_constraint() {
    // Posterior of the three months given the quarterly sum 6: mean 2, variance 2/3,
    // covariance -1/3. 2000 draws: the standard error of a mean is 0.018 and of a variance
    // about 0.021, so the tolerances below are more than five standard errors.
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let operator = AggregateOperator::from_windows(
        "x",
        RowKind::Flow,
        WindowSpec::new(3, 3, 0).unwrap(),
        3,
        EdgePolicy::RequireComplete,
    )
    .unwrap();
    let design =
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0], None, 3).unwrap();
    let obs = Observations::new(&design, vec![Some(6.0)]).unwrap();
    let count = 2000;
    let draws =
        simulation_smoother(&model, &design, &obs, &FilterOptions::default(), count, 3, &ctx())
            .unwrap();
    let mut sums = [0.0; 3];
    let mut squares = [[0.0; 3]; 3];
    for draw in &draws {
        let path = replay(&model, &design, draw, &Overlay::new(), &ctx()).unwrap();
        let x = path.states();
        assert_close("the quarterly sum", x[0] + x[1] + x[2], 6.0, 1e-9);
        assert_close("the observation row", path.observations()[0], 6.0, 1e-9);
        for i in 0..3 {
            sums[i] += x[i];
            for j in 0..3 {
                squares[i][j] += x[i] * x[j];
            }
        }
    }
    let n = count as f64;
    for i in 0..3 {
        assert_close("sample mean", sums[i] / n, 2.0, 0.1);
        for j in 0..3 {
            let covariance = squares[i][j] / n - (sums[i] / n) * (sums[j] / n);
            let expected = if i == j { 2.0 / 3.0 } else { -1.0 / 3.0 };
            assert_close("sample covariance", covariance, expected, 0.12);
        }
    }
}

#[test]
fn overlays_change_only_what_they_should() {
    // alpha_{t+1} = 0.5 alpha_t + eps_t, y_t = alpha_t + 0 (eta = 0).
    // initial 1, eps = (0.5, -1, 2): alpha = (1, 0.5 + 0.5, 0.5 - 1) = (1, 1, -0.5).
    let model = scalar_model(0.5, 1.0, 0.0, 1.0);
    let design = direct_rows(&model, 3, 0.1);
    let set = DisturbanceSet::new(&model, &design, vec![1.0], vec![0.5, -1.0, 2.0], vec![0.0; 3])
        .unwrap();
    let run = |overlay: Overlay| replay(&model, &design, &set, &overlay, &ctx()).unwrap();
    assert_all_close("baseline", run(Overlay::new()).states(), &[1.0, 1.0, -0.5], 1e-15);
    // Fix alpha_1 = 10: alpha_2 = 0.5 * 10 + eps_1 = 5 - 1 = 4; period 0 is untouched.
    let fixed = run(Overlay::new().with_fixed_state(0, vec![1], 10.0));
    assert_all_close("fixed", fixed.states(), &[1.0, 10.0, 4.0], 1e-15);
    assert_all_close("fixed observations", fixed.observations(), &[1.0, 10.0, 4.0], 1e-15);
    // Shift alpha_1 by +1: alpha_1 = 2, alpha_2 = 1 - 1 = 0.
    let shifted = run(Overlay::new().with_state_shift(0, vec![1], 1.0));
    assert_all_close("shifted", shifted.states(), &[1.0, 2.0, 0.0], 1e-15);
    // Input shift of +3 at period 0: alpha_1 = 0.5 + 0.5 + 3 = 4, alpha_2 = 2 - 1 = 1.
    let input = run(Overlay::new().with_input_shift(0, vec![0], 3.0));
    assert_all_close("input shift", input.states(), &[1.0, 4.0, 1.0], 1e-15);
    // Replacing the offset of row 0 by 7 moves only that observation: 1 + 7.
    let offset = run(Overlay::new().with_offset(0, 7.0));
    assert_all_close("offset states", offset.states(), &[1.0, 1.0, -0.5], 1e-15);
    assert_all_close("offset observations", offset.observations(), &[8.0, 1.0, -0.5], 1e-15);
    // Fixing the initial state: alpha = (2, 1 + 0.5, 0.75 - 1).
    let initial = run(Overlay::new().with_fixed_state(0, vec![0], 2.0));
    assert_all_close("initial", initial.states(), &[2.0, 1.5, -0.25], 1e-15);
    // An overlay outside the model is refused, naming the entry.
    for bad in [
        Overlay::new().with_fixed_state(1, vec![0], 0.0),
        Overlay::new().with_state_shift(0, vec![3], 0.0),
        Overlay::new().with_offset(3, 0.0),
    ] {
        assert!(matches!(
            replay(&model, &design, &set, &bad, &ctx()),
            Err(ModelError::Shape { .. })
        ));
    }
}

#[test]
fn fixing_a_coordinate_reaches_only_the_coordinates_that_depend_on_it() {
    // T = [[0.5, 0], [0.3, 0.4]], R = I. initial (1, 2), eps = (0.5, 0.1), (-1, 0.2), (0, 0).
    // Baseline: alpha_1 = (0.5 + 0.5, 0.3 + 0.8 + 0.1) = (1, 1.2).
    // Fix coordinate 0 at period 1 to 10: alpha_1 = (10, 1.2) (coordinate 1 of the same
    // period keeps its own equation); alpha_2 = (0.5 * 10 - 1, 0.3 * 10 + 0.4 * 1.2 + 0.2)
    // = (4, 3.68), against the baseline (-0.5, 0.3 + 0.48 + 0.2) = (-0.5, 0.98).
    let model = StateSpaceModel::new(
        2,
        2,
        vec![0.5, 0.0, 0.3, 0.4],
        identity(2),
        identity(2),
        vec![0.0; 2],
        identity(2),
    )
    .unwrap();
    let specs = (0..3)
        .map(|t| ObservationRowSpec::new(format!("o{t}"), t, vec![0.0, 1.0], 0.0, 0.0))
        .collect();
    let design = ObservationDesign::from_rows(&model, 3, specs).unwrap();
    let set = DisturbanceSet::new(
        &model,
        &design,
        vec![1.0, 2.0],
        vec![0.5, 0.1, -1.0, 0.2, 0.0, 0.0],
        vec![0.0; 3],
    )
    .unwrap();
    let base = replay(&model, &design, &set, &Overlay::new(), &ctx()).unwrap();
    assert_all_close("baseline", base.states(), &[1.0, 2.0, 1.0, 1.2, -0.5, 0.98], 1e-14);
    let fixed =
        replay(&model, &design, &set, &Overlay::new().with_fixed_state(0, vec![1], 10.0), &ctx())
            .unwrap();
    assert_all_close("fixed", fixed.states(), &[1.0, 2.0, 10.0, 1.2, 4.0, 3.68], 1e-14);
    assert_all_close("fixed observations", fixed.observations(), &[2.0, 1.2, 3.68], 1e-14);
}

#[test]
fn zero_observation_variance_and_a_singular_state_covariance_do_not_fail() {
    // alpha_{t+1} = (0.9 a0_t, 0.1 a0_t + 0.5 a1_t) + (eps0, 0): Q = diag(1, 0), H = 0.
    // Both coordinates are observed exactly. After period 0 the state is known, and
    // coordinate 1 of every later period is a deterministic function of the previous
    // state, so its prediction variance is zero: three scalars (periods 1 to 3) carry no
    // information and are skipped and counted; coordinate 0 of those periods is used.
    // Data: coordinate 1 follows 0.1 y0_{t-1} + 0.5 y1_{t-1}: 2, 1.1, 0.6, 0.32.
    let model = StateSpaceModel::new(
        2,
        2,
        vec![0.9, 0.0, 0.1, 0.5],
        identity(2),
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0; 2],
        identity(2),
    )
    .unwrap();
    let mut specs = Vec::new();
    for t in 0..4 {
        specs.push(ObservationRowSpec::new(format!("a{t}"), t, vec![1.0, 0.0], 0.0, 0.0));
        specs.push(ObservationRowSpec::new(format!("b{t}"), t, vec![0.0, 1.0], 0.0, 0.0));
    }
    let design = ObservationDesign::from_rows(&model, 4, specs).unwrap();
    let a = [1.0, 0.5, 0.2, 0.4];
    let b = [2.0, 1.1, 0.6, 0.32];
    let values = (0..4).flat_map(|t| [Some(a[t]), Some(b[t])]).collect();
    let obs = Observations::new(&design, values).unwrap();
    let filtered = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();
    assert_eq!((filtered.n_used(), filtered.n_zero_information()), (5, 3));
    let skipped: Vec<(usize, usize)> =
        filtered.innovations().iter().filter(|i| !i.used).map(|i| (i.row, i.period)).collect();
    assert_eq!(skipped, vec![(3, 1), (5, 2), (7, 3)]);
    let out = smooth(&model, &design, &obs, &full_options(), &ctx()).unwrap();
    assert!(out.state_means().iter().chain(out.state_covs()).all(|v| v.is_finite()));
    for t in 0..4 {
        assert_close("coordinate 0", out.state_means()[t * 2], a[t], 1e-9);
        assert_close("coordinate 1", out.state_means()[t * 2 + 1], b[t], 1e-9);
        assert_close("variance 0", out.state_covs()[t * 4], 0.0, 1e-9);
    }
}

#[test]
fn a_repeated_scalar_in_one_period_is_counted_as_zero_information() {
    // The same state observed twice in one period with H = 0: after the first scalar the
    // second has prediction variance zero.
    let model = iid_model();
    let specs = vec![
        ObservationRowSpec::new("first", 0, vec![1.0], 0.0, 0.0),
        ObservationRowSpec::new("second", 0, vec![1.0], 0.0, 0.0),
    ];
    let design = ObservationDesign::from_rows(&model, 1, specs).unwrap();
    let obs = Observations::new(&design, vec![Some(0.7), Some(0.7)]).unwrap();
    let out = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();
    assert_eq!((out.n_used(), out.n_zero_information(), out.n_inconsistent()), (1, 1, 0));
    assert!(out.inconsistent_scalars().is_empty());
    assert!(out.innovations().iter().all(|i| i.consistent));
    assert_close("filtered mean", out.filtered_means()[0], 0.7, 1e-15);
    // y ~ N(0, 1): the skipped scalar adds nothing to the likelihood.
    let expected = -0.5 * (std::f64::consts::TAU.ln() + 0.49);
    assert_close("loglik", out.log_likelihood(), expected, 1e-14);
}

fn duplicated_observation(second: f64) -> (StateSpaceModel, ObservationDesign, Observations) {
    let model = iid_model();
    let specs = vec![
        ObservationRowSpec::new("first", 0, vec![1.0], 0.0, 0.0),
        ObservationRowSpec::new("second", 0, vec![1.0], 0.0, 0.0),
    ];
    let design = ObservationDesign::from_rows(&model, 1, specs).unwrap();
    let obs = Observations::new(&design, vec![Some(0.7), Some(second)]).unwrap();
    (model, design, obs)
}

#[test]
fn a_duplicated_exact_observation_is_consistent_and_reproduced_by_replay_and_draws() {
    let (model, design, obs) = duplicated_observation(0.7);
    let out = smooth(&model, &design, &obs, &full_options(), &ctx()).unwrap();
    assert_eq!((out.n_used(), out.n_zero_information(), out.n_inconsistent()), (1, 1, 0));
    assert!(out.inconsistent_scalars().is_empty());
    let path = replay(&model, &design, &out.disturbance_set(), &Overlay::new(), &ctx()).unwrap();
    assert_all_close("smoothed replay", path.observations(), &[0.7, 0.7], 1e-12);
    let draws =
        simulation_smoother(&model, &design, &obs, &FilterOptions::default(), 10, 3, &ctx())
            .unwrap();
    for draw in &draws {
        let path = replay(&model, &design, draw, &Overlay::new(), &ctx()).unwrap();
        assert_all_close("draw replay", path.observations(), &[0.7, 0.7], 1e-12);
    }
}

#[test]
fn a_duplicated_observation_with_another_value_is_reported_inconsistent_with_its_residual() {
    // After the first scalar (0.7, H = 0) the state is 0.7 with variance 0; the second scalar
    // (0.9) is determined to be 0.7, residual 0.2, far above sqrt(1e-12) * 0.9.
    let (model, design, obs) = duplicated_observation(0.9);
    let filtered = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();
    assert_eq!(
        (filtered.n_used(), filtered.n_zero_information(), filtered.n_inconsistent()),
        (1, 0, 1)
    );
    let conflict = filtered.inconsistent_scalars()[0];
    assert_eq!((conflict.row, conflict.period), (1, 0));
    assert_close("residual", conflict.residual, 0.2, 1e-14);
    assert!(!filtered.innovations()[1].consistent);
    let out = smooth(&model, &design, &obs, &full_options(), &ctx()).unwrap();
    assert_eq!((out.n_zero_information(), out.n_inconsistent()), (0, 1));
    assert_eq!(out.inconsistent_scalars(), filtered.inconsistent_scalars());
    let path = replay(&model, &design, &out.disturbance_set(), &Overlay::new(), &ctx()).unwrap();
    assert_all_close("smoothed replay", path.observations(), &[0.7, 0.7], 1e-12);
}

#[test]
fn a_deterministic_state_input_and_an_offset_enter_the_filter_and_the_replay() {
    // T = 0, c_0 = 2: alpha_1 = 2 + eps, prior N(2, 1). y_1 = alpha_1 + 0.5 + eta, H = 1:
    // prior of y_1 is N(2.5, 2); y_1 = 3.5 gives v = 1, gain 1/2, filtered mean 2.5 and
    // variance 1/2.
    let model = iid_model().with_state_input(vec![vec![2.0]]).unwrap();
    let design = ObservationDesign::from_rows(
        &model,
        2,
        vec![ObservationRowSpec::new("y", 1, vec![1.0], 0.5, 1.0)],
    )
    .unwrap();
    let obs = Observations::new(&design, vec![Some(3.5)]).unwrap();
    let out = filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).unwrap();
    assert_close("predicted", out.predicted_means()[1], 2.0, 1e-15);
    assert_close("filtered", out.filtered_means()[1], 2.5, 1e-14);
    assert_close("filtered variance", out.filtered_covs()[1], 0.5, 1e-14);
    let smoothed = smooth(&model, &design, &obs, &SmootherOptions::default(), &ctx()).unwrap();
    assert_close("smoothed", smoothed.state_means()[1], 2.5, 1e-14);
    let path =
        replay(&model, &design, &smoothed.disturbance_set(), &Overlay::new(), &ctx()).unwrap();
    assert_all_close("replay", path.states(), smoothed.state_means(), 1e-13);
    assert_close("replayed observation", path.observations()[0], 3.5, 1e-13);
}

#[test]
fn a_nowcast_window_past_the_last_observation_has_the_predictive_law_of_its_sum() {
    // x0, x1, x2 iid N(0,1) with x0 = 1 and x1 = 2 observed exactly and the quarterly flow
    // q = x0 + x1 + x2 not yet observed. q has mean 1 + 2 + 0 = 3 and variance Var(x2) = 1.
    // Second functional x2: mean 0, variance 1, covariance with q 1. Third, x0 + x1: the
    // constant 3 with variance 0 and covariance 0.
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let operator = AggregateOperator::from_rows(
        3,
        vec![
            RowSpec::new("x0", RowKind::Stock, vec![(0, 1.0)]),
            RowSpec::new("x1", RowKind::Stock, vec![(1, 1.0)]),
            RowSpec::new("q", RowKind::Flow, vec![(0, 1.0), (1, 1.0), (2, 1.0)]),
        ],
    )
    .unwrap();
    let design =
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0; 3], None, 3).unwrap();
    let obs = Observations::new(&design, vec![Some(1.0), Some(2.0), None]).unwrap();
    let targets = AggregateOperator::from_rows(
        3,
        vec![
            RowSpec::new("q", RowKind::Flow, vec![(0, 1.0), (1, 1.0), (2, 1.0)]),
            RowSpec::new("x2", RowKind::Stock, vec![(2, 1.0)]),
            RowSpec::new("head", RowKind::Flow, vec![(0, 1.0), (1, 1.0)]),
        ],
    )
    .unwrap();
    let scope = scope(1);
    let law = predictive_law(
        &model,
        &design,
        &obs,
        &loading,
        &targets,
        &scope,
        &FilterOptions::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(law.names(), ["q", "x2", "head"]);
    assert_all_close("mean", law.mean(), &[3.0, 0.0, 3.0], 1e-12);
    let expected = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    assert_all_close("covariance", law.covariance(), &expected, 1e-12);
    // The law is Gaussian on the declared model law: it declares the distribution of every
    // functional, and the CDF of x2 (N(0, 1)) at its mean is one half.
    let result = law.law();
    match &result {
        ResultLaw::Gaussian(gaussian) => {
            assert_eq!(gaussian.basis(), NormalityBasis::DeclaredModelLaw);
        }
        other => panic!("expected a Gaussian law, got {other:?}"),
    }
    assert!(result.declares(Operation::Cdf));
    // The functional is over the law's own coordinates (q, x2, head): the second one.
    let x2 = antecedent_stats::result_law::LinearFunctional::coordinate(3, 1).unwrap();
    assert_close("cdf of x2 at 0", result.cdf(&x2, 0.0).unwrap(), 0.5, 1e-14);

    let draws = law.draws(200, 9, &ctx()).unwrap();
    assert_eq!((draws.len(), draws.dimension()), (200, 3));
    for draw in draws.values().chunks(3) {
        assert_close("head is determined", draw[2], 3.0, 1e-9);
        assert_close("q = head + x2", draw[0], draw[2] + draw[1], 1e-9);
    }
    let prefix = law.draws(2, 9, &ctx()).unwrap();
    assert_eq!(prefix.values()[..], draws.values()[..6]);
    // Draws of one law under one seed are rows of one realization: the key is a draw index
    // and the prefix shares it; another seed does not.
    assert!(matches!(draws.alignment(), AlignmentKey::DrawIndex { .. }));
    assert_eq!(prefix.alignment(), draws.alignment());
    assert_ne!(law.draws(2, 10, &ctx()).unwrap().alignment(), draws.alignment());
    // Draws of a law are a sample; no distribution is declared of them.
    let published = ResultLaw::Draws(draws);
    assert!(published.declares(Operation::Sample) && !published.declares(Operation::Cdf));

    let incomplete = AggregateOperator::from_windows(
        "z",
        RowKind::Flow,
        WindowSpec::new(2, 1, 0).unwrap(),
        3,
        EdgePolicy::AllowIncompleteTrailing,
    )
    .unwrap();
    let refused = predictive_law(
        &model,
        &design,
        &obs,
        &loading,
        &incomplete,
        &scope,
        &FilterOptions::default(),
        &ctx(),
    );
    assert!(matches!(refused, Err(ModelError::Shape { .. })));
    // An operator over another clock is refused.
    let short =
        AggregateOperator::from_rows(2, vec![RowSpec::new("s", RowKind::Stock, vec![(0, 1.0)])])
            .unwrap();
    let refused = predictive_law(
        &model,
        &design,
        &obs,
        &loading,
        &short,
        &scope,
        &FilterOptions::default(),
        &ctx(),
    );
    assert!(matches!(refused, Err(ModelError::Shape { .. })));
}

fn scope(seed: u8) -> PredictiveScope {
    let d = |b: u8| SemanticDigest::from_bytes([b; 32]);
    PredictiveScope::from_coordinates(
        &antecedent_stats::result_law::QuantityCoordinates {
            population: d(seed),
            regime: antecedent_stats::result_law::Regime::observed().labelled(d(2)),
            horizon: d(0),
            functional: d(0),
            units: d(3),
        },
        d(5),
        vec![d(6)],
    )
}

#[test]
fn the_predictive_declaration_follows_the_model_the_design_the_data_and_the_scope() {
    // x0, x1, x2 independent with x0 ~ N(0, 1), x1 and x2 ~ N(0, variance); x0 and x1
    // observed and q = x0 + x1 + x2.
    let build = |observed: [Option<f64>; 3], variance: f64, q_loading: f64, seed: u8| {
        let model =
            StateSpaceModel::new(1, 1, vec![0.0], vec![1.0], vec![variance], vec![0.0], vec![1.0])
                .unwrap();
        let loading = LatentLoading::selection(1, &[0]).unwrap();
        let operator = AggregateOperator::from_rows(
            3,
            vec![
                RowSpec::new("x0", RowKind::Stock, vec![(0, 1.0)]),
                RowSpec::new("x1", RowKind::Stock, vec![(1, 1.0)]),
                RowSpec::new("q", RowKind::Flow, vec![(0, 1.0), (1, 1.0), (2, 1.0)]),
            ],
        )
        .unwrap();
        let design =
            ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0; 3], None, 3)
                .unwrap();
        let obs = Observations::new(&design, observed.to_vec()).unwrap();
        let targets = AggregateOperator::from_rows(
            3,
            vec![RowSpec::new("q", RowKind::Weighted, vec![(0, q_loading), (1, 1.0), (2, 1.0)])],
        )
        .unwrap();
        predictive_law(
            &model,
            &design,
            &obs,
            &loading,
            &targets,
            &scope(seed),
            &FilterOptions::default(),
            &ctx(),
        )
        .unwrap()
    };
    let observed = [Some(1.0), Some(2.0), None];
    let reference = build(observed, 1.0, 1.0, 1);
    let again = build(observed, 1.0, 1.0, 1);
    assert_eq!(reference.law_identity(), again.law_identity());
    assert_eq!(reference.declaration(), again.declaration());
    // Other data, another model, another functional and another scope each give another law.
    for other in [
        build([Some(1.5), Some(2.0), None], 1.0, 1.0, 1),
        build(observed, 2.0, 1.0, 1),
        build(observed, 1.0, 2.0, 1),
        build(observed, 1.0, 1.0, 2),
    ] {
        assert_ne!(reference.law_identity(), other.law_identity());
    }
    // The model, the design and the data are each their own identity.
    let model_a =
        StateSpaceModel::new(1, 1, vec![0.0], vec![1.0], vec![1.0], vec![0.0], vec![1.0]).unwrap();
    let model_b =
        StateSpaceModel::new(1, 1, vec![0.5], vec![1.0], vec![1.0], vec![0.0], vec![1.0]).unwrap();
    assert_ne!(model_a.identity(), model_b.identity());
    assert_eq!(model_a.identity(), model_a.clone().identity());
    let design = direct_rows(&model_a, 2, 1.0);
    assert_ne!(design.identity(), direct_rows(&model_a, 3, 1.0).identity());
    assert_ne!(
        Observations::new(&design, vec![Some(1.0), None]).unwrap().identity(),
        Observations::new(&design, vec![None, Some(1.0)]).unwrap().identity()
    );
}

#[test]
fn validation_refusals_fire() {
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let operator = AggregateOperator::from_windows(
        "x",
        RowKind::Flow,
        WindowSpec::new(3, 3, 0).unwrap(),
        3,
        EdgePolicy::RequireComplete,
    )
    .unwrap();
    // An operator over a different clock than the horizon.
    assert!(matches!(
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0], None, 4),
        Err(ModelError::Shape { .. })
    ));
    // Negative and non-finite variances; wrong variance count.
    assert!(
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[-1.0], None, 3).is_err()
    );
    assert!(
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[f64::NAN], None, 3)
            .is_err()
    );
    assert!(ObservationDesign::from_aggregate(&model, &loading, &operator, &[], None, 3).is_err());
    // Loading with the wrong number of states.
    let wide = LatentLoading::selection(2, &[1]).unwrap();
    assert!(ObservationDesign::from_aggregate(&model, &wide, &operator, &[0.0], None, 3).is_err());
    // Explicit rows: period outside the sample, wrong loading length.
    let late = vec![ObservationRowSpec::new("late", 3, vec![1.0], 0.0, 1.0)];
    assert!(ObservationDesign::from_rows(&model, 3, late).is_err());
    let wrong = vec![ObservationRowSpec::new("wrong", 0, vec![1.0, 0.0], 0.0, 1.0)];
    assert!(ObservationDesign::from_rows(&model, 3, wrong).is_err());
    // Data: wrong length, non-finite value.
    let design = direct_rows(&model, 2, 1.0);
    assert!(Observations::new(&design, vec![Some(1.0)]).is_err());
    assert!(Observations::new(&design, vec![Some(f64::NAN), None]).is_err());
    // A design for another model.
    let other = StateSpaceModel::new(
        2,
        1,
        identity(2),
        vec![1.0, 0.0],
        vec![1.0],
        vec![0.0; 2],
        identity(2),
    )
    .unwrap();
    let obs = Observations::all_missing(&design);
    assert!(matches!(
        filter(&other, &design, &obs, &FilterOptions::default(), &ctx()),
        Err(ModelError::Shape { .. })
    ));
    // A disturbance set of the wrong size.
    assert!(
        DisturbanceSet::new(&model, &design, vec![0.0, 0.0], vec![0.0; 2], vec![0.0; 2]).is_err()
    );
    assert!(DisturbanceSet::new(&model, &design, vec![0.0], vec![0.0; 3], vec![0.0; 2]).is_err());
    // A negative tolerance.
    let bad = FilterOptions::default().with_tolerance(-1.0);
    assert!(filter(&model, &design, &obs, &bad, &ctx()).is_err());
}

#[test]
fn cancellation_stops_the_filter_in_its_period_loop() {
    let model = scalar_model(0.9, 1.0, 0.0, 1.0);
    let design = direct_rows(&model, 60, 1.0);
    let obs = Observations::new(&design, vec![Some(0.1); 60]).unwrap();
    let mut cancelling = ExecutionContext::for_tests(1);
    cancelling.cancellation = CancellationToken::cancel_after_checks(5);
    assert_eq!(
        filter(&model, &design, &obs, &FilterOptions::default(), &cancelling).unwrap_err(),
        ModelError::Cancelled
    );
    let mut cancelling = ExecutionContext::for_tests(1);
    cancelling.cancellation = CancellationToken::cancel_after_checks(5);
    assert_eq!(
        smooth(&model, &design, &obs, &SmootherOptions::default(), &cancelling).unwrap_err(),
        ModelError::Cancelled
    );
    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    assert_eq!(
        filter(&model, &design, &obs, &FilterOptions::default(), &cancelled).unwrap_err(),
        ModelError::Cancelled
    );
    assert!(filter(&model, &design, &obs, &FilterOptions::default(), &ctx()).is_ok());
}

#[test]
fn a_small_work_or_memory_limit_refuses_before_allocating() {
    let model = scalar_model(0.9, 1.0, 0.0, 1.0);
    let design = direct_rows(&model, 50, 1.0);
    let obs = Observations::new(&design, vec![Some(0.1); 50]).unwrap();
    let tight_work = ExecutionContext::for_tests(1).with_composition_work_limit(10);
    assert!(matches!(
        filter(&model, &design, &obs, &FilterOptions::default(), &tight_work),
        Err(ModelError::WorkLimit { .. })
    ));
    assert!(matches!(
        simulation_smoother(&model, &design, &obs, &FilterOptions::default(), 5, 1, &tight_work),
        Err(ModelError::WorkLimit { .. })
    ));
    let tight_memory = ExecutionContext::for_tests(1).with_memory_limit(Some(100));
    assert!(matches!(
        smooth(&model, &design, &obs, &SmootherOptions::default(), &tight_memory),
        Err(ModelError::ResourceLimit { .. })
    ));
    assert!(matches!(
        filter(&model, &design, &obs, &FilterOptions::default(), &tight_memory),
        Err(ModelError::ResourceLimit { .. })
    ));
}

#[test]
fn a_declared_covariance_that_is_not_semidefinite_is_a_typed_error_naming_it() {
    let not_semidefinite =
        |name: &str, defect: &str| ModelError::CovarianceNotPositiveSemidefinite {
            name: name.to_owned(),
            defect: defect.to_owned(),
        };
    // A negative variance.
    assert_eq!(
        StateSpaceModel::new(1, 1, vec![0.0], vec![1.0], vec![-1.0], vec![0.0], vec![1.0])
            .unwrap_err(),
        not_semidefinite("state covariance Q", "diagonal entry 0 is negative")
    );
    // An asymmetric initial covariance: entries (1, 0) = 0 and (0, 1) = 0.5 differ.
    assert_eq!(
        StateSpaceModel::new(
            2,
            1,
            vec![0.0; 4],
            vec![1.0, 0.0],
            vec![1.0],
            vec![0.0; 2],
            vec![1.0, 0.5, 0.0, 1.0]
        )
        .unwrap_err(),
        not_semidefinite("initial covariance P0", "entries (1, 0) and (0, 1) differ")
    );
    // [[1, 2], [2, 1]] has the eigenvalue -1.
    assert_eq!(
        StateSpaceModel::new(
            2,
            1,
            vec![0.0; 4],
            vec![1.0, 0.0],
            vec![1.0],
            vec![0.0; 2],
            vec![1.0, 2.0, 2.0, 1.0]
        )
        .unwrap_err(),
        not_semidefinite("initial covariance P0", "not positive semidefinite")
    );
    // A matrix of the wrong size stays a shape error.
    assert!(matches!(
        StateSpaceModel::new(1, 1, vec![0.0], vec![1.0], vec![1.0, 1.0], vec![0.0], vec![1.0]),
        Err(ModelError::Shape { .. })
    ));
}

/// Rows `a` and `b` observe the same latent value at the only period, both without noise, so
/// the second is determined by the first.
fn doubly_observed(
    second: f64,
) -> (StateSpaceModel, ObservationDesign, Observations, LatentLoading, AggregateOperator) {
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let operator = AggregateOperator::from_rows(
        1,
        vec![
            RowSpec::new("a", RowKind::Stock, vec![(0, 1.0)]),
            RowSpec::new("b", RowKind::Stock, vec![(0, 1.0)]),
        ],
    )
    .unwrap();
    let design =
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[0.0, 0.0], None, 1)
            .unwrap();
    let obs = Observations::new(&design, vec![Some(0.7), Some(second)]).unwrap();
    let targets =
        AggregateOperator::from_rows(1, vec![RowSpec::new("t", RowKind::Stock, vec![(0, 1.0)])])
            .unwrap();
    (model, design, obs, loading, targets)
}

#[test]
#[allow(clippy::float_cmp, reason = "the predictive law and the filter share one forward pass")]
fn the_predictive_law_reports_what_its_forward_pass_met_in_the_data() {
    // Row a observes 0.7 exactly, so row b is determined: 0.9 contradicts it by 0.2 and 0.7
    // agrees with it. The counts are those of the filter on the same inputs.
    for (second, expected) in [(0.9, (1, 0, 1)), (0.7, (1, 1, 0))] {
        let (model, design, obs, loading, targets) = doubly_observed(second);
        let options = FilterOptions::default();
        let law =
            predictive_law(&model, &design, &obs, &loading, &targets, &scope(1), &options, &ctx())
                .unwrap();
        assert_eq!((law.n_used(), law.n_zero_information(), law.n_inconsistent()), expected);
        assert_eq!(law.n_missing(), 0);
        let filtered = filter(&model, &design, &obs, &options, &ctx()).unwrap();
        assert_eq!(law.inconsistent_scalars(), filtered.inconsistent_scalars());
        assert_eq!(law.filtered_means(), filtered.filtered_means());
        assert_eq!(law.log_likelihood(), filtered.log_likelihood());
        assert_close("filtered mean", law.filtered_means()[0], 0.7, 1e-15);
        // y ~ N(0, 1) for the first scalar; the second adds nothing to the likelihood.
        let loglik = -0.5 * (std::f64::consts::TAU.ln() + 0.49);
        assert_close("loglik", law.log_likelihood(), loglik, 1e-14);
        if second > 0.8 {
            let conflict = law.inconsistent_scalars()[0];
            assert_eq!((conflict.row, conflict.period), (1, 0));
            assert_close("residual", conflict.residual, 0.2, 1e-14);
        }
        // Without moments no filtered means are kept; the counts do not change.
        let bare = predictive_law(
            &model,
            &design,
            &obs,
            &loading,
            &targets,
            &scope(1),
            &options.with_moments(false),
            &ctx(),
        )
        .unwrap();
        assert!(bare.filtered_means().is_empty());
        assert_eq!(bare.n_inconsistent(), law.n_inconsistent());
        assert_eq!(bare.law_identity(), law.law_identity());
    }
}

#[test]
fn the_system_quotes_its_storage_before_allocating() {
    // One state and one disturbance: T, R Q R' and P0 (3 doubles), R and R Q (2) and a0 (1)
    // are 6 doubles, 48 bytes.
    let model = iid_model();
    let design = direct_rows(&model, 2, 1.0);
    let obs = Observations::new(&design, vec![Some(0.1); 2]).unwrap();
    let tight = ExecutionContext::for_tests(1).with_memory_limit(Some(8));
    assert_eq!(
        filter(&model, &design, &obs, &FilterOptions::default(), &tight).unwrap_err(),
        ModelError::ResourceLimit {
            message: "state-space storage exceeds the memory limit",
            required_bytes: 48,
            limit_bytes: 8
        }
    );
    let replayed = replay(
        &model,
        &design,
        &DisturbanceSet::new(&model, &design, vec![0.0], vec![0.0; 2], vec![0.0; 2]).unwrap(),
        &Overlay::new(),
        &tight,
    );
    assert!(matches!(replayed, Err(ModelError::ResourceLimit { required_bytes: 48, .. })));
}

#[test]
fn the_clock_driven_design_quotes_its_terms_before_building() {
    // Three stock rows of one term each over three periods: the quote is 3 terms + 3 rows = 6
    // operations, and the routing quote 3 + 0 + 0 + 3 = 6.
    let model = iid_model();
    let loading = LatentLoading::selection(1, &[0]).unwrap();
    let operator = AggregateOperator::from_rows(
        3,
        (0..3).map(|t| RowSpec::new(format!("x{t}"), RowKind::Stock, vec![(t, 1.0)])).collect(),
    )
    .unwrap();
    let build = |ctx: &ExecutionContext| {
        ObservationDesign::from_aggregate_admitted(
            &model, &loading, &operator, &[1.0; 3], None, 3, ctx,
        )
    };
    let tight = ExecutionContext::for_tests(1).with_composition_work_limit(5);
    assert_eq!(
        build(&tight).unwrap_err(),
        ModelError::WorkLimit {
            message: "state-space work exceeds the composition work limit",
            required_work: 6,
            limit_work: 5
        }
    );
    let enough = ExecutionContext::for_tests(1).with_composition_work_limit(6);
    let plain =
        ObservationDesign::from_aggregate(&model, &loading, &operator, &[1.0; 3], None, 3).unwrap();
    assert_eq!(build(&enough).unwrap(), plain);
    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    assert_eq!(build(&cancelled).unwrap_err(), ModelError::Cancelled);
}

#[test]
fn the_run_quote_of_a_design_is_the_kernels() {
    // Two rows over three periods on one state with one appended accumulator: n = 2, nb = 1,
    // r = 1, so 324 operations and 416 bytes (see the budget unit test).
    let model = iid_model();
    let design = ObservationDesign::from_rows(
        &model,
        3,
        vec![
            ObservationRowSpec::new("y0", 0, vec![1.0], 0.0, 1.0),
            ObservationRowSpec::new("y1", 1, vec![1.0], 0.0, 1.0),
        ],
    )
    .unwrap();
    let work = ExecutionContext::for_tests(1).with_composition_work_limit(323);
    assert_eq!(
        design.quote_run(&model, 1, &work).unwrap_err(),
        ModelError::WorkLimit {
            message: "state-space work exceeds the composition work limit",
            required_work: 324,
            limit_work: 323
        }
    );
    let memory = ExecutionContext::for_tests(1).with_memory_limit(Some(415));
    assert_eq!(
        design.quote_run(&model, 1, &memory).unwrap_err(),
        ModelError::ResourceLimit {
            message: "state-space storage exceeds the memory limit",
            required_bytes: 416,
            limit_bytes: 415
        }
    );
    assert!(design.quote_run(&model, 1, &ctx()).is_ok());
}

#[test]
fn terminal_state_selection_matches_augmented_rollout_bits() {
    for steps in [0, 1, 4, 17] {
        let n = 2;
        let horizon = steps + 1;
        let model = StateSpaceModel::new(
            n,
            n,
            vec![0.4, -0.3, 0.0, -0.0],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.4, -0.0, -0.0, 0.0],
            vec![-0.0, 1.5],
            vec![1.5, 0.3, 0.3, 0.3],
        )
        .unwrap()
        .with_state_input(vec![vec![0.1, -0.0]; steps])
        .unwrap();
        let design = ObservationDesign::from_rows(&model, horizon, Vec::new()).unwrap();
        let obs = Observations::all_missing(&design);
        let loading = LatentLoading::selection(n, &[0, 1]).unwrap();
        let output = AggregateOperator::from_rows(
            horizon * n,
            vec![
                RowSpec::new("x", RowKind::Stock, vec![(steps, 1.0)]),
                RowSpec::new("y", RowKind::Stock, vec![(horizon + steps, 1.0)]),
            ],
        )
        .unwrap();
        let run = |options| {
            predictive_law(&model, &design, &obs, &loading, &output, &scope(1), &options, &ctx())
                .unwrap()
        };
        let augmented = run(FilterOptions::default());
        let direct = run(FilterOptions::default().with_moments(false));
        assert_eq!(augmented.declaration(), direct.declaration());
        assert_eq!(augmented.law_identity(), direct.law_identity());
        assert!(
            augmented.mean().iter().zip(direct.mean()).all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            augmented
                .covariance()
                .iter()
                .zip(direct.covariance())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
#[ignore = "comparative release performance probe"]
fn measure_terminal_rollout_without_moment_history() {
    use std::{hint::black_box, time::Instant};

    for (n, steps) in [(8usize, 128), (16, 512), (32, 256)] {
        let horizon = steps + 1;
        let mut transition = vec![0.0; n * n];
        let mut identity = vec![0.0; n * n];
        for i in 0..n {
            identity[i * n + i] = 1.0;
            for j in 0..n {
                transition[i * n + j] =
                    if i == j { 0.7 } else { 0.05 / (1 + i.abs_diff(j)) as f64 };
            }
        }
        let model = StateSpaceModel::new(
            n,
            n,
            transition,
            identity.clone(),
            identity.clone(),
            vec![1.0; n],
            identity,
        )
        .unwrap()
        .with_state_input(vec![vec![0.125; n]; steps])
        .unwrap();
        let design = ObservationDesign::from_rows(&model, horizon, Vec::new()).unwrap();
        let obs = Observations::all_missing(&design);
        let loading = LatentLoading::selection(n, &(0..n).collect::<Vec<_>>()).unwrap();
        let targets = AggregateOperator::from_rows(
            n * horizon,
            (0..n)
                .map(|i| {
                    RowSpec::new(
                        format!("state{i}"),
                        RowKind::Stock,
                        vec![(i * horizon + steps, 1.0)],
                    )
                })
                .collect(),
        )
        .unwrap();
        let execution = ctx();
        let scope = scope(1);
        let run = |store_moments| {
            predictive_law(
                &model,
                &design,
                &obs,
                &loading,
                &targets,
                &scope,
                &FilterOptions::default().with_moments(store_moments),
                &execution,
            )
            .unwrap()
        };
        let reference = run(true);
        let terminal = run(false);
        assert!(
            reference.mean().iter().zip(terminal.mean()).all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            reference
                .covariance()
                .iter()
                .zip(terminal.covariance())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(reference.declaration(), terminal.declaration());
        assert_eq!(reference.law_identity(), terminal.law_identity());

        let mut samples = [Vec::new(), Vec::new()];
        for trial in 0..10 {
            for j in [trial % 2, 1 - trial % 2] {
                let start = Instant::now();
                black_box(run(j == 0));
                samples[j].push(start.elapsed().as_nanos());
            }
        }
        let history_bytes = horizon * 2 * n * (n + 1) * size_of::<f64>();
        println!(
            "TERMINAL_ROLLOUT state={n} steps={steps} history_bytes={history_bytes} samples_ns={samples:?}"
        );
    }
}

#[test]
fn fa7_observation_identity_preserves_missingness_and_design_row_order() {
    let model = iid_model();
    let design = direct_rows(&model, 2, 1.0);
    let values = [None, Some(-0.0), Some(0.0), Some(1.0)];
    let mut cases = Vec::new();
    for a in values {
        for b in values {
            cases.push(vec![a, b]);
        }
    }
    let bits =
        |values: &[Option<f64>]| values.iter().map(|x| x.map(f64::to_bits)).collect::<Vec<_>>();
    for a in &cases {
        for b in &cases {
            let x = Observations::new(&design, a.clone()).unwrap();
            let y = Observations::new(&design, b.clone()).unwrap();
            assert_eq!(x.identity() == y.identity(), bits(a) == bits(b));
        }
    }
    assert!(Observations::new(&design, vec![None]).is_err());
}

#[test]
fn fa7_observation_design_binds_row_period_loading_and_variance() {
    let model = iid_model();
    let make = |name: &str, period, loading, variance| {
        ObservationRowSpec::new(name, period, vec![loading], 0.0, variance)
    };
    let fixtures = [
        vec![make("a", 0, 1.0, 1.0), make("b", 1, 2.0, 2.0)],
        vec![make("b", 1, 2.0, 2.0), make("a", 0, 1.0, 1.0)],
        vec![make("a", 1, 1.0, 1.0), make("b", 0, 2.0, 2.0)],
        vec![make("a", 0, 2.0, 1.0), make("b", 1, 1.0, 2.0)],
        vec![make("a", 0, 1.0, 2.0), make("b", 1, 2.0, 1.0)],
    ];
    let ids: Vec<_> = fixtures
        .into_iter()
        .map(|rows| ObservationDesign::from_rows(&model, 2, rows).unwrap().identity())
        .collect();
    for i in 0..ids.len() {
        for j in 0..ids.len() {
            assert_eq!(ids[i] == ids[j], i == j);
        }
    }
}

#[test]
fn fa7_state_space_identity_preserves_matrix_and_input_period_coordinates() {
    let t = vec![0.1, 0.2, 0.3, 0.4];
    let r = vec![1.0, 0.0, 0.0, 1.0];
    let q = vec![2.0, 0.0, 0.0, 3.0];
    let p = vec![4.0, 0.0, 0.0, 5.0];
    let make = |transition, input| {
        StateSpaceModel::new(2, 2, transition, r.clone(), q.clone(), vec![1.0, 2.0], p.clone())
            .unwrap()
            .with_state_input(input)
            .unwrap()
    };
    let base = make(t.clone(), vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
    let mut swapped_t = t;
    swapped_t.swap(1, 2);
    let matrix_changed = make(swapped_t, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
    let period_changed = make(vec![0.1, 0.2, 0.3, 0.4], vec![vec![3.0, 4.0], vec![1.0, 2.0]]);
    let coordinates_changed = make(vec![0.1, 0.2, 0.3, 0.4], vec![vec![2.0, 1.0], vec![3.0, 4.0]]);
    for other in [&matrix_changed, &period_changed, &coordinates_changed] {
        assert_ne!(base.identity(), other.identity());
    }
    let role_changed =
        StateSpaceModel::new(2, 2, vec![0.1, 0.2, 0.3, 0.4], r, p, vec![1.0, 2.0], q)
            .unwrap()
            .with_state_input(vec![vec![1.0, 2.0], vec![3.0, 4.0]])
            .unwrap();
    assert_ne!(base.identity(), role_changed.identity());
}
