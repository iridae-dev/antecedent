//! The state and disturbance smoother.
//!
//! The backward pass carries `r` and `N` through the observed scalars of each period in
//! reverse, matching the sequential filter, so no predicted covariance is inverted and the
//! recursion is valid with singular accumulator states, `Q = 0` rows and `H = 0`.
//!
//! For a scalar with loading `z`, gain `K = M / f` and innovation `v`, with `r` and `N` the
//! values after the scalar: `u = v / f - K'r`, `eta_hat = h u`,
//! `Var(eta | y) = h - h^2 (1 / f + K'NK)`, and the values before it are `r + z u` and
//! `N - z g' - g z' + (1 / f + K'NK) z z'` with `g = N K`. Across a transition,
//! `r <- T_t' r` and `N <- T_t' N T_t`. With `r_t`, `N_t` the values at the start of period
//! `t`: `alpha_hat_t = a_t + P_t r_t`, `V_t = P_t - P_t N_t P_t`,
//! `eps_hat_t = Q R' r_{t+1}`, `Var(eps_t | y) = Q - Q R' N_{t+1} R Q`, and
//! `Cov(alpha_{t+1}, alpha_t | y) = (I - P_{t+1} N_{t+1}) L_t P_t` with `L_t` the product of
//! `T_t` and the period's scalar updates `I - K z'`.
//!
//! When storing every predicted covariance would exceed the memory limit, only every
//! `interval`-th `(a_t, P_t)` is kept in the forward pass and each block is recomputed from
//! its checkpoint in the backward pass.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

use super::budget::{
    admit, backward_work, check_cancelled, f64_bytes, forward_work, lag_one_work, plan_checkpoints,
    state_store_bytes, tape_bytes,
};
use super::dense::{matmul, matmul_nt, matvec_t, shape, symmetrize};
use super::design::{ObservationDesign, Observations};
use super::filter::{Forward, ScalarConflict, ZERO_INFORMATION_TOLERANCE, run_forward};
use super::model::StateSpaceModel;
use super::replay::DisturbanceSet;
use super::system::System;
use crate::error::ModelError;

/// Options for [`smooth`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmootherOptions {
    tolerance: f64,
    covariances: bool,
    lag_one: bool,
    checkpoint_interval: Option<usize>,
}

impl Default for SmootherOptions {
    fn default() -> Self {
        Self {
            tolerance: ZERO_INFORMATION_TOLERANCE,
            covariances: true,
            lag_one: false,
            checkpoint_interval: None,
        }
    }
}

impl SmootherOptions {
    /// Replace the zero-information tolerance.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Whether smoothed state covariances are returned (default `true`). Without them the
    /// output is `O(T n)` and only the retained filter states scale with `n^2`.
    #[must_use]
    pub fn with_covariances(mut self, covariances: bool) -> Self {
        self.covariances = covariances;
        self
    }

    /// Whether lag-one smoothed covariances `Cov(alpha_{t+1}, alpha_t | y)` are returned.
    #[must_use]
    pub fn with_lag_one(mut self, lag_one: bool) -> Self {
        self.lag_one = lag_one;
        self
    }

    /// Force the checkpoint interval (`1` stores every predicted covariance). By default the
    /// interval follows the memory limit.
    #[must_use]
    pub fn with_checkpoint_interval(mut self, interval: usize) -> Self {
        self.checkpoint_interval = Some(interval);
        self
    }
}

/// The result of [`smooth`]. State quantities are for the base states only.
#[derive(Clone, Debug, PartialEq)]
pub struct SmootherOutput {
    horizon: usize,
    state_dim: usize,
    shock_dim: usize,
    state_mean: Vec<f64>,
    state_cov: Vec<f64>,
    lag_one_cov: Vec<f64>,
    shock_mean: Vec<f64>,
    shock_cov: Vec<f64>,
    obs_mean: Vec<f64>,
    obs_var: Vec<f64>,
    loglik: f64,
    n_used: usize,
    n_skipped: usize,
    conflicts: Vec<ScalarConflict>,
    n_missing: usize,
    checkpoint_interval: usize,
}

impl SmootherOutput {
    /// Smoothed state means `E[alpha_t | y]`, `horizon x state_dim`.
    #[must_use]
    pub fn state_means(&self) -> &[f64] {
        &self.state_mean
    }

    /// Smoothed state covariances, `horizon x state_dim x state_dim` (empty when not
    /// requested).
    #[must_use]
    pub fn state_covs(&self) -> &[f64] {
        &self.state_cov
    }

    /// `Cov(alpha_{t+1}, alpha_t | y)` for `t = 0 .. horizon - 1` (rows index `alpha_{t+1}`),
    /// `(horizon - 1) x state_dim x state_dim` (empty when not requested).
    #[must_use]
    pub fn lag_one_covs(&self) -> &[f64] {
        &self.lag_one_cov
    }

    /// Smoothed state disturbances `E[eps_t | y]`, `horizon x shock_dim`. The last row is the
    /// prior mean (zero): it drives the period after the horizon.
    #[must_use]
    pub fn shock_means(&self) -> &[f64] {
        &self.shock_mean
    }

    /// `Var(eps_t | y)`, `horizon x shock_dim x shock_dim`.
    #[must_use]
    pub fn shock_covs(&self) -> &[f64] {
        &self.shock_cov
    }

    /// Smoothed observation disturbances `E[eta | y]` per design row. Zero for a row that is
    /// unobserved or skipped as carrying no information; for a skipped row the observation
    /// path of a replay is then `z'alpha + d`, which equals the observed value to within the
    /// residual tolerance when the scalar is consistent. A contradicted scalar (see
    /// [`Self::inconsistent_scalars`]) is not reproduced: its residual is the shortfall.
    #[must_use]
    pub fn observation_noise_means(&self) -> &[f64] {
        &self.obs_mean
    }

    /// `Var(eta | y)` per design row (the declared variance for an unobserved row).
    #[must_use]
    pub fn observation_noise_variances(&self) -> &[f64] {
        &self.obs_var
    }

    /// The log-likelihood of the data by prediction-error decomposition.
    #[must_use]
    pub fn log_likelihood(&self) -> f64 {
        self.loglik
    }

    /// Scalars used.
    #[must_use]
    pub fn n_used(&self) -> usize {
        self.n_used
    }

    /// Observed scalars skipped because the model already determines them and the observed
    /// value agrees to within the residual tolerance of [`ScalarConflict`].
    #[must_use]
    pub fn n_zero_information(&self) -> usize {
        self.n_skipped
    }

    /// Observed scalars skipped because the model determines them and the observed value
    /// contradicts it.
    #[must_use]
    pub fn n_inconsistent(&self) -> usize {
        self.conflicts.len()
    }

    /// The contradicted scalars with their residuals `y - d - z'a`, in processing order.
    #[must_use]
    pub fn inconsistent_scalars(&self) -> &[ScalarConflict] {
        &self.conflicts
    }

    /// Design rows not observed.
    #[must_use]
    pub fn n_missing(&self) -> usize {
        self.n_missing
    }

    /// The checkpoint interval used (`1`: every predicted covariance was stored).
    #[must_use]
    pub fn checkpoint_interval(&self) -> usize {
        self.checkpoint_interval
    }

    /// The smoothed-mean disturbance set: the smoothed initial state, `E[eps_t | y]` and
    /// `E[eta | y]`. Replaying it with an empty overlay reproduces the smoothed state means.
    #[must_use]
    pub fn disturbance_set(&self) -> DisturbanceSet {
        DisturbanceSet::from_parts(
            self.state_mean[..self.state_dim].to_vec(),
            self.shock_mean.clone(),
            self.obs_mean.clone(),
        )
    }
}

/// Backward-pass state and scratch.
struct Back {
    /// `r` at the start of the next period (`r_{t+1}`), then of the current one.
    r: Vec<f64>,
    nn: Vec<f64>,
    p_next: Vec<f64>,
    tbuf: Vec<f64>,
    tmp: Vec<f64>,
    tmp2: Vec<f64>,
    vec_tmp: Vec<f64>,
    g: Vec<f64>,
    zw: Vec<f64>,
    nr: Vec<f64>,
    rtr: Vec<f64>,
    rnr: Vec<f64>,
    qa: Vec<f64>,
    qb: Vec<f64>,
    gnb: Vec<f64>,
    hnb: Vec<f64>,
}

impl Back {
    fn new(n: usize, nb: usize, r: usize) -> Self {
        Self {
            r: vec![0.0; n],
            nn: vec![0.0; n * n],
            p_next: vec![0.0; n * n],
            tbuf: vec![0.0; n * n],
            tmp: vec![0.0; n * n],
            tmp2: vec![0.0; n * n],
            vec_tmp: vec![0.0; n],
            g: vec![0.0; n],
            zw: vec![0.0; n],
            nr: vec![0.0; n * r],
            rtr: vec![0.0; r],
            rnr: vec![0.0; r * r],
            qa: vec![0.0; r * r],
            qb: vec![0.0; r * r],
            gnb: vec![0.0; nb * n],
            hnb: vec![0.0; nb * n],
        }
    }
}

/// Smooth the states and disturbances given all the data.
///
/// # Errors
/// As [`super::filter::filter`]; additionally [`ModelError::Shape`] for a zero checkpoint
/// interval and [`ModelError::ResourceLimit`] when even the checkpointed plan exceeds the
/// memory limit.
#[allow(
    clippy::too_many_lines,
    reason = "planning, the forward pass and the block loop are one procedure"
)]
pub fn smooth(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    obs: &Observations,
    options: &SmootherOptions,
    ctx: &ExecutionContext,
) -> Result<SmootherOutput, ModelError> {
    if !(options.tolerance.is_finite() && options.tolerance >= 0.0) {
        return Err(shape("zero-information tolerance must be finite and not negative".into()));
    }
    let tol = options.tolerance;
    obs.check_against(design)?;
    let sys = System::new(model, design, ctx)?;
    let (n, nb, r, horizon) = (sys.n, sys.nb, sys.r, sys.horizon);
    let rows = design.n_rows();

    let nb2 = (nb as u128) * (nb as u128);
    let mut output_cells =
        (horizon as u128) * (nb as u128 + r as u128 + r as u128 * r as u128) + 2 * rows as u128;
    if options.covariances {
        output_cells += (horizon as u128) * nb2;
    }
    if options.lag_one {
        output_cells += (horizon as u128) * nb2;
    }
    let other = f64_bytes(output_cells)
        .saturating_add(tape_bytes(n, rows))
        .saturating_add(f64_bytes(24 * (n as u128) * (n as u128)));
    let interval = match options.checkpoint_interval {
        Some(0) => return Err(shape("checkpoint interval must be at least 1".into())),
        Some(k) => k,
        None => plan_checkpoints(n, horizon, other, ctx.memory_limit_bytes())?,
    };
    let mut work = forward_work(n, r, horizon, rows, design.loading_nnz())
        .saturating_add(backward_work(n, nb, horizon, rows));
    if options.lag_one {
        work = work.saturating_add(lag_one_work(n, horizon));
    }
    if interval > 1 {
        work = work.saturating_add(forward_work(n, r, horizon, rows, design.loading_nnz()));
    }
    let bytes = other.saturating_add(state_store_bytes(n, horizon, interval));
    let _lease = admit(ctx, work, bytes)?;

    let mut forward = Forward::new(0, interval, false);
    let mut a = sys.a0.clone();
    let mut p = sys.p0.clone();
    run_forward(&sys, obs, tol, ctx, 0..horizon, &mut a, &mut p, &mut forward)?;

    let mut out = SmootherOutput {
        horizon,
        state_dim: nb,
        shock_dim: r,
        state_mean: vec![0.0; horizon * nb],
        state_cov: if options.covariances { vec![0.0; horizon * nb * nb] } else { Vec::new() },
        lag_one_cov: if options.lag_one && horizon > 1 {
            vec![0.0; (horizon - 1) * nb * nb]
        } else {
            Vec::new()
        },
        shock_mean: vec![0.0; horizon * r],
        shock_cov: vec![0.0; horizon * r * r],
        obs_mean: vec![0.0; rows],
        obs_var: (0..rows).map(|i| design.row_variance(i)).collect(),
        loglik: forward.loglik,
        n_used: forward.n_used,
        n_skipped: forward.n_skipped,
        conflicts: std::mem::take(&mut forward.conflicts),
        n_missing: forward.n_missing,
        checkpoint_interval: interval,
    };
    let mut back = Back::new(n, nb, r);
    if interval == 1 {
        for t in (0..horizon).rev() {
            check_cancelled(ctx)?;
            process_period(&sys, &forward, t, &mut back, &mut out, options);
        }
    } else {
        for block in (0..horizon.div_ceil(interval)).rev() {
            let first = block * interval;
            let end = (first + interval).min(horizon);
            let mut block_a = forward.ckpt_a[block * n..(block + 1) * n].to_vec();
            let mut block_p = forward.ckpt_p[block * n * n..(block + 1) * n * n].to_vec();
            let mut recomputed = Forward::new(first, 1, false);
            run_forward(
                &sys,
                obs,
                tol,
                ctx,
                first..end,
                &mut block_a,
                &mut block_p,
                &mut recomputed,
            )?;
            for t in (first..end).rev() {
                check_cancelled(ctx)?;
                process_period(&sys, &recomputed, t, &mut back, &mut out, options);
            }
        }
    }
    Ok(out)
}

/// The backward step of period `t`; `src` holds `(a_t, P_t)` and the scalar tape of `t`.
#[allow(clippy::too_many_lines, reason = "one period of the backward pass reads in order")]
fn process_period(
    sys: &System<'_>,
    src: &Forward,
    t: usize,
    back: &mut Back,
    out: &mut SmootherOutput,
    options: &SmootherOptions,
) {
    let (n, nb, r, horizon) = (sys.n, sys.nb, sys.r, sys.horizon);
    let local = t - src.ckpt_first;
    let a_t = &src.ckpt_a[local * n..(local + 1) * n];
    let p_t = &src.ckpt_p[local * n * n..(local + 1) * n * n];
    let scalars = src.tape.range(t);
    let q = sys.model.state_cov();

    // The disturbance of the transition t -> t + 1, from r and N at the start of t + 1
    // (zero at the horizon: the disturbance of the period after the sample is its prior).
    for k in 0..r {
        let mut sum = 0.0;
        for i in 0..n {
            sum += sys.rmat[i * r + k] * back.r[i];
        }
        back.rtr[k] = sum;
    }
    for k in 0..r {
        let mut sum = 0.0;
        for l in 0..r {
            sum += q[k * r + l] * back.rtr[l];
        }
        out.shock_mean[t * r + k] = sum;
    }
    matmul(&back.nn, n, n, &sys.rmat, r, &mut back.nr);
    for k in 0..r {
        for l in 0..r {
            let mut sum = 0.0;
            for i in 0..n {
                sum += sys.rmat[i * r + k] * back.nr[i * r + l];
            }
            back.rnr[k * r + l] = sum;
        }
    }
    matmul(q, r, r, &back.rnr, r, &mut back.qa);
    matmul(&back.qa, r, r, q, r, &mut back.qb);
    for k in 0..r * r {
        out.shock_cov[t * r * r + k] = q[k] - back.qb[k];
    }
    symmetrize(&mut out.shock_cov[t * r * r..(t + 1) * r * r], r);

    // Lag-one covariance needs N at the start of t + 1, before it is mapped back.
    if options.lag_one && t + 1 < horizon {
        lag_one_step(sys, src, t, p_t, back, out);
    }

    if t + 1 < horizon {
        sys.fill_transition(t, &mut back.tbuf);
        matvec_t(&back.tbuf, n, n, &back.r, &mut back.vec_tmp);
        back.r.copy_from_slice(&back.vec_tmp);
        matmul(&back.nn, n, n, &back.tbuf, n, &mut back.tmp);
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += back.tbuf[k * n + i] * back.tmp[k * n + j];
                }
                back.nn[i * n + j] = sum;
            }
        }
        symmetrize(&mut back.nn, n);
    }

    for si in scalars.rev() {
        let scalar = &src.tape.scalars[si];
        if !scalar.used {
            continue;
        }
        let row = sys.design.row(scalar.row);
        let gain = &src.tape.gains[scalar.gain..scalar.gain + n];
        let mut kr = 0.0;
        for i in 0..n {
            kr += gain[i] * back.r[i];
        }
        let u = scalar.v / scalar.f - kr;
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += back.nn[i * n + j] * gain[j];
            }
            back.g[i] = sum;
        }
        let mut kappa = 0.0;
        for i in 0..n {
            kappa += gain[i] * back.g[i];
        }
        let d = 1.0 / scalar.f + kappa;
        out.obs_mean[scalar.row] = row.variance * u;
        out.obs_var[scalar.row] = (row.variance - row.variance * row.variance * d).max(0.0);
        for &(c, zc) in &row.z {
            for j in 0..n {
                back.nn[c * n + j] -= zc * back.g[j];
                back.nn[j * n + c] -= zc * back.g[j];
            }
        }
        for &(c1, z1) in &row.z {
            for &(c2, z2) in &row.z {
                back.nn[c1 * n + c2] += d * z1 * z2;
            }
        }
        for &(c, zc) in &row.z {
            back.r[c] += zc * u;
        }
    }

    for i in 0..nb {
        let mut sum = a_t[i];
        for j in 0..n {
            sum += p_t[i * n + j] * back.r[j];
        }
        out.state_mean[t * nb + i] = sum;
    }
    if options.covariances {
        matmul(&p_t[..nb * n], nb, n, &back.nn, n, &mut back.gnb);
        matmul_nt(&back.gnb, nb, n, &p_t[..nb * n], nb, &mut back.hnb);
        for i in 0..nb {
            for j in 0..nb {
                out.state_cov[t * nb * nb + i * nb + j] = p_t[i * n + j] - back.hnb[i * nb + j];
            }
        }
        symmetrize(&mut out.state_cov[t * nb * nb..(t + 1) * nb * nb], nb);
    }
    if options.lag_one {
        back.p_next.copy_from_slice(p_t);
    }
}

/// `Cov(alpha_{t+1}, alpha_t | y) = (I - P_{t+1} N_{t+1}) L_t P_t` on the base block.
fn lag_one_step(
    sys: &System<'_>,
    src: &Forward,
    t: usize,
    p_t: &[f64],
    back: &mut Back,
    out: &mut SmootherOutput,
) {
    let (n, nb) = (sys.n, sys.nb);
    // W = product of (I - K z') over the period's used scalars, in processing order.
    back.tmp2.fill(0.0);
    for i in 0..n {
        back.tmp2[i * n + i] = 1.0;
    }
    for si in src.tape.range(t) {
        let scalar = &src.tape.scalars[si];
        if !scalar.used {
            continue;
        }
        let row = sys.design.row(scalar.row);
        let gain = &src.tape.gains[scalar.gain..scalar.gain + n];
        for j in 0..n {
            let mut sum = 0.0;
            for &(c, zc) in &row.z {
                sum += zc * back.tmp2[c * n + j];
            }
            back.zw[j] = sum;
        }
        for i in 0..n {
            for j in 0..n {
                back.tmp2[i * n + j] -= gain[i] * back.zw[j];
            }
        }
    }
    sys.fill_transition(t, &mut back.tbuf);
    // tmp = L = T W; tmp2 = X = L P_t.
    matmul(&back.tbuf, n, n, &back.tmp2, n, &mut back.tmp);
    matmul(&back.tmp, n, n, p_t, n, &mut back.tmp2);
    // gnb = P_{t+1}[..nb] N; hnb = (I - P_{t+1} N)[..nb].
    matmul(&back.p_next[..nb * n], nb, n, &back.nn, n, &mut back.gnb);
    for i in 0..nb {
        for j in 0..n {
            let identity = if i == j { 1.0 } else { 0.0 };
            back.hnb[i * n + j] = identity - back.gnb[i * n + j];
        }
    }
    matmul(&back.hnb, nb, n, &back.tmp2, n, &mut back.tmp);
    for i in 0..nb {
        for j in 0..nb {
            out.lag_one_cov[t * nb * nb + i * nb + j] = back.tmp[i * n + j];
        }
    }
}
